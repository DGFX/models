from __future__ import annotations

import math
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from statistics import fmean, median

import modal
import numpy as np

from shared.cameras import Camera, pinhole_cameras, read_colmap
from shared.check_renderer import look_at, psnr
from shared.checks import Checks
from shared.modal_jobs import Job, paid, run_job
from shared.photo_image import photo_image

# One photo of each place and three others that look at it from the side.
PLACES = {
    "blendedmvs/58d36897f387231e6c929903": "00000082 00000081 00000083 00000125",
    "blendedmvs/5947b62af1b45630bd0c2a02": "00000069 00000070 00000068 00000067",
    "blendedmvs/5a3ca9cb270f0e3f14d0eddb": "00000036 00000060 00000025 00000050",
    "blendedmvs/5b271079e0878c3816dacca4": "00000047 00000321 00000584 00000006",
    "blendedmvs/5b4933abf2b5f44e95de482a": "00000005 00000014 00000008 00000010",
    "blendedmvs/5bf03590d4392319481971dc": "00000094 00000097 00000015 00000063",
    "blendedmvs/5bf17c0fd439231948355385": "00000056 00000025 00000079 00000173",
    "blendedmvs/5c34529873a8df509ae57b58": "00000020 00000003 00000015 00000011",
    "tartanair/Hospital_P004": "000689 000729 000697 000721",
    "tartanair/Hospital_P009": "000952 000945 000966 000973",
    "tartanair/NordicHarbor_P001": "001540 001614 001532 001623",
    "tartanair/ShoreCaves_P008": "000256 000268 000281 000206",
}
SHOWN = ("5a3ca9cb", "5bf03590", "5c345298", "P004", "P009", "NordicHarbor")
PLANES = {
    "a wall that faces the photo": (0, 0, 1),
    "a wall turned by 60 degrees": (math.sqrt(3), 0, 1),
    "a floor tilted by 80 degrees": (0, math.tan(math.radians(80)), 1),
    "a roof tilted both ways": (1, -1.5, 1),
}
SHEET = Path(__file__).with_name("photo-lift-check.jpg")
CREDIT = (
    "Photos: BlendedMVS, Yao et al., CVPR 2020, and TartanAir-V2, Wang et al., "
    "doi.org/10.57967/hf/8938, both CC BY 4.0"
)

app = modal.App()
image = photo_image.add_local_python_source("shared")
scenes = modal.Volume.from_name("dgfx-models-training-scenes")
with image.imports():
    import torch
    from PIL import ExifTags, Image
    from torch import Tensor
    from torch.nn.functional import grid_sample, max_pool2d, pad

    from shared.photo_depth import DepthModel
    from shared.photo_lift import (
        PhotoDepth,
        distance_behind,
        lift_photos,
        look_from,
        rays_of,
        seen_at,
        surface_of,
    )
    from shared.pictures import SheetRow, draw_sheet
    from shared.renderer import Rendering, render, to_tensors


def read_place(place: str) -> list[PhotoDepth]:
    folder = Path("/scenes", place)
    cameras = pinhole_cameras(read_colmap(folder / "sparse" / "0"))
    views = []
    for name in PLACES[place].split():
        photo = np.array(Image.open(folder / "images" / f"{name}.jpg"))
        depth = np.array(Image.open(folder / "depth" / f"{name}.jpg.tif"))
        sky = depth > 1000
        views.append(
            PhotoDepth(photo, cameras[f"{name}.jpg"], np.where(sky, 0, depth), sky)
        )
    return views


def places_of(camera: Camera, depth: Tensor, rays: Tensor | None = None) -> Tensor:
    to_world = depth.new_tensor(np.linalg.inv(camera.world_to_camera))
    rays = rays_of(camera) if rays is None else rays
    return rays * depth[..., None] @ to_world[:3, :3].T + to_world[:3, 3]


def view_of_plane(camera: Camera, normal: Sequence[float]) -> PhotoDepth:
    """Looks at the plane where the product of `normal` and the place is 4."""
    size = camera.height, camera.width
    ahead = places_of(camera, torch.ones(size, device="cuda")).cpu().numpy()
    depth = (4 - camera.position @ normal) / ((ahead - camera.position) @ normal)
    depth = np.where((depth > 0) & (depth < 40), depth, 0).astype(np.float32)
    return PhotoDepth(np.zeros((*size, 3), np.uint8), camera, depth, depth < 0)


def coloured_by_place(seen: PhotoDepth) -> PhotoDepth:
    """Swaps the photo for one whose colours say where in the photo they are."""
    height, width = seen.depth.shape
    line, column = np.mgrid[:height, :width].astype(np.float32) + 0.5
    colours = [column * 255 / width, line * 255 / height, np.zeros_like(line)]
    return replace(seen, photo=np.stack(colours, axis=-1))


def pixels_off(view: Rendering, seen: PhotoDepth, camera: Camera) -> Tensor:
    """Measures how far beside its true place a view shows each thing."""
    shares = (view.colour / view.alpha.clamp(min=1e-6)[..., None])[..., :2]
    lens = seen.camera
    beside = shares * shares.new_tensor([lens.width, lens.height])
    beside = (beside - beside.new_tensor(lens.centre)) / beside.new_tensor(lens.focal)
    depth = torch.from_numpy(seen.depth).cuda()[None, None]
    nearness = torch.where(depth > 0, 1 / depth, 0)
    grid = (2 * shares - 1)[None]
    smooth = grid_sample(nearness, grid, align_corners=False)[0, 0]
    nearest = grid_sample(nearness, grid, "nearest", align_corners=False)[0, 0]
    places = places_of(lens, 1 / smooth, pad(beside, (0, 1), value=1))
    column, line, _ = seen_at(camera, places)
    true_line, true_column = torch.meshgrid(
        torch.arange(camera.height, device="cuda") + 0.5,
        torch.arange(camera.width, device="cuda") + 0.5,
        indexing="ij",
    )
    off = torch.hypot(column - true_column, line - true_line)
    return off.where((smooth / nearest - 1).abs() < 0.05, math.nan)


def off_and_open(
    view: Rendering, seen: PhotoDepth, other: PhotoDepth
) -> tuple[float, float]:
    """Compares a view with what `seen` and `other` both show.

    Returns how many pixels it is off and the share of holes in closed surfaces.
    """
    depth = torch.from_numpy(seen.depth).cuda()
    whole = replace(surface_of(seen), nearness=torch.where(depth > 0, 1 / depth, 0))
    truth = torch.from_numpy(other.depth).cuda()
    behind = distance_behind(whole, places_of(other.camera, truth))
    in_both = (truth > 0) & (behind.abs() < 0.01)
    known = view.alpha >= 0.95
    off = pixels_off(view, seen, other.camera)[in_both & known]
    closed = max_pool2d(pad(-in_both[None].float(), (3, 3, 3, 3)), 7, 1)[0] < 0
    return off.nanmedian().item(), (~known[closed]).float().mean().item()


def check_planes(checks: Checks) -> None:
    camera = look_at("", (0, 0, 0), (0, 0, 1), 96)
    seen = view_of_plane(camera, PLANES["a roof tilted both ways"])
    own = render(to_tensors(lift_photos([coloured_by_place(seen)])), camera, "classic")
    beside = replace(camera, centre=(camera.centre[0] + 3, camera.centre[1]))
    right, wrong = (
        pixels_off(own, seen, judge).nanmedian().item() for judge in (camera, beside)
    )
    checks.expect(
        right < 0.05 and abs(wrong - 3) < 0.05,
        f"the measure itself: {right:.2f} px for the photo's own camera and "
        f"{wrong:.2f} px when we move the camera by 3 px on purpose",
    )
    eyes = ((-0.5, 0, 0), (0.5, 0, 0), (0, 0.5, 0), (0, -0.5, 0))
    sides = [look_at("", eye, (0, 0, 4), 96) for eye in eyes]
    for name, normal in PLANES.items():
        seen = view_of_plane(camera, normal)
        coloured = to_tensors(lift_photos([coloured_by_place(seen)]))
        others = [view_of_plane(side, normal) for side in sides]
        for drawing in ("classic", "web-viewer"):
            rows = [
                off_and_open(render(coloured, other.camera, drawing), seen, other)
                for other in others
            ]
            off, holes = (max(column) for column in zip(*rows, strict=True))
            checks.expect(
                off < (2.5 if normal == (0, 0, 1) else 1) and holes == 0,
                f"{name}, seen from four sides in {drawing}: at most {off:.2f} px off "
                f"and {holes:.2%} holes",
            )


def check_post(checks: Checks) -> None:
    """Looks past a post at the wall behind it, where every column is known by hand."""
    camera = Camera("", 384, 288, (300.0, 300.0), (192.0, 144.0), np.eye(4))
    depth = np.full((288, 384), 4, np.float32)
    depth[72:216, 182:202] = 2
    photo = np.zeros((*depth.shape, 3), np.uint8)
    seen = PhotoDepth(photo, camera, depth, depth < 0)
    from_right = np.eye(4)
    from_right[0, 3] = -0.4
    side = replace(camera, world_to_camera=from_right)
    splat = lift_photos([seen])
    for photos, first, what in (
        ([], 151, "the wall that the post hides in the photo"),
        ([seen], 143, "also the wall seen through the space close behind the post"),
    ):
        _, known = look_from(splat, photos, side)
        unknown = np.flatnonzero(~known[144, 20:340]) + 20
        checks.expect(
            len(set(unknown) ^ set(range(first, 173))) <= 2,
            f"unknown is {what}: columns {unknown[0]} to {unknown[-1]}, "
            f"by hand {first} to 172",
        )


def check_places(checks: Checks, places: dict[str, list[PhotoDepth]]) -> list[SheetRow]:
    found = defaultdict(list)
    rows = []
    for place, (seen, *others) in places.items():
        here = defaultdict(list)
        splat = lift_photos([seen])
        coloured = to_tensors(lift_photos([coloured_by_place(seen)]))
        own, known = look_from(splat, [seen], seen.camera)
        here["own"].append(psnr(own[known] / 255, seen.photo[known] / 255))
        column, line, _ = seen_at(seen.camera, coloured.positions)
        origins = np.stack([splat.table["pixel_x"], splat.table["pixel_y"]]) + 0.5
        beside = torch.stack([column, line]).cpu().numpy() - origins
        here["origin"].append(np.abs(beside).max())
        for number, other in enumerate(others):
            views = {
                drawing: render(coloured, other.camera, drawing)
                for drawing in ("classic", "web-viewer")
            }
            for drawing, view in views.items():
                off, holes = off_and_open(view, seen, other)
                here[f"off {drawing}"].append(off)
                here[f"holes {drawing}"].append(holes)
            without, before = look_from(splat, [], other.camera)
            ruled, after = look_from(splat, [seen], other.camera)
            has_truth = other.depth > 0
            shown = views["classic"].depth.clamp(min=1e-6).cpu().numpy()
            ratio = other.depth / shown
            covered, right = ratio < 0.98, abs(ratio - 1) < 0.02
            here["covered before"].append(covered[before & has_truth].mean())
            here["covered after"].append(covered[after & has_truth].mean())
            here["lost"].append(1 - after[before & right].mean())
            if number == 1 and any(name in place for name in SHOWN):
                tiles = (seen.photo, without, ruled, other.photo)
                rows.append(SheetRow(place, tiles, None))
        print(f"\n{place}")
        for name, values in here.items():
            print(f"  {name}:", ", ".join(f"{value:.3g}" for value in values))
            found[name] += values
    checks.expect(
        min(found["own"]) > 26,
        "from its own camera the lift gives the photo back: "
        f"{fmean(found['own']):.1f} dB, at least {min(found['own']):.1f}",
    )
    checks.expect(
        max(found["origin"]) < 0.1,
        f"every splat knows its pixel, at most {max(found['origin']):.3f} px off",
    )
    for drawing in ("classic", "web-viewer"):
        off, holes = found[f"off {drawing}"], found[f"holes {drawing}"]
        checks.expect(
            fmean(off) < 0.8 and max(off) < 2.5 and fmean(holes) < 0.01,
            f"exact depth, second true camera, {drawing}: {fmean(off):.2f} px off, at "
            f"most {max(off):.2f}, and {fmean(holes):.2%} holes in closed surfaces",
        )
    for number in range(3):
        before, after, lost = (
            fmean(found[name][number::3])
            for name in ("covered before", "covered after", "lost")
        )
        checks.expect(
            after < 0.75 * before and lost < 0.03,
            f"shown as known but in truth covered, view {number + 1}: {before:.2%} "
            f"before the rule, {after:.2%} after it, which costs {lost:.2%} of the "
            "right pixels",
        )
    return rows


def check_joining(checks: Checks, places: dict[str, list[PhotoDepth]]) -> None:
    found = defaultdict(list)
    for seen, second, _, other in places.values():
        alone = lift_photos([seen])
        joined = lift_photos([seen, second])
        _, before = look_from(alone, [seen], other.camera)
        picture, after = look_from(joined, [seen, second], other.camera)
        share = len(joined) / (len(alone) + len(lift_photos([second])))
        has_truth = other.depth > 0
        found["share"].append(share)
        found["before"].append(before[has_truth].mean())
        found["after"].append(after[has_truth].mean())
        for name, part in (("old", before & after), ("new", after & ~before)):
            part &= has_truth
            found[name].append(psnr(picture[part] / 255, other.photo[part] / 255))
    before, after, old, new, share = (
        fmean(found[name]) for name in ("before", "after", "old", "new", "share")
    )
    checks.expect(
        after > before + 0.05 and new > old - 3 and share < 0.8,
        f"two photos in one splat, seen from a third camera: {after:.0%} is known "
        f"instead of {before:.0%}, the added part has {new:.1f} dB and the rest "
        f"{old:.1f}, with {share:.0%} of the splats that both lifts have",
    )


def check_depth(
    checks: Checks, model: DepthModel, places: dict[str, list[PhotoDepth]]
) -> None:
    errors = defaultdict(list)
    for place, (seen, *_) in places.items():
        found = model(Image.fromarray(seen.photo), fmean(seen.camera.focal))
        is_solid = (seen.depth > 0) & ~found.sky
        ratio = found.depth[is_solid] / seen.depth[is_solid]
        error = np.median(np.abs(ratio / np.median(ratio) - 1))
        errors[place.partition("/")[0]].append(error)
        print(f"{place}: median error of the depth {error:.2%}", flush=True)
    for source, limit in (("blendedmvs", 0.07), ("tartanair", 0.05)):
        checks.expect(
            fmean(errors[source]) < limit,
            f"median error of our depth in {source}, one scale per photo: "
            f"{fmean(errors[source]):.1%}",
        )


def check_focal(checks: Checks, model: DepthModel, photo: Image.Image) -> None:
    facts = Image.Exif()
    facts[ExifTags.Base.Orientation] = 6
    facts.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.FocalLengthIn35mmFilm] = 26
    file = BytesIO()
    photo.resize((800, 600)).save(file, "JPEG", exif=facts)
    turned = Image.open(file)
    by_hand = 26 * 1000 / math.hypot(36, 24)
    for picture, focal, source, expected in (
        (turned, None, "exif", by_hand),
        (turned, 500.0, "given", 500),
        (photo, None, "guessed", None),
    ):
        found = model(picture, focal)
        size, [value, _] = found.photo.shape[:2], found.camera.focal
        checks.expect(
            found.focal_from == source
            and (expected is None or abs(value - expected) < 0.01)
            and size == (picture.size if picture is turned else picture.size[::-1]),
            f"a photo of {size[1]} x {size[0]}: focal length {value:.1f}, {source}",
        )


def check_speed(checks: Checks, model: DepthModel, photo: Image.Image) -> None:
    for size in ((768, 576), (1024, 768)):
        picture, seconds = photo.resize(size), []
        for _ in range(6):
            started = time.monotonic()
            seen = model(picture, float(size[0]))
            read = time.monotonic()
            splat = lift_photos([seen])
            lifted = time.monotonic()
            aside = np.eye(4)
            aside[0, 3] = 0.2 * np.median(seen.depth)
            look_from(splat, [seen], replace(seen.camera, world_to_camera=aside))
            drawn = time.monotonic()
            seconds.append((read - started, lifted - read, drawn - lifted))
        parts = [median(part) for part in zip(*seconds[1:], strict=True)]
        checks.expect(
            sum(parts) < 1,
            f"{size[0]} x {size[1]} on a {torch.cuda.get_device_name()}: depth "
            f"{parts[0]:.2f} s, lift {parts[1]:.2f} s, one view {parts[2]:.2f} s, "
            f"together {sum(parts):.2f} s",
        )


@app.function(
    image=image, volumes={"/scenes": scenes.with_mount_options(read_only=True)}
)
@paid
def run_check() -> tuple[int, bytes]:
    checks = Checks()
    check_planes(checks)
    check_post(checks)
    places = {place: read_place(place) for place in PLACES}
    rows = check_places(checks, places)
    check_joining(checks, places)
    model = DepthModel()
    check_depth(checks, model, places)
    photo = Image.fromarray(places["blendedmvs/5a3ca9cb270f0e3f14d0eddb"][0].photo)
    check_focal(checks, model, photo)
    check_speed(checks, model, photo)
    print(f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB of the card were in use")
    columns = ["Photo", "Lift from the side", "With the rule", "True photo from there"]
    return checks.failed, draw_sheet(CREDIT, columns, rows)


def main() -> None:
    job = Job(
        name="check-photo-lift",
        work="fill and repair model",
        note="the checks of depth and lift for one photo",
        gpu="T4",
        expected_minutes=4,
        max_minutes=12,
        cores=4,
        memory_gib=16,
    )
    [(failed, sheet)] = run_job(job, run_check, [()])
    SHEET.write_bytes(sheet)
    if failed:
        sys.exit(f"{failed} checks failed.")
    print("All checks hold.")
