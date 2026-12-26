import re
from argparse import ArgumentParser
from collections.abc import Sequence
from itertools import batched
from math import ceil
from pathlib import Path

import cv2
import modal
import numpy as np

from data.camera_errors import (
    draw_depth_map,
    find_partners,
    is_in_frame,
    lift,
    project,
)
from data.copying import SCENES, WORK, image, list_folders, volume
from data.judge_splats import image as gpu_image
from data.judge_splats import judge, purpose_of
from data.scene import (
    encode,
    is_finished,
    marks_object,
    read_cameras,
    read_clouds,
    read_depth,
    read_image,
    read_mask,
    read_object_splats,
    read_photo,
    read_scene,
    spread,
)
from data.scene_list import name_of, read_own_splats, read_scene_list
from shared.cameras import Camera
from shared.modal_jobs import Job, paid, run_job
from shared.splats import read_ply
from shared.training_scenes import open_training_scene

app = modal.App(image=image)
with gpu_image.imports():
    from shared.fitting import FitPhoto


def write_text(width: int, text: str) -> np.ndarray:
    strip = np.full((18, width, 3), 255, np.uint8)
    cv2.putText(strip, text, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    return strip


def stack_rows(tiles: list[np.ndarray], columns: int) -> np.ndarray:
    height = max(tile.shape[0] for tile in tiles) + 6
    width = max(tile.shape[1] for tile in tiles) + 6
    rows = ceil(len(tiles) / columns)
    page = np.full((rows * height, columns * width, 3), 255, np.uint8)
    for index, tile in enumerate(tiles):
        row, column = divmod(index, columns)
        place = page[row * height :, column * width :]
        place[: tile.shape[0], : tile.shape[1]] = tile
    return page


def read_depth_cloud(folder: Path, cameras: list[Camera], index: int) -> np.ndarray:
    """The depth maps of the photos next to this one, but not its own."""
    lifted = [np.empty((0, 3))]
    for partner in find_partners(cameras, index):
        camera = cameras[partner]
        depth_map = read_depth(folder, camera.name)
        if depth_map is None:
            continue
        rows, columns = np.nonzero(depth_map[::4, ::4])
        depth = depth_map[::4, ::4][rows, columns]
        scale = [camera.width / depth_map.shape[1], camera.height / depth_map.shape[0]]
        pixels = (np.column_stack([columns, rows]) * 4 + 0.5) * scale
        lifted.append(lift(pixels, depth, camera))
    return np.concatenate(lifted)


def draw_dots(photo: np.ndarray, cloud: np.ndarray, camera: Camera) -> np.ndarray:
    grey = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    picture = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR) // 2 + 60
    pixels, depth = project(cloud, camera)
    in_frame = is_in_frame(pixels, depth, camera)
    if not in_frame.any():
        return picture
    pixels, depth = pixels[in_frame], depth[in_frame]
    columns, rows = (pixels / 5).astype(int).T
    front = draw_depth_map(cloud[in_frame], camera, cell_px=5)[rows, columns]
    is_front = depth <= front * 1.0001
    pixels, depth = pixels[is_front].astype(int), depth[is_front]

    nearness = 1 - np.argsort(np.argsort(depth)) / len(depth)
    colours = cv2.applyColorMap((nearness * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    for (x, y), colour in zip(pixels, colours.reshape(-1, 3), strict=True):
        picture[max(y - 1, 0) : y + 1, max(x - 1, 0) : x + 1] = colour
    return picture


def draw_photo_with_clouds(
    folder: Path, photo_name: str | None, share: float
) -> np.ndarray:
    scene = read_scene(folder)
    cameras = read_cameras(folder)
    names = [camera.name for camera in cameras]
    index = names.index(photo_name) if photo_name else int(share * len(names))
    camera = cameras[index]
    photo = read_photo(folder, camera, cv2.IMREAD_COLOR)
    mask = read_mask(folder, camera.name)
    if mask is not None and scene["mask_white"] == "keep":
        photo[mask == 0] = 128

    clouds = read_clouds(folder)
    shows_object = mask is not None and scene["mask_white"] == "object"
    if shows_object and "splat" in clouds and marks_object(folder):
        clouds["object splats"] = read_object_splats(folder)
        del clouds["splat"]
    if (folder / "depth").exists():
        clouds["depth of other photos"] = read_depth_cloud(folder, cameras, index)

    scale = 400 / max(camera.width, camera.height)
    size = (round(camera.width * scale), round(camera.height * scale))
    small_photo = cv2.resize(photo, size, interpolation=cv2.INTER_AREA)
    pictures = [np.vstack([write_text(size[0], camera.name[-40:]), small_photo])]
    for part, cloud in clouds.items():
        picture = draw_dots(small_photo, cloud, camera.resized(*size))
        if shows_object and part in ("splat", "object splats"):
            small_mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
            outline, _ = cv2.findContours(
                small_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
            )
            cv2.drawContours(picture, outline, -1, (255, 255, 255), 1)
        pictures.append(np.vstack([write_text(size[0], part), picture]))
    tile = np.hstack(pictures)
    return np.vstack([write_text(tile.shape[1], folder.name), tile])


def encode_with_credit(sheet: np.ndarray, *folders: Path) -> bytes:
    lines = [
        write_text(sheet.shape[1], line)
        for scene in map(read_scene, folders)
        for line in (f"Photos: {scene['credit']}, {scene['licence']}", scene["url"])
    ]
    sheet = np.vstack([sheet, *lines])
    for quality in range(88, 20, -4):
        jpeg = encode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if len(jpeg) < 290_000:
            return jpeg
    raise ValueError("the sheet is over 300 KB, show fewer photos")


@app.function(volumes={str(SCENES): volume.read_only()})
@paid
def draw_overlay(source: str, shown: Sequence[str]) -> bytes:
    tiles = []
    for position, name in enumerate(shown):
        scene, _, photo = name.partition("/")
        share = (position + 0.5) / len(shown)
        tiles.append(
            draw_photo_with_clouds(SCENES / source / scene, photo or None, share)
        )
    sheet = stack_rows(
        tiles, columns=max(1, 1700 // max(tile.shape[1] for tile in tiles))
    )
    return encode_with_credit(sheet, SCENES / source / shown[0].partition("/")[0])


def draw_splats_of_scene(name: str) -> np.ndarray:
    """Shows a photo in the middle of the fair ones, and each splat in its place."""
    scene = open_training_scene(name, purpose_of(name))
    splats = scene.own_splats or scene.splats
    photo = splats[0].fair_photos[len(splats[0].fair_photos) // 2]
    if photo.camera is None:
        raise ValueError(f"{name} has no cameras")
    truth = FitPhoto(photo.read_picture(), photo.camera)
    height = round(320 * photo.camera.height / photo.camera.width)
    shown = {"photo": truth.picture}
    for splat in splats:
        scores, drawn = judge(read_ply(splat.path), {photo.name: truth})
        label = f"{splat.name}, here {scores[photo.name]['psnr']:.1f} dB"
        shown[f"{label}, all {splat.scores['psnr']:.1f}"] = drawn[photo.name]
    tiles = [
        np.vstack(
            [
                write_text(320, label),
                cv2.resize(pixels, (320, height), interpolation=cv2.INTER_AREA),
            ]
        )
        for label, pixels in shown.items()
    ]
    row = stack_rows(tiles, columns=len(tiles))
    return np.vstack([write_text(row.shape[1], name), row])


@app.function(image=gpu_image, volumes={str(SCENES): volume.read_only()})
@paid
def draw_splats(names: Sequence[str]) -> bytes:
    sheet = stack_rows([draw_splats_of_scene(name) for name in names], columns=1)
    made = [
        splat.made
        for name in names
        for splat in open_training_scene(name, purpose_of(name)).own_splats
    ]
    moving_objects = re.findall(r"uco3d/[\w-]+", " ".join(made))
    sources = [names[0], *moving_objects[:1]]
    return encode_with_credit(sheet[..., ::-1], *(SCENES / name for name in sources))


@app.function(volumes={str(SCENES): volume.read_only()})
@paid
def draw_contact(source: str, scenes: Sequence[str]) -> bytes:
    tiles = []
    for name in scenes:
        folder = SCENES / source / name
        if not is_finished(folder):
            continue
        scene = read_scene(folder)
        photos = list((folder / "images").rglob("*.jpg"))
        pictures = np.full((120, 486, 3), 255, np.uint8)
        for index, path in enumerate(spread(photos, 3)):
            photo = read_image(path, cv2.IMREAD_REDUCED_COLOR_4)
            scale = min(160 / photo.shape[1], 120 / photo.shape[0])
            photo = cv2.resize(photo, None, fx=scale, fy=scale)
            place = pictures[:, 162 * index :]
            place[: photo.shape[0], : photo.shape[1]] = photo
        label = write_text(486, f"{name} | {scene['kind']} | {len(photos)} photos")
        tiles.append(np.vstack([label, pictures]))
    page = stack_rows(tiles, columns=3)
    return encode(".jpg", page, [cv2.IMWRITE_JPEG_QUALITY, 85])


def choose_best_typical_worst(source: str) -> list[str]:
    """Goes by our good splats. Leaves out the locked scenes, which nobody looks at."""
    locked = {
        name_of(scene)
        for scene in read_scene_list().values()
        if scene["split"] == "locked"
    }
    good = sorted(
        (float(splat["psnr"]), name_of(splat))
        for splat in read_own_splats().values()
        if splat["source"] == source
        and splat["splat"] == "good"
        and name_of(splat) not in locked
    )
    return [good[place][1].split("/")[1] for place in (-1, len(good) // 2, 0)]


def main() -> None:
    parser = ArgumentParser(description="Draws pictures of the training scenes.")
    parser.add_argument("sheet", choices=["overlay", "contact", "splats"])
    parser.add_argument("source")
    parser.add_argument(
        "--out", required=True, type=Path, help="a folder for contact, else a file"
    )
    parser.add_argument(
        "--show",
        default="",
        help="scenes, or for overlay also photos: room-1,room-2/kf_000010.jpg",
    )
    options = parser.parse_args()
    source, out = options.source, options.out
    if options.show:
        shown = options.show.split(",")
    elif options.sheet == "splats":
        shown = choose_best_typical_worst(source)
    else:
        shown = list_folders(source)
    if options.sheet == "splats":
        draw, inputs = draw_splats, [([f"{source}/{scene}" for scene in shown],)]
        paths = [out]
    elif options.sheet == "overlay":
        draw, inputs = draw_overlay, [(source, shown if options.show else shown[:4])]
        paths = [out]
    else:
        draw, inputs = draw_contact, [(source, page) for page in batched(shown, 30)]
        paths = [out / f"{source}-{page:02d}.jpg" for page in range(1, len(inputs) + 1)]
    job = Job(
        name=f"draw-{options.sheet}",
        work=WORK,
        note=f"draws {len(inputs)} pictures of the scenes of {source}",
        expected_minutes=1,
        max_minutes=10,
        gpu="T4" if options.sheet == "splats" else "CPU",
        cores=1,
        memory_gib=4,
        containers=min(4, len(inputs)),
    )
    for path, picture in zip(paths, run_job(job, draw, inputs), strict=True):
        path.write_bytes(picture)
        print(f"{path}: {len(picture) / 1000:.0f} KB")
