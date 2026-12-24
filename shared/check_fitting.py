from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from statistics import fmean

import modal
import numpy as np

from shared.cameras import Camera
from shared.check_renderer import look_at, made_up_splat, psnr
from shared.checks import Checks
from shared.gpu_image import gpu_image
from shared.instantgs import EngineRefusedError, fit_with_instantgs
from shared.locked_scenes import SCENE_LIST, TestScene
from shared.modal_jobs import Checkpoint, Job, paid, run_job
from shared.splats import BASE_COLOUR, POSITION, Splat

MIDDLE = (0, 0, 2.75)

app = modal.App()
volume = modal.Volume.from_name(
    "dgfx-models-check-jobs", create_if_missing=True, version=2
)
image = gpu_image.add_local_file(
    SCENE_LIST, "/root/data/test-scenes.json"
).add_local_python_source("shared")
with image.imports():
    import torch
    from gsplat.losses import l1_loss, ssim_loss

    from shared.fitting import Fit, FitError, FitPhoto, photo_loss, splat_from_points
    from shared.renderer import render, to_tensors


def ring(count: int, heights: Sequence[float], turn: float = 0) -> list[Camera]:
    angles = 2 * np.pi * (np.arange(count) + turn) / count
    places = [
        (7 * np.sin(angle), height, MIDDLE[2] - 7 * np.cos(angle))
        for height in heights
        for angle in angles
    ]
    return [
        look_at(f"photo {index}", place, MIDDLE, 40)
        for index, place in enumerate(places)
    ]


FIT_CAMERAS = ring(12, (-3, 0, 3))
HELD_OUT_CAMERAS = ring(5, (-1.5, 1.5), turn=0.5)


def draw(splat: Splat, camera: Camera) -> np.ndarray:
    with torch.no_grad():
        return render(to_tensors(splat), camera).colour.clamp(0, 1).cpu().numpy()


def photos_of(splat: Splat) -> list[FitPhoto]:
    return [
        FitPhoto((draw(splat, camera) * 255).round().astype(np.uint8), camera)
        for camera in FIT_CAMERAS
    ]


def score(splat: Splat, truth: Splat) -> float:
    return fmean(
        psnr(draw(splat, camera), draw(truth, camera)) for camera in HELD_OUT_CAMERAS
    )


def random_start(count: int, max_splats: int | None = None) -> Splat:
    random = np.random.default_rng(1)
    places = random.uniform([-2, -1.5, -0.5], [2, 1.5, 6], (count, 3))
    return splat_from_points(places, np.full((count, 3), 128), max_splats)


def finished(fit: Fit) -> Splat:
    fit.train()
    return fit.splat()


def with_extra_values(splat: Splat) -> Splat:
    random = np.random.default_rng(2)
    table = np.zeros(
        len(splat), [*splat.table.dtype.descr, ("nx", "<f4"), ("id", "u1")]
    )
    for name in splat.names:
        table[name] = splat.table[name]
    table["nx"] = random.random(len(splat))
    table["id"] = random.integers(0, 255, len(splat))
    return replace(splat, table=table)


def check_loss(checks: Checks) -> None:
    random = np.random.default_rng(4)
    camera = FIT_CAMERAS[0]
    shape = (camera.height, camera.width, 3)
    ours = torch.tensor(random.random(shape), dtype=torch.float32, device="cuda")
    ours.requires_grad_()
    photo = FitPhoto(random.integers(0, 256, shape, np.uint8), camera)
    truth = torch.tensor(photo.picture, device="cuda") / 255
    on_cpu = [picture.permute(2, 0, 1)[None].cpu() for picture in (ours, truth)]
    theirs = 0.8 * l1_loss(*on_cpu).mean() + 0.2 * ssim_loss(*on_cpu)
    mine = photo_loss(ours, photo)
    (their_slope,) = torch.autograd.grad(theirs, ours)
    (my_slope,) = torch.autograd.grad(mine, ours)
    error = abs((mine - theirs).item())
    slope_error = (
        (my_slope - their_slope).abs().max() / their_slope.abs().max()
    ).item()
    checks.expect(
        error < 1e-6 and slope_error < 1e-4,
        "the loss is the one of gsplat's own trainer "
        f"(off by {error:.0e}, its slope by {slope_error:.0e})",
    )


def check_plain_fits(checks: Checks, truth: Splat, photos: list[FitPhoto]) -> float:
    start = random_start(1000)
    free = finished(Fit(photos, start, steps=1500))
    reached = score(free, truth)
    checks.expect(
        reached > 30,
        f"from grey points at random places to {len(free):,} splats without a limit: "
        f"{score(start, truth):.1f} to {reached:.1f} dB on views it never saw",
    )
    limited = finished(
        Fit(photos, random_start(1000, 5000), steps=5000, max_splats=5000)
    )
    checks.expect(
        len(limited) == 5000 and score(limited, truth) > 36,
        f"with a limit of 5,000 it ends with {len(limited):,} splats and "
        f"{score(limited, truth):.1f} dB",
    )
    return reached


def check_frozen_splats(checks: Checks, truth: Splat, photos: list[FitPhoto]) -> None:
    random = np.random.default_rng(6)
    distances = np.linalg.norm(truth.columns(POSITION) - MIDDLE, axis=1)
    around = with_extra_values(replace(truth, table=truth.table[distances > 1.3]))
    around.table["x"][7] = np.nan
    directions = random.normal(size=(100, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    places = MIDDLE + 1.3 * directions * np.cbrt(random.random((100, 1)))
    new = splat_from_points(places, np.full((100, 3), 128), 100)
    order = random.permutation(len(around) + len(new))
    start = around.with_rows_of(new)
    start = replace(start, table=start.table[order])
    frozen = order < len(around)
    limit = len(start) + 300
    result = finished(Fit(photos, start, steps=1500, max_splats=limit, frozen=frozen))
    before, after = score(around, truth), score(result, truth)
    kept = start.table[frozen]
    checks.expect(
        result.table[: len(kept)].tobytes() == kept.tobytes(),
        f"{len(kept)} frozen splats are the same bit for bit, extra values and a "
        "broken splat included",
    )
    checks.expect(
        after > before + 5 and len(result) <= limit,
        f"new splats fill the hole between them: {before:.1f} to {after:.1f} dB with "
        f"{len(result)} splats, the limit is {limit}",
    )


def check_frozen_values(checks: Checks, truth: Splat) -> None:
    extended = with_extra_values(truth)
    names = ["opacity_linear" if name == "opacity" else name for name in extended.names]
    table = extended.table
    table.dtype.names = names
    table["opacity_linear"] = 1.4 * truth.opacities()
    start = Splat(table).with_drawing("antialiased")
    frozen = np.arange(len(start)) % 5 == 0
    swapped = start.columns(BASE_COLOUR)[:, ::-1]
    swapped[frozen] = start.columns(BASE_COLOUR)[frozen]
    goal = start.with_columns(BASE_COLOUR, swapped)
    result = finished(
        Fit(photos_of(goal), start, steps=1500, frozen=frozen, trained=["harmonics"])
    )
    others = [name for name in names if not name.startswith("f_")]
    checks.expect(
        all(
            result.table[name].tobytes() == start.table[name].tobytes()
            for name in others
        )
        and result.table[frozen].tobytes() == start.table[frozen].tobytes()
        and result.drawing == "antialiased",
        "when only the colours are trained, all other values stay the same bit for "
        "bit, opacity above 1 included, and frozen splats keep their colours too",
    )
    before, after = score(start, goal), score(result, goal)
    checks.expect(
        after > 34, f"the colours reach the goal: {before:.1f} to {after:.1f} dB"
    )


def check_masks(
    checks: Checks, truth: Splat, photos: list[FitPhoto], clean: float
) -> None:
    random = np.random.default_rng(8)
    dirty = []
    for photo in photos:
        picture, mask = photo.picture.copy(), np.ones(photo.picture.shape[:2], bool)
        top, left = random.integers(0, (60, 100))
        spot = np.s_[top : top + 60, left : left + 60]
        picture[spot], mask[spot] = random.integers(0, 256, 3), False
        dirty.append(FitPhoto(picture, photo.camera, mask=mask))
    start = random_start(1000)
    masked = score(finished(Fit(dirty, start, steps=1500)), truth)
    bare = [replace(photo, mask=None) for photo in dirty]
    unmasked = score(finished(Fit(bare, start, steps=1500)), truth)
    checks.expect(
        masked > clean - 5 and masked > unmasked + 5,
        f"photos with a spot of dirt on a fifth of each picture: {masked:.1f} dB when "
        f"masks hide it, {unmasked:.1f} dB without masks, {clean:.1f} dB with clean "
        "photos",
    )


def check_weights(checks: Checks, truth: Splat, photos: list[FitPhoto]) -> None:
    other = truth.with_columns(BASE_COLOUR, truth.columns(BASE_COLOUR)[:, ::-1])
    start = random_start(1000)
    for heavy, light in ((truth, other), (other, truth)):
        both = [replace(photo, weight=5) for photo in photos_of(heavy)]
        both += photos_of(light)
        result = finished(Fit(both, start, steps=1500))
        wins, loses = score(result, heavy), score(result, light)
        checks.expect(
            wins > loses + 5,
            "of photos that contradict each other the heavier ones win: "
            f"{wins:.1f} against {loses:.1f} dB",
        )


def check_resume(
    checks: Checks, truth: Splat, photos: list[FitPhoto], clean: float
) -> None:
    path = Path("/checks/fit.pt")
    path.unlink(missing_ok=True)
    start = random_start(1000)
    first = Fit(
        photos, start, steps=1500, checkpoint=Checkpoint(path, volume, every_seconds=3)
    )
    first.train(until=1000)
    second = Fit(photos, start, steps=1500, checkpoint=Checkpoint(path, volume))
    begins, reached = second.step, score(finished(second), truth)
    checks.expect(
        0 < begins < 1000 and reached > clean - 1.5,
        f"a fit that stopped goes on at step {begins} and reaches {reached:.1f} dB",
    )
    changed = photos[0].picture.copy()
    changed[0, 0, 0] ^= 1
    others = [replace(photos[0], picture=changed), *photos[1:]]
    refused(
        checks,
        "a checkpoint of another fit",
        lambda: Fit(others, start, steps=1500, checkpoint=Checkpoint(path, volume)),
    )
    path.unlink()
    volume.commit()


def refused(checks: Checks, what: str, ask: Callable[[], object]) -> None:
    try:
        ask()
        sentence = "NOT REFUSED"
    except (FitError, EngineRefusedError) as error:
        sentence = str(error)
    checks.expect(sentence != "NOT REFUSED", f"{what}: {sentence}")


def check_refusals(checks: Checks, photos: list[FitPhoto]) -> None:
    start = random_start(100)
    some = np.arange(100) < 90
    photo = photos[0]
    small = replace(photo, picture=photo.picture[1:])
    no_mask = np.zeros(photo.picture.shape[:2], bool)
    for what, ask in {
        "no photos": lambda: Fit([], start),
        "a photo of another size": lambda: Fit([small], start),
        "a weight of 0": lambda: Fit([replace(photo, weight=0)], start),
        "an empty mask": lambda: Fit([replace(photo, mask=no_mask)], start),
        "an unknown value": lambda: Fit(photos, start, trained=["colour"]),
        "a setting we cannot train with": lambda: Fit(
            photos, start.with_drawing("web-viewer")
        ),
        "a frozen part of another length": lambda: Fit(photos, start, frozen=some[1:]),
        "more splats than the limit": lambda: Fit(photos, start, max_splats=99),
        "frozen splats without a limit": lambda: Fit(photos, start, frozen=some),
        "too few splats to grow from": lambda: Fit(
            photos, start, frozen=some, max_splats=200
        ),
        "three points": lambda: random_start(3),
        "InstantGS for a scene that is not a locked test scene": lambda: (
            fit_with_instantgs(
                TestScene("wanderland/garden_1", Path(), {}, np.empty(0)),
                Path(),
                "quality",
            )
        ),
    }.items():
        refused(checks, what, ask)


@app.function(image=image, volumes={"/checks": volume})
@paid
def run_check() -> int:
    checks = Checks()
    truth = made_up_splat(300)
    photos = photos_of(truth)
    check_refusals(checks, photos)
    check_loss(checks)
    clean = check_plain_fits(checks, truth, photos)
    check_frozen_splats(checks, truth, photos)
    check_frozen_values(checks, truth)
    check_masks(checks, truth, photos, clean)
    check_weights(checks, truth, photos)
    check_resume(checks, truth, photos, clean)
    return checks.failed


def main() -> None:
    job = Job(
        name="check-fitting",
        work="shared base",
        note="the checks of the fitting routine",
        gpu="T4",
        expected_minutes=5,
        max_minutes=12,
    )
    [failed] = run_job(job, run_check, [()])
    if failed:
        sys.exit(f"{failed} checks failed.")
    print("All checks hold.")
