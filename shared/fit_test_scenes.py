from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from statistics import fmean
from typing import Any

import modal
from modal.workspace import Workspace

from shared.checks import Checks
from shared.copy_test_scenes import VOLUME_FOLDER, volume
from shared.copy_test_scenes import image as small_image
from shared.evaluate import evaluate
from shared.evaluation import Evaluation, Method, View, write_evaluation
from shared.gpu_image import gpu_image
from shared.instantgs import fit_with_instantgs, instantgs_image
from shared.locked_scenes import SCENE_LIST, open_test_scene, read_scene_list
from shared.modal_jobs import Checkpoint, Job, paid, run_job
from shared.splats import Splat, read_ply, write_ply

FITS = "dgfx-models-fits"
FITS_FOLDER = Path("/fits")
CREDIT = "Photos: Mip-NeRF 360 (Barron and others, CC BY 4.0), Eyeful Tower (Meta, MIT)"
GSPLAT_7000 = {
    "bicycle": 23.71,
    "bonsai": 29.66,
    "counter": 27.14,
    "garden": 26.30,
    "kitchen": 28.86,
    "room": 29.21,
    "stump": 25.62,
}
GSPLAT_30000 = {
    "bicycle": 25.22,
    "bonsai": 32.06,
    "counter": 29.02,
    "garden": 27.32,
    "kitchen": 31.16,
    "room": 31.36,
    "stump": 26.53,
}
INSTANTGS = {
    "bicycle": 25.86,
    "bonsai": 32.51,
    "counter": 29.64,
    "garden": 27.98,
    "kitchen": 32.17,
    "room": 32.01,
    "stump": 27.26,
}
PSNR_OF_THE_AUTHORS = {
    "published-7000": GSPLAT_7000,
    "published": GSPLAT_30000,
    "large": INSTANTGS,
}


@dataclass(frozen=True)
class Recipe:
    minutes: float
    steps: int
    max_splats: int | None = None
    also_keep: tuple[int, ...] = ()


GSPLAT_RECIPES = {
    "published": Recipe(minutes=15, steps=30_000, also_keep=(7000,)),
    "reference": Recipe(minutes=6, steps=15_000, max_splats=1_000_000),
    "short": Recipe(minutes=1, steps=1000, max_splats=1_000_000),
}

fits = modal.Volume.from_name(FITS, create_if_missing=True, version=2)
folders: dict[str | PurePosixPath, modal.Volume | modal.CloudBucketMount] = {
    str(FITS_FOLDER): fits,
    str(VOLUME_FOLDER): volume.with_mount_options(read_only=True),
}


def with_our_code(image: modal.Image) -> modal.Image:
    return image.add_local_file(
        SCENE_LIST, "/root/data/test-scenes.json"
    ).add_local_python_source("shared")


gsplat_app, instantgs_app, publish_app = modal.App(), modal.App(), modal.App()
gsplat_image = with_our_code(gpu_image)
with gsplat_image.imports():
    import torch
    from PIL import Image

    from shared.fitting import Fit, read_photos, splat_from_points
    from shared.renderer import SplatTensors, render, to_tensors


def keep(
    name: str, method: str, splat: Splat, minutes: float, usd: float, memory_gb: float
) -> dict[str, Any]:
    folder = FITS_FOLDER / name
    folder.mkdir(parents=True, exist_ok=True)
    write_ply(folder / f"{method}.ply", splat)
    numbers = {
        "splats": len(splat),
        "minutes": minutes,
        "usd": usd,
        "memory_gb": memory_gb,
    }
    (folder / f"{method}.json").write_text(json.dumps(numbers))
    fits.commit()
    return numbers


@gsplat_app.function(image=gsplat_image, volumes=folders)
@paid
def fit_with_gsplat(name: str, method: str, usd_per_minute: float) -> dict[str, Any]:
    started = time.monotonic()
    recipe = GSPLAT_RECIPES[method]
    scene = open_test_scene(name, "fit")
    state = FITS_FOLDER / name / f"{method}.pt"
    fit = Fit(
        read_photos(scene.photos, scene.cameras),
        splat_from_points(
            scene.points["position"], scene.points["colour"], recipe.max_splats
        ),
        steps=recipe.steps,
        max_splats=recipe.max_splats,
        checkpoint=Checkpoint(state, fits, every_seconds=300),
    )
    numbers = {}
    for step in (*recipe.also_keep, recipe.steps):
        if fit.step <= step:
            fit.train(until=step)
            minutes = (time.monotonic() - started) / 60
            numbers = keep(
                name,
                method if step == recipe.steps else f"{method}-{step}",
                fit.splat(),
                minutes,
                minutes * usd_per_minute,
                torch.cuda.max_memory_allocated() / 1e9,
            )
    state.unlink(missing_ok=True)
    return numbers


@instantgs_app.function(image=with_our_code(instantgs_image), volumes=folders)
@paid
def fit_large(name: str, method: str, usd_per_minute: float) -> dict[str, Any]:
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as folder:
        scene = open_test_scene(name, "fit")
        fit = fit_with_instantgs(scene, Path(folder), "quality")
    minutes = (time.monotonic() - started) / 60
    return keep(
        name, method, fit.splat, minutes, minutes * usd_per_minute, fit.memory_gb
    )


def fit_scenes(method: str, names: Sequence[str], gpu: str) -> None:
    minutes = GSPLAT_RECIPES[method].minutes if method in GSPLAT_RECIPES else 1
    containers = min(3, len(names))
    expected_minutes = 1 + minutes * len(names) / containers
    job = Job(
        name=f"fit-{method}",
        work="shared base",
        note=f"{method} fits of {len(names)} test scenes",
        gpu=gpu,
        expected_minutes=expected_minutes,
        max_minutes=2.5 * expected_minutes + 5,
        cores=2 if method in GSPLAT_RECIPES else 4,
        memory_gib=12 if method in GSPLAT_RECIPES else 24,
        containers=containers,
        retries=2,
    )
    rates = Workspace.from_context().billing.rates()
    usd_per_minute = float(job.hourly_usd(rates)) / 60
    function = fit_with_gsplat if method in GSPLAT_RECIPES else fit_large
    answers = run_job(job, function, [(name, method, usd_per_minute) for name in names])
    for name, numbers in zip(names, answers, strict=True):
        print(
            f"{name}: {numbers['splats']:,} splats, {numbers['minutes']:.1f} minutes, "
            f"{numbers['usd']:.3f} USD, {numbers['memory_gb']:.1f} GB on the {gpu}"
        )


@gsplat_app.function(image=gsplat_image, volumes=folders)
@paid
def draw_views(
    name: str, methods: Mapping[str, str], folder: str
) -> tuple[list[View], dict[str, str]]:
    scene = open_test_scene(name, "evaluate")
    chosen = list(scene.cameras)[:: 3 if name.startswith("eyefultower") else 1]
    flat = {photo: f"{name}/{photo.replace('/', '-')}" for photo in chosen}
    target = FITS_FOLDER / folder
    (target / name).mkdir(parents=True, exist_ok=True)
    for photo in chosen:
        shutil.copyfile(scene.photos / photo, target / flat[photo])

    def draw(splat: SplatTensors, photo: str) -> Image.Image:
        with torch.no_grad():
            colour = render(splat, scene.cameras[photo]).colour.clamp(0, 1)
        return Image.fromarray((colour * 255).round().byte().cpu().numpy())

    drawings = {}
    with ThreadPoolExecutor(8) as pool:
        for key, method in methods.items():
            splat = to_tensors(read_ply(FITS_FOLDER / name / f"{method}.ply"))
            drawings[key] = splat.trained_with
            saving = [
                pool.submit(
                    draw(splat, photo).save,
                    target / f"{flat[photo]}-{key}.png",
                    compress_level=1,
                )
                for photo in chosen
            ]
            for picture in saving:
                picture.result()
    fits.commit()
    views = [
        View(
            scene=name,
            name=photo,
            distance="near",
            truth=flat[photo],
            pictures={key: f"{flat[photo]}-{key}.png" for key in methods},
        )
        for photo in chosen
    ]
    return views, drawings


def compare(output: Path, methods: Sequence[str], names: Sequence[str]) -> None:
    if (output / "result.json").exists():
        sys.exit(f"{output} already holds a result. Name a new folder or remove it.")
    keys = dict(zip(("ours", "baseline", *methods[2:]), methods, strict=False))
    numbers = {
        (name, key): json.loads(b"".join(fits.read_file(f"{name}/{method}.json")))
        for name in names
        for key, method in keys.items()
    }
    folder = f"comparisons/{output.name}"
    minutes = 1 + 0.4 * len(names) * len(methods)
    job = Job(
        name="draw-test-scenes",
        work="shared base",
        note=f"draws the held-out views of {len(names)} test scenes",
        gpu="T4",
        expected_minutes=minutes,
        max_minutes=3 * minutes + 3,
        cores=4,
        memory_gib=12,
    )
    drawn = run_job(job, draw_views, [(name, keys, folder) for name in names])
    evaluation = Evaluation(
        work="shared base",
        held_out="every 8th photo of Mip-NeRF 360, and every 3rd photo of the "
        "held-out camera of a room",
        credit=CREDIT,
        methods={
            key: Method(
                method,
                drawn[0][1][key],
                fmean(numbers[name, key]["usd"] for name in names),
            )
            for key, method in keys.items()
        },
        views=tuple(view for views, _ in drawn for view in views),
    )
    with fits.batch_upload(force=True) as batch:
        batch.put_file(
            io.BytesIO(write_evaluation(evaluation)), f"{folder}/evaluation.json"
        )
    evaluate(FITS, folder, output)
    fits.remove_file(folder, recursive=True)

    by_scene = json.loads((output / "result.json").read_text())["groups"]["near"][
        "by_scene"
    ]
    lines = [
        "| Scene | Fit | PSNR | SSIM | LPIPS alex | LPIPS vgg | Splats | Minutes | USD |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    checks = Checks()
    for name in names:
        for key, method in keys.items():
            scores, costs = by_scene[key][name], numbers[name, key]
            lines.append(
                f"| `{name}` | {method} | {scores['psnr']:.2f} | {scores['ssim']:.3f} "
                f"| {scores['lpips_alex']:.3f} | {scores['lpips_vgg']:.3f} "
                f"| {costs['splats']:,} | {costs['minutes']:.1f} | {costs['usd']:.3f} |"
            )
            of_the_authors = PSNR_OF_THE_AUTHORS.get(method, {}).get(name.split("/")[1])
            if of_the_authors is not None:
                checks.expect(
                    scores["psnr"] > of_the_authors - 0.3,
                    f"{name}, {method}: {scores['psnr']:.2f} dB, "
                    f"the authors of the method publish {of_the_authors:.2f} dB",
                )
    (output / "scenes.md").write_text("\n".join([*lines, ""]))
    print("\n".join(lines))
    checks.finish()


@publish_app.function(
    image=small_image,
    volumes={str(FITS_FOLDER): fits, str(VOLUME_FOLDER): volume},
)
@paid
def publish_scene(name: str) -> None:
    for method, file in (("large", "splat.ply"), ("reference", "reference.ply")):
        shutil.copyfile(
            FITS_FOLDER / name / f"{method}.ply", VOLUME_FOLDER / name / file
        )
    volume.commit()


def publish(names: Sequence[str]) -> None:
    job = Job(
        name="publish-splats",
        work="shared base",
        note=f"copies the splats of {len(names)} test scenes to their volume",
        expected_minutes=3,
        max_minutes=15,
        memory_gib=4,
    )
    run_job(job, publish_scene, [(name,) for name in names])
    print("Now run `uv run check-test-scenes --record-splats`.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Makes the splats of the test scenes and measures them. "
        "shared/README.md explains the methods."
    )
    tasks = parser.add_subparsers(dest="task", required=True)
    fitting = tasks.add_parser("fit", help="fit scenes and keep the splats")
    fitting.add_argument("method", choices=[*GSPLAT_RECIPES, "large"])
    fitting.add_argument("scenes", nargs="*", help="all scenes when none is named")
    fitting.add_argument("--gpu", help="L4 for `large`, L40S for the other methods")
    comparing = tasks.add_parser("compare", help="draw and measure finished fits")
    comparing.add_argument("output", type=Path, help="the local folder for the result")
    comparing.add_argument("methods", nargs="+", help="the first one counts as ours")
    comparing.add_argument("--scenes", nargs="+", help="all scenes when none is named")
    publishing = tasks.add_parser("publish", help="copy the splats to the test scenes")
    publishing.add_argument("scenes", nargs="*", help="all scenes when none is named")
    options = parser.parse_args()
    names = options.scenes or list(read_scene_list()["scenes"])
    match options.task:
        case "fit":
            card = "L4" if options.method == "large" else "L40S"
            fit_scenes(options.method, names, options.gpu or card)
        case "compare":
            compare(options.output, options.methods, names)
        case "publish":
            publish(names)
