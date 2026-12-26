"""Judges the splats that came with a source on the photos that did not train them."""

import statistics
from argparse import ArgumentParser
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from itertools import batched

import modal
import numpy as np

from data.copying import SCENES, WORK, change_scenes, volume
from shared.evaluate import with_picture_metrics
from shared.gpu_image import gpu_image
from shared.modal_jobs import Job, paid, run_job
from shared.training_scenes import (
    FinishedSplat,
    Purpose,
    open_training_scene,
    read_training_list,
    with_scene_lists,
)

PURPOSES: dict[str, Purpose] = {
    "train": "train",
    "val": "val",
    "locked": "final table",
}

image = with_scene_lists(
    with_picture_metrics(gpu_image)
    .uv_pip_install("opencv-python-headless==5.1.0.95")
    .add_local_python_source("data", "shared")
)
app = modal.App(image=image)
with image.imports():
    import torch

    from shared.fitting import FitPhoto
    from shared.picture_metrics import PictureMetrics
    from shared.renderer import render_colour, to_tensors
    from shared.splats import Splat, read_ply


def purpose_of(name: str) -> Purpose:
    """The numbers of a splat belong to the collection, so locked scenes get them too."""
    return PURPOSES[read_training_list()[name]["split"]]


@cache
def picture_metrics() -> "PictureMetrics":
    return PictureMetrics("cuda")


def judge(
    splat: "Splat", photos: "Mapping[str, FitPhoto]"
) -> tuple[dict[str, dict[str, float]], dict[str, np.ndarray]]:
    """Returns the scores of each photo, and what the splat shows in its place."""
    tensors = to_tensors(splat)
    scores, drawn = {}, {}
    for name, photo in photos.items():
        with torch.inference_mode():
            colour = render_colour(tensors, photo.camera).clamp(0, 1)
        drawn[name] = (colour * 255).round().byte().cpu().numpy()
        scores[name] = picture_metrics().compare(drawn[name], photo.picture)
    return scores, drawn


def mean_scores(scores: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    metrics = next(iter(scores.values()))
    return {
        metric: statistics.fmean(found[metric] for found in scores.values())
        for metric in metrics
    }


def read_with_fair_photos(
    finished: FinishedSplat,
) -> "tuple[Splat, dict[str, FitPhoto]]":
    return read_ply(finished.path), {
        photo.name: FitPhoto(photo.read_picture(), photo.camera)
        for photo in finished.fair_photos
        if photo.camera
    }


@app.function(volumes={str(SCENES): volume})
@paid
def judge_scenes(names: Sequence[str]) -> dict[str, dict[str, float]]:
    def read(name: str) -> "tuple[Splat, dict[str, FitPhoto]] | None":
        splats = open_training_scene(name, purpose_of(name)).splats
        has_fair_photos = splats and splats[0].fair_photos
        return read_with_fair_photos(splats[0]) if has_fair_photos else None

    found = {}
    with ThreadPoolExecutor(8) as threads:
        # Not all at once, because they would not fit into the memory.
        for some in batched(names, 8):
            for name, parts in zip(some, threads.map(read, some), strict=True):
                if parts:
                    scores, _ = judge(*parts)
                    found[name] = {**mean_scores(scores), "photos": len(scores)}
    change_scenes({name: {"splat_scores": scores} for name, scores in found.items()})
    return found


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--first", type=int, help="only so many scenes")
    options = parser.parse_args()
    names = [
        name
        for name, row in read_training_list().items()
        if row["source"] == options.source
        and row["photo_roles"] == "known"
        and row["photos"] != "0"
    ][: options.first]
    job = Job(
        name="judge-splats",
        work=WORK,
        note=f"judges the splats of {len(names)} scenes of {options.source}",
        expected_minutes=1 + len(names) / 60,
        max_minutes=10 + len(names) / 15,
        gpu="T4",
        cores=2,
        memory_gib=8,
    )
    (found,) = run_job(job, judge_scenes, [(names,)])
    print(f"judged the splats of {len(found)} of {len(names)} scenes")
    for score in next(iter(found.values())):
        ordered = sorted(found, key=lambda name: found[name][score])
        shown = [ordered[place] for place in (0, len(ordered) // 2, -1)]
        print(
            f"{score} lowest, middle, highest: "
            + ", ".join(f"{found[name][score]:.3f} ({name})" for name in shown)
        )
