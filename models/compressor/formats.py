import argparse
import json
from collections.abc import Callable
from dataclasses import asdict
from itertools import product
from pathlib import Path
from typing import Any

import modal
import numpy as np

from models.compressor.drawings import BROWSER
from models.compressor.image import SCENES, gpu_image, scene_volume
from shared.modal_jobs import Job, paid, run_job
from shared.splats import BASE_COLOUR, POSITION, ROTATION, SIZE, Splat

with gpu_image.imports():
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    from models.compressor.chain import Settings, compress, tensors_of
    from models.compressor.exam import Exam, cameras_of, draw, evenly, grade
    from models.compressor.tool import CUDA_PALETTE, Effort, run, splat_transform
    from shared.converter import read_splat

SOURCE = SCENES / "10T6/tool/250000.ply"
FOLDER = SCENES / "formats"
VIEWS = 8
FLAT_COLOUR = 0.28209479177387814

app = modal.App(include_source=False)


def write_sog_3(target: Path) -> "Effort":
    return splat_transform(SOURCE, target, program=CUDA_PALETTE)


def write_sog_2(target: Path) -> "Effort":
    return splat_transform("--sog-version", "2", SOURCE, target, program=CUDA_PALETTE)


def write_spz(target: Path) -> "Effort":
    return splat_transform("--spz-version", "4", SOURCE, target)


def write_with_kiss_gs(target: Path) -> "Effort":
    plain = target.with_suffix(".ply")
    splat_transform("--ply-inria", SOURCE, plain)
    options = "--format sog --sorter morton --pras-schedule power_of_two"
    size = "--codebook-side 160 --seed 42"
    command = ("kissgs", "encode", plain, target, *options.split(), *size.split())
    return run(*command)


SLOW: dict[str, tuple[str, Callable[[Path], "Effort"]]] = {
    "SPZ v4, splat-transform": ("tool.spz", write_spz),
    "SOG v2, KissGsVanilla": ("kiss.sog", write_with_kiss_gs),
}
FAST: dict[str, tuple[str, Callable[[Path], "Effort"]]] = {
    "SOG v3, splat-transform": ("tool-3.sog", write_sog_3),
    "SOG v2, splat-transform": ("tool-2.sog", write_sog_2),
}


def matching_rows(before: Splat, after: Splat) -> np.ndarray:
    places = before.columns(POSITION)
    apart = np.median(cKDTree(places).query(places[::50], k=2, workers=-1)[0][:, 1])

    def features(splat: Splat) -> np.ndarray:
        return np.concatenate(
            [
                splat.columns(POSITION) / apart,
                np.sort(splat.columns(SIZE), axis=1),
                splat.columns(BASE_COLOUR),
            ],
            axis=1,
        )

    return cKDTree(features(after)).query(features(before), workers=-1)[1]


def turns_and_sizes(before: Splat, after: Splat) -> tuple[np.ndarray, np.ndarray]:
    def turns(splat: Splat) -> "Rotation":
        return Rotation.from_quat(splat.columns(ROTATION), scalar_first=True)

    forms = [
        form
        for form in product((0, 1, -1), repeat=4)
        if sum(map(abs, form)) in (1, 2, 4) and next(filter(None, form)) > 0
    ]
    theirs, ours = turns(before), turns(after)
    best_cost = np.full(len(before), np.inf)
    best_turn, best_size = np.zeros(len(before)), np.zeros((len(before), 3))
    for form in Rotation.from_quat(np.array(forms, float), scalar_first=True):
        axes = np.abs(form.as_matrix()).argmax(0)
        turn = np.degrees((theirs.inv() * (ours * form)).magnitude())
        size = np.abs(after.columns(SIZE)[:, axes] - before.columns(SIZE))
        cost = turn + 1000 * size.max(1)
        is_better = cost < best_cost
        best_cost[is_better] = cost[is_better]
        best_turn[is_better] = turn[is_better]
        best_size[is_better] = size[is_better]
    return best_turn, best_size.max(1)


def colours_from_the_side(splat: Splat, directions: np.ndarray) -> np.ndarray:
    x, y, z = directions.T
    basis = np.stack(
        [
            FLAT_COLOUR * np.ones_like(x),
            -0.4886025119029199 * y,
            0.4886025119029199 * z,
            -0.4886025119029199 * x,
            1.0925484305920792 * x * y,
            -1.0925484305920792 * y * z,
            0.31539156525252005 * (3 * z * z - 1),
            -1.0925484305920792 * x * z,
            0.5462742152960396 * (x * x - y * y),
            -0.5900435899266435 * y * (3 * x * x - y * y),
            2.890611442640554 * x * y * z,
            -0.4570457994644658 * y * (5 * z * z - 1),
            0.3731763325901154 * z * (5 * z * z - 3),
            -0.4570457994644658 * x * (5 * z * z - 1),
            1.445305721320277 * z * (x * x - y * y),
            -0.5900435899266435 * x * (x * x - 3 * y * y),
        ],
        axis=1,
    )
    return np.einsum("nk,nkc->nc", basis, splat.harmonics())


def typical_and_largest(errors: np.ndarray) -> list[float]:
    return [round(float(error), 4) for error in (np.median(errors), errors.max())]


def errors_of(before: Splat, after: Splat) -> dict[str, Any]:
    rows = matching_rows(before, after)
    after = Splat(after.table[rows])
    turn, size = turns_and_sizes(before, after)
    directions = np.random.default_rng(0).normal(size=(len(before), 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    base = after.columns(BASE_COLOUR) - before.columns(BASE_COLOUR)
    side = colours_from_the_side(after, directions) - colours_from_the_side(
        before, directions
    )
    moved = after.columns(POSITION).astype(float) - before.columns(POSITION)
    opacity = np.minimum(after.opacities(), 1) - np.minimum(before.opacities(), 1)
    return {
        "matched one to one": round(len(np.unique(rows)) / len(before), 4),
        "same order": bool((rows == np.arange(len(rows))).all()),
        "position in mm": typical_and_largest(1000 * np.linalg.norm(moved, axis=1)),
        "size in percent": typical_and_largest(100 * np.expm1(size)),
        "turn in degrees": typical_and_largest(turn),
        "opacity in percent": typical_and_largest(100 * np.abs(opacity)),
        "base colour in levels": typical_and_largest(
            255 * FLAT_COLOUR * np.abs(base).max(1)
        ),
        "colour from the side in levels": typical_and_largest(
            255 * np.abs(side).max(1)
        ),
        "largest opacity": round(float(after.opacities().max()), 4),
        "bands": round(after.harmonics().shape[1] ** 0.5) - 1,
    }


@app.function(image=gpu_image, volumes={str(SCENES): scene_volume})
@paid
def write_slowly(name: str) -> dict[str, Any]:
    FOLDER.mkdir(exist_ok=True)
    file, write = SLOW[name]
    return {"format": name, "file": file, **asdict(write(FOLDER / file))}


@app.function(image=gpu_image, volumes={str(SCENES): scene_volume})
@paid
def write_and_measure(answers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for name, (file, write) in FAST.items():
        effort = write(FOLDER / file)
        answers.append({"format": name, "file": file, **asdict(effort)})
    settings = Settings(steps=0, is_dropping_floaters=False)
    ours = compress(SOURCE, FOLDER / "ours", settings)
    for name, file in ours.files.items():
        steps = ("pick cameras", "thin", "palette", f"write {name}")
        answers.append(
            {
                "format": f"{name}, ours",
                "file": str(file.relative_to(FOLDER)),
                "seconds": sum(ours.clock.seconds[step] for step in steps),
            }
        )
    before = read_splat(SOURCE)
    cameras = evenly(cameras_of(SCENES / "10T6", "val"), VIEWS)
    given = tensors_of(before)
    exam = Exam(cameras, {BROWSER: draw(given, cameras, BROWSER)})
    for answer in answers:
        file = FOLDER / answer.pop("file")
        after = read_splat(file)
        answer["bytes"] = file.stat().st_size
        answer |= errors_of(before, after)
        drawn = draw(tensors_of(after), cameras, BROWSER)
        answer[BROWSER] = grade(drawn, exam, BROWSER)["renders"]
        print(json.dumps(answer), flush=True)
    return answers


def main() -> None:
    argparse.ArgumentParser(
        description="Write one thinned splat in every format and measure what is lost."
    ).parse_args()
    slow = Job(
        name="compressor-formats",
        work="compressor",
        note="writes one thinned splat as SPZ and with KissGsVanilla",
        expected_minutes=3,
        max_minutes=15,
        cores=4,
        memory_gib=8,
        containers=len(SLOW),
    )
    answers = run_job(slow, write_slowly, [(name,) for name in SLOW])
    fast = Job(
        name="compressor-formats",
        work="compressor",
        note="writes the same splat as SOG and measures all files after reading them",
        expected_minutes=4,
        max_minutes=12,
        gpu="T4",
        cores=4,
        memory_gib=16,
    )
    (answers,) = run_job(fast, write_and_measure, [(answers,)])
    print(json.dumps(answers, indent=1))


if __name__ == "__main__":
    main()
