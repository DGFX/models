"""How much is lost when the cameras come from the splat alone? A first look.

Three sets of cameras record the same splat. Nerfstudio trains a new splat on each
recording. All of them are compared with the given splat at real cameras that none of
the sets contains.
"""

import json
import sys
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import modal
import numpy as np

from models.splat_to_dataset.nerfstudio_program import call, nerfstudio_image, train
from models.splat_to_dataset.on_modal import (
    COMPARED,
    COUNT,
    SCENES,
    WORK,
    image,
    own_volume,
    volumes,
)
from shared.cameras import Camera
from shared.evaluation import Evaluation, Method, View, write_evaluation
from shared.modal_jobs import Job, paid, run_job
from shared.splats import POSITION, SIZE, Splat, read_ply

OURS, REAL, RANDOM = "ours", "baseline", "random"
METHODS = {
    OURS: Method("Our picker", drawing="classic"),
    REAL: Method("The real cameras", drawing="classic"),
    RANDOM: Method("Random free places", drawing="classic"),
}
CHOSEN = ("tricycle", "empty room")
CREDIT = "Splats: uCO3D by Meta, CC BY 4.0, and Wanderland by ai4ce, Apache-2.0"
HELD_OUT = 8
STEPS = 7000
NEVER = "1000000"
LOOKED = WORK / "first_look"

app = modal.App()

with image.imports():
    import cv2
    import torch

    from models.splat_to_dataset.baselines import thinned
    from models.splat_to_dataset.folder import write_folder
    from models.splat_to_dataset.scenes import (
        read_sets,
        real_cameras,
        true_up,
        with_frame,
    )
    from shared.camera_picker.picker import Picked
    from shared.renderer import render, to_tensors


def folder_of(scene: str, name: str = "") -> Path:
    return LOOKED / SCENES[scene].name / name


def poses_of(cameras: Sequence[Camera]) -> list[np.ndarray]:
    return [camera.world_to_camera for camera in cameras]


@app.function(image=image, volumes=volumes)
@paid
def record(scene: str) -> dict[str, float]:
    """Writes one folder for each set of cameras. The comparison has placed them."""
    torch.set_grad_enabled(False)
    splat = read_ply(SCENES[scene] / "splat.ply")
    real = real_cameras(SCENES[scene])
    others = [camera for number, camera in enumerate(real) if number % HELD_OUT]
    frame, placed = read_sets(COMPARED / SCENES[scene].name / "sets.json")
    sets = {
        OURS: placed[OURS],
        REAL: with_frame(frame, poses_of(thinned(others, COUNT))),
        RANDOM: placed[RANDOM],
    }
    seconds = {}
    for name, cameras in sets.items():
        started = time.monotonic()
        unknown = np.zeros(len(cameras))
        picked = Picked(tuple(cameras), unknown, unknown, true_up(SCENES[scene]), 1, ())
        write_folder(folder_of(scene, name), splat, picked)
        seconds[name] = round(time.monotonic() - started, 1)
    places = np.stack([camera.position for camera in real])
    np.savez(
        folder_of(scene) / "held_out.npz",
        poses=np.stack(poses_of(real[::HELD_OUT])),
        frame=np.array([frame.width, frame.height, *frame.focal, *frame.centre]),
        scale=1 / np.abs(places - places.mean(0)).max(),
    )
    own_volume.commit()
    return seconds


@app.function(image=nerfstudio_image, volumes={str(WORK): own_volume})
@paid
def fit(scene: str, name: str) -> str:
    folder = folder_of(scene, name)
    scale = float(np.load(folder_of(scene) / "held_out.npz")["scale"])
    started = time.monotonic()
    settings = train(
        folder,
        Path("/tmp/trained") / SCENES[scene].name / name,
        STEPS,
        (
            *("--orientation-method", "none", "--center-method", "none"),
            *("--auto-scale-poses", "False", "--scale-factor", str(scale)),
            *("--eval-mode", "all"),
        ),
        (
            *("--steps-per-eval-image", NEVER),
            *("--steps-per-eval-all-images", NEVER),
        ),
    )
    seconds = time.monotonic() - started
    exported = Path("/tmp/exported") / SCENES[scene].name / name
    call(
        *("ns-export", "gaussian-splat", "--load-config", settings),
        *("--output-dir", exported),
    )
    fitted = read_ply(exported / "splat.ply")
    size = len(fitted)
    (folder / "fitted.ply").write_bytes((exported / "splat.ply").read_bytes())
    own_volume.commit()
    return f"{scene}, {name}: {STEPS} steps in {seconds:.0f} s, {size} splats"


def enlarged(splat: Splat, by: float) -> Splat:
    table = splat.table.copy()
    for column in POSITION:
        table[column] *= by
    for column in SIZE:
        table[column] += np.log(by)
    return replace(splat, table=table)


def write_photo(path: Path, colour: "torch.Tensor") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = (colour.clamp(0, 1) * 255).round().byte().cpu().numpy()
    cv2.imwrite(str(path), pixels[..., ::-1])


@app.function(image=image, volumes=volumes)
@paid
def draw() -> int:
    torch.set_grad_enabled(False)
    target, views = LOOKED / "evaluation", []
    for scene in CHOSEN:
        saved = np.load(folder_of(scene) / "held_out.npz")
        splats = {"truth": to_tensors(read_ply(SCENES[scene] / "splat.ply"))}
        for name in METHODS:
            fitted = read_ply(folder_of(scene, name) / "fitted.ply")
            splats[name] = to_tensors(enlarged(fitted, 1 / float(saved["scale"])))
        width, height, *lens = saved["frame"].tolist()
        for number, pose in enumerate(saved["poses"], 1):
            view = f"{number:02}"
            camera = Camera(
                view, int(width), int(height), tuple(lens[:2]), tuple(lens[2:]), pose
            )
            paths = {
                name: f"{scene.replace(' ', '_')}/{view}-{name}.png" for name in splats
            }
            for name, card in splats.items():
                write_photo(
                    target / paths[name], render(card, camera, drawing="classic").colour
                )
            pictures = {name: paths[name] for name in METHODS}
            views.append(
                View(scene, view, "near", paths["truth"], pictures, camera=camera)
            )
    evaluation = Evaluation(
        work="splat to dataset",
        held_out=f"every {HELD_OUT}th real camera, drawn from the given splat",
        credit=CREDIT,
        methods=METHODS,
        views=tuple(views),
    )
    (target / "evaluation.json").write_bytes(write_evaluation(evaluation))
    own_volume.commit()
    return len(views)


def job_of(part: str, note: str, gpu: str, expected: float, most: float) -> Job:
    return Job(
        name=f"first-look-{part}",
        work="splat to dataset",
        note=note,
        gpu=gpu,
        cores=2,
        memory_gib=12,
        expected_minutes=expected,
        max_minutes=most,
    )


def main() -> None:
    part, *rest = sys.argv[1:]
    if part == "record":
        chosen = rest or CHOSEN
        job = job_of(part, "records two splats with three sets of cameras", "T4", 3, 8)
        print(json.dumps(run_job(job, record, [(scene,) for scene in chosen])))
    elif part == "fit":
        gpu, *chosen = rest
        for scene in chosen or CHOSEN:
            job = job_of(part, f"fits three splats, {STEPS} steps each", gpu, 9, 18)
            inputs = [(scene, name) for name in METHODS]
            print("\n".join(run_job(job, fit, inputs)))
    else:
        job = job_of(part, "draws the fitted splats at held-out cameras", "T4", 2, 6)
        print(run_job(job, draw, [()]), "views are ready for `uv run evaluate`")


if __name__ == "__main__":
    main()
