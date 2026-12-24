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

import cv2
import modal
import numpy as np

from models.splat_to_dataset.nerfstudio import call, nerfstudio_image, train
from shared.camera_picker.image import with_camera_picker
from shared.cameras import Camera, pinhole_cameras, read_colmap
from shared.evaluation import Evaluation, Method, View, write_evaluation
from shared.gpu_image import gpu_image
from shared.modal_jobs import Job, paid, run_job
from shared.splats import POSITION, SIZE, Splat, read_ply

OURS, REAL, RANDOM = "ours", "baseline", "random"
METHODS = {
    OURS: Method("Our picker", drawing="classic"),
    REAL: Method("The real cameras", drawing="classic"),
    RANDOM: Method("Random free cameras", drawing="classic"),
}
SCENES = {
    "tricycle": ("/scenes/uco3d/74-1379-27044", 100),
    "empty room": ("/work/scenes/11RJ4JOdXaDyGqkcyILY-RlltY3pnbPwO", 150),
}
CREDIT = "Splats: uCO3D by Meta, CC BY 4.0, and Wanderland by ai4ce, Apache-2.0"
HELD_OUT = 8
MOST_PIXELS = 800
STEPS = 7000
NEVER = "1000000"
WORK = Path("/work/first_look")

app = modal.App()
image = with_camera_picker(gpu_image).add_local_python_source("shared", "models")
scenes_volume = modal.Volume.from_name(
    "dgfx-models-training-scenes"
).with_mount_options(read_only=True)
own_volume = modal.Volume.from_name(
    "dgfx-models-splat-to-dataset", create_if_missing=True
)

with image.imports():
    import torch

    from models.splat_to_dataset.baselines import random_free, thinned
    from models.splat_to_dataset.folder import write_folder
    from shared.camera_picker.explore import explore
    from shared.camera_picker.looks import Frame
    from shared.camera_picker.picker import Picked, choose
    from shared.renderer import render, to_tensors


def folder_of(scene: str, name: str = "") -> Path:
    return WORK / scene.replace(" ", "_") / name


def with_frame(camera: Camera, frame: "Frame", number: int) -> Camera:
    return Camera(
        f"{number:04}.png",
        frame.width,
        frame.height,
        frame.focal,
        frame.centre,
        camera.world_to_camera,
    )


def common_frame(cameras: Sequence[Camera]) -> "Frame":
    camera = cameras[0]
    shrink = MOST_PIXELS / max(camera.width, camera.height)
    small = camera.resized(round(camera.width * shrink), round(camera.height * shrink))
    return Frame(
        small.width, small.height, small.focal, (small.width / 2, small.height / 2)
    )


@app.function(image=image, volumes={"/scenes": scenes_volume, "/work": own_volume})
@paid
def record(scene: str) -> dict[str, float]:
    torch.set_grad_enabled(False)
    source, count = SCENES[scene]
    splat = read_ply(Path(source) / "splat.ply")
    found = pinhole_cameras(read_colmap(Path(source) / "sparse" / "0"))
    real = [found[name] for name in sorted(found)]
    held_out = real[::HELD_OUT]
    others = [camera for number, camera in enumerate(real) if number % HELD_OUT]
    frame = common_frame(real)
    started = time.monotonic()
    explored = explore(splat, frame, None, None, torch.Generator().manual_seed(0))
    picked = choose(explored, count)
    seconds = {"pick": time.monotonic() - started}
    generator = torch.Generator().manual_seed(1)
    kept = [
        with_frame(camera, frame, number)
        for number, camera in enumerate(thinned(others, count), 1)
    ]
    sets = {
        OURS: picked.cameras,
        REAL: tuple(kept),
        RANDOM: tuple(random_free(explored, count, generator)),
    }
    for name, cameras in sets.items():
        started = time.monotonic()
        nothing = np.zeros(len(cameras))
        chosen = Picked(
            cameras, nothing, nothing, picked.up, picked.up_certainty, picked.warnings
        )
        write_folder(folder_of(scene, name), splat, chosen)
        seconds[f"write {name}"] = time.monotonic() - started
    places = np.stack([camera.position for camera in real])
    reach = float(np.abs(places - places.mean(0)).max())
    test = [
        with_frame(camera, frame, number) for number, camera in enumerate(held_out, 1)
    ]
    np.savez(
        folder_of(scene) / "held_out.npz",
        poses=np.stack([camera.world_to_camera for camera in test]),
        frame=np.array([frame.width, frame.height, *frame.focal, *frame.centre]),
        scale=1 / reach,
    )
    own_volume.commit()
    return {name: round(value, 1) for name, value in seconds.items()}


@app.function(image=nerfstudio_image, volumes={"/work": own_volume})
@paid
def fit(scene: str, name: str, steps: int) -> str:
    folder = folder_of(scene, name)
    scale = float(np.load(folder_of(scene) / "held_out.npz")["scale"])
    started = time.monotonic()
    settings = train(
        folder,
        Path("/tmp/trained") / scene / name,
        steps,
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
    exported = Path("/tmp/exported") / scene / name
    call(
        *("ns-export", "gaussian-splat", "--load-config", settings),
        *("--output-dir", exported),
    )
    fitted = read_ply(exported / "splat.ply")
    size = len(fitted)
    (folder / "fitted.ply").write_bytes((exported / "splat.ply").read_bytes())
    own_volume.commit()
    return f"{scene}, {name}: {steps} steps in {seconds:.0f} s, {size} splats"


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


@app.function(image=image, volumes={"/scenes": scenes_volume, "/work": own_volume})
@paid
def draw() -> int:
    torch.set_grad_enabled(False)
    target, views = WORK / "evaluation", []
    for scene, (source, _) in SCENES.items():
        saved = np.load(folder_of(scene) / "held_out.npz")
        splats = {"truth": to_tensors(read_ply(Path(source) / "splat.ply"))}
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
        job = job_of(part, "records two splats with three sets of cameras", "T4", 4, 10)
        for scene in rest or SCENES:
            print(json.dumps(run_job(job, record, [(scene,)])))
    elif part == "fit":
        gpu, steps, *chosen = rest
        for scene in chosen or SCENES:
            job = job_of(part, f"fits three splats, {steps} steps", gpu, 9, 20)
            inputs = [(scene, name, int(steps)) for name in METHODS]
            print("\n".join(run_job(job, fit, inputs)))
    else:
        job = job_of(part, "draws the fitted splats at held-out cameras", "T4", 2, 6)
        print(run_job(job, draw, [()]), "views are ready for `uv run evaluate`")


if __name__ == "__main__":
    main()
