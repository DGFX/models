"""How much is lost when the cameras come from the splat alone? A first look.

Three sets of cameras record the same splat. Nerfstudio trains a new splat on each
recording. All of them are compared with the given splat at real cameras that none of
the sets contains. The last part trains nothing and says why the results differ.
"""

import math
import sys
import time
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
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
CHOSEN = ("tricycle", "room")
HELD_OUT = 8
STEPS = 7000
NEVER = "1000000"
DEGREES_APART = (15, 60)
TIMES_SHOWN = ((0, 0), (1, 2), (3, 5), (6, 10), (11, 20), (21, COUNT))
LOOKED = WORK / "first_look"

app = modal.App()

with image.imports():
    import cv2
    import torch

    from models.splat_to_dataset.baselines import thinned
    from models.splat_to_dataset.folder import write_folder
    from models.splat_to_dataset.judge import SmallViews
    from models.splat_to_dataset.scenes import (
        credit_of,
        read_sets,
        real_cameras,
        true_up,
        with_frame,
    )
    from shared.camera_picker.looks import Frame
    from shared.camera_picker.picker import Picked
    from shared.renderer import SplatTensors, render_colour, to_tensors


def folder_of(scene: str, name: str = "") -> Path:
    return LOOKED / SCENES[scene].name / name


def poses_of(cameras: Sequence[Camera]) -> list[np.ndarray]:
    return [camera.world_to_camera for camera in cameras]


def placed_in(scene: str) -> tuple["Frame", dict[str, list[Camera]]]:
    """The cameras that `prove_cameras` has placed."""
    return read_sets(COMPARED / SCENES[scene].name / "sets.json")


def recorded_by(scene: str) -> dict[str, list[Camera]]:
    """The three sets of cameras to learn from."""
    real = real_cameras(SCENES[scene])
    others = [camera for number, camera in enumerate(real) if number % HELD_OUT]
    frame, placed = placed_in(scene)
    return {
        OURS: placed[OURS],
        REAL: with_frame(frame, poses_of(thinned(others, COUNT))),
        RANDOM: placed[RANDOM],
    }


@app.function(image=image, volumes=volumes)
@paid
def record(scene: str) -> str:
    """Writes one folder for each set of cameras."""
    torch.set_grad_enabled(False)
    splat = read_ply(SCENES[scene] / "splat.ply")
    real, sets = real_cameras(SCENES[scene]), recorded_by(scene)
    frame, _ = placed_in(scene)
    for name, cameras in sets.items():
        unknown = np.zeros(len(cameras))
        picked = Picked(tuple(cameras), unknown, unknown, true_up(SCENES[scene]), 1, ())
        write_folder(folder_of(scene, name), splat, picked)
    places = np.stack([camera.position for camera in real])
    np.savez(
        folder_of(scene) / "held_out.npz",
        poses=np.stack(poses_of(real[::HELD_OUT])),
        frame=np.array([frame.width, frame.height, *frame.focal, *frame.centre]),
        scale=1 / np.abs(places - places.mean(0)).max(),
    )
    own_volume.commit()
    return f"{scene}: {len(sets)} recordings, {', '.join(sets)}"


def fit_to(scene: str, name: str) -> str:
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
    return f"{scene}, {name}: {STEPS} steps in {seconds:.0f} s, {size} splats"


@app.function(image=nerfstudio_image, volumes={str(WORK): own_volume})
@paid
def fit(scene: str) -> str:
    """Fits a splat to each of the three recordings, all at the same time."""
    with ThreadPoolExecutor() as pool:
        lines = list(pool.map(fit_to, [scene] * len(METHODS), METHODS))
    own_volume.commit()
    return "\n".join(lines)


def enlarged(splat: Splat, by: float) -> Splat:
    table = splat.table.copy()
    for column in POSITION:
        table[column] *= by
    for column in SIZE:
        table[column] += np.log(by)
    return replace(splat, table=table)


def kept_out(scene: str) -> list[Camera]:
    saved = np.load(folder_of(scene) / "held_out.npz")
    width, height, *lens = saved["frame"].tolist()
    return [
        Camera(
            f"{number:02}",
            int(width),
            int(height),
            tuple(lens[:2]),
            tuple(lens[2:]),
            pose,
        )
        for number, pose in enumerate(saved["poses"], 1)
    ]


def trained(scene: str) -> dict[str, "SplatTensors"]:
    """The three splats that were trained on recordings, in the units of the scene."""
    scale = float(np.load(folder_of(scene) / "held_out.npz")["scale"])
    fitted = {name: read_ply(folder_of(scene, name) / "fitted.ply") for name in METHODS}
    return {
        name: to_tensors(enlarged(splat, 1 / scale)) for name, splat in fitted.items()
    }


def write_photo(path: Path, colour: "torch.Tensor") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = (colour.clamp(0, 1) * 255).round().byte().cpu().numpy()
    cv2.imwrite(str(path), pixels[..., ::-1])


@app.function(image=image, volumes=volumes)
@paid
def draw() -> str:
    torch.set_grad_enabled(False)
    target, views = LOOKED / "evaluation", []
    for scene in CHOSEN:
        given = to_tensors(read_ply(SCENES[scene] / "splat.ply"))
        splats = {"truth": given, **trained(scene)}
        for camera in kept_out(scene):
            view = camera.name
            paths = {
                name: f"{scene.replace(' ', '_')}/{view}-{name}.png" for name in splats
            }
            for name, card in splats.items():
                write_photo(
                    target / paths[name], render_colour(card, camera, "classic")
                )
            pictures = {name: paths[name] for name in METHODS}
            views.append(
                View(scene, view, "near", paths["truth"], pictures, camera=camera)
            )
    evaluation = Evaluation(
        work="splat to dataset",
        held_out=f"every {HELD_OUT}th real camera, drawn from the given splat",
        credit=" and ".join(credit_of(SCENES[scene]) for scene in CHOSEN),
        methods=METHODS,
        views=tuple(views),
    )
    (target / "evaluation.json").write_bytes(write_evaluation(evaluation))
    own_volume.commit()
    return f"{len(views)} views are ready for `uv run evaluate`"


def missed(
    given: "SplatTensors",
    splats: dict[str, "SplatTensors"],
    cameras: Sequence[Camera],
) -> dict[str, "torch.Tensor"]:
    """The squared error of each trained splat at every pixel of every picture."""
    squares = {name: [] for name in splats}
    for camera in cameras:
        right = render_colour(given, camera, "classic").clamp(0, 1)
        for name, card in splats.items():
            drawn = render_colour(card, camera, "classic").clamp(0, 1)
            squares[name].append((drawn - right).square().mean(-1))
    return {name: torch.stack(pictures) for name, pictures in squares.items()}


def decibels(squares: "torch.Tensor") -> float:
    return float(-10 * squares.mean().log10())


def by_place(
    given: "SplatTensors",
    splats: dict[str, "SplatTensors"],
    places: dict[str, list[Camera]],
) -> list[list[str]]:
    """The mean PSNR of each trained splat at every set of cameras."""
    rows = {name: [METHODS[name].name] for name in splats}
    for cameras in places.values():
        for name, squares in missed(given, splats, cameras).items():
            rows[name].append(f"{np.mean([decibels(one) for one in squares]):.1f}")
    return list(rows.values())


def by_times_shown(
    given: "SplatTensors",
    splats: dict[str, "SplatTensors"],
    recorded: dict[str, list[Camera]],
    cameras: Sequence[Camera],
) -> Iterator[list[str]]:
    """The PSNR of all pixels whose spot the recording shows equally often.

    Only pictures from nearly the same side count. In brackets the share of the pixels.
    """
    views = SmallViews.of(given, cameras)
    for name, squares in missed(given, splats, cameras).items():
        small = torch.nn.functional.adaptive_avg_pool2d(
            squares[:, None], views.depth.shape[1:]
        ).flatten(1)
        recording = SmallViews.of(given, recorded[name])
        for degrees in DEGREES_APART:
            side = math.cos(math.radians(degrees))
            spots = zip(views.eyes, views.points, strict=True)
            times = torch.stack([recording.showing(*spot, side) for spot in spots])
            parts = [(times >= least) & (times <= most) for least, most in TIMES_SHOWN]
            yield [
                f"{METHODS[name].name}, within {degrees} degrees",
                f"{times.median()}",
                *(
                    f"{decibels(small[part]):.1f} ({part.float().mean():.0%})"
                    for part in parts
                ),
            ]


def table(heads: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    lines = [heads, ["---"] + ["---:"] * (len(heads) - 1), *rows]
    return "".join(f"| {' | '.join(line)} |\n" for line in lines)


@app.function(image=image, volumes=volumes)
@paid
def explain(scene: str) -> str:
    """Where each trained splat is good, and how often its recording shows a spot."""
    torch.set_grad_enabled(False)
    given, splats = to_tensors(read_ply(SCENES[scene] / "splat.ply")), trained(scene)
    recorded, kept, (_, placed) = recorded_by(scene), kept_out(scene), placed_in(scene)
    places = {
        "kept-out real cameras": kept,
        "clean random places": placed["random_checked"],
        "farthest view": placed["farthest"],
        **{f"set of {METHODS[name].name}": recorded[name] for name in METHODS},
    }
    shown = [f"{least} to {most}" for least, most in TIMES_SHOWN]
    return "\n".join(
        [
            table([f"{scene}, trained on", *places], by_place(given, splats, places)),
            table(
                [f"{scene}, trained on", "middle", *shown],
                by_times_shown(given, splats, recorded, kept),
            ),
        ]
    )


PARTS = {
    "record": (record, "T4", 2, 12, 1, 4),
    "fit": (fit, "L4", 4, 20, 8, 14),
    "draw": (draw, "T4", 2, 12, 2, 6),
    "explain": (explain, "T4", 2, 12, 1, 4),
}


def main() -> None:
    part, *chosen = sys.argv[1:]
    function, gpu, cores, memory_gib, expected, most = PARTS[part]
    scenes = chosen or CHOSEN
    inputs = [()] if function is draw else [(scene,) for scene in scenes]
    job = Job(
        name=f"first-look-{part}",
        work="splat to dataset",
        note=f"the first look at three sets of cameras, part {part}: "
        f"{', '.join(scenes)}",
        gpu=gpu,
        cores=cores,
        memory_gib=memory_gib,
        expected_minutes=expected * len(inputs),
        max_minutes=most * len(inputs),
    )
    print("\n".join(map(str, run_job(job, function, inputs))))


if __name__ == "__main__":
    main()
