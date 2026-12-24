"""Compares the camera picker with other ways to place the same number of cameras."""

import json
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import modal
import numpy as np

from shared.camera_picker.image import with_camera_picker
from shared.cameras import Camera, pinhole_cameras, read_colmap
from shared.gpu_image import gpu_image
from shared.modal_jobs import Job, paid, run_job
from shared.pictures import SheetRow, draw_sheet
from shared.splats import read_ply

COUNT = 100
POOL = 500
MOST_REAL = 200
MOST_PIXELS = 800
TILES = 8
TILE_PIXELS = 256
OURS = "our picker"
WANDERLAND_UP = (0.0, -1.0, 0.0)
SCENES = {
    "empty room": "/work/scenes/11RJ4JOdXaDyGqkcyILY-RlltY3pnbPwO",
    "place with floaters": "/work/scenes/1JchhI35-7G_50NBwiqziTcMeebhEPqkU",
    "large place": "/work/scenes/1oamAvfZtpNHRRCTajLMU5PD04GY77Xlr",
    "tricycle": "/scenes/uco3d/74-1379-27044",
    "bun": "/scenes/uco3d/1-96184-18107",
}
COLUMNS = {
    "pairs": "covered pairs",
    "real_pairs": "covered pairs of the real cameras",
    "surface": "covered surface",
    "inside": "inside something",
    "nothing": "looking at nothing",
    "broken": "broken part of the pictures, mean",
    "worst": "worst picture",
}
FOLDER = Path("research/splat_to_dataset")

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

    from models.splat_to_dataset.baselines import (
        clean_looks,
        farthest,
        least_covered,
        orbit,
        random_free,
        thinned,
    )
    from models.splat_to_dataset.judge import Judge, Measured
    from shared.camera_picker.explore import explore, usual_distance
    from shared.camera_picker.looks import Frame
    from shared.camera_picker.picker import choose
    from shared.renderer import SplatTensors, render


@dataclass(frozen=True)
class Compared:
    scene: str
    up_off: float
    up_certainty: float
    real_up_off: float
    seconds: float
    memory_gb: float
    rows: dict[str, dict[str, float]]
    warnings: tuple[str, ...]
    sheets: dict[str, bytes]


def degrees_between(one: np.ndarray, other: np.ndarray) -> float:
    cosine = one @ other / np.linalg.norm(one) / np.linalg.norm(other)
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def usual_frame(cameras: Sequence[Camera]) -> "Frame":
    """The size and the lens in the middle of all real ones, without its shift."""
    middle = sorted(cameras, key=lambda camera: camera.focal[0] / camera.width)
    camera = middle[len(middle) // 2]
    shrink = MOST_PIXELS / max(camera.width, camera.height)
    small = camera.resized(round(camera.width * shrink), round(camera.height * shrink))
    return Frame(
        small.width, small.height, small.focal, (small.width / 2, small.height / 2)
    )


def up_of(folder: Path) -> np.ndarray:
    notes = folder / "scene.json"
    if not notes.exists():
        return np.array(WANDERLAND_UP)
    return np.array(json.loads(notes.read_text())["up"])


def shares(measured: "Measured") -> dict[str, float]:
    return {
        "pairs": measured.pairs,
        "real_pairs": measured.real_pairs,
        "surface": measured.surface,
        "inside": sum(measured.inside),
        "nothing": sum(measured.nothing),
        "broken": float(np.mean(measured.broken)),
        "worst": max(measured.broken),
        "cameras": len(measured.broken),
    }


def tile(splats: "SplatTensors", camera: Camera) -> np.ndarray:
    shrink = 2 * TILE_PIXELS / max(camera.width, camera.height)
    small = camera.resized(round(camera.width * shrink), round(camera.height * shrink))
    colour = render(splats, small).colour.clamp(0, 1)
    return (colour * 255).round().byte().cpu().numpy()


def row(splats: "SplatTensors", caption: str, cameras: Sequence[Camera]) -> SheetRow:
    return SheetRow(caption, tuple(tile(splats, camera) for camera in cameras), None)


@app.function(image=image, volumes={"/scenes": scenes_volume, "/work": own_volume})
@paid
def compare(scene: str) -> Compared:
    torch.set_grad_enabled(False)
    folder = Path(SCENES[scene])
    splat, true_up = read_ply(folder / "splat.ply"), up_of(folder)
    real = list(pinhole_cameras(read_colmap(folder / "sparse" / "0")).values())
    frame = usual_frame(real)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    found = explore(splat, frame, None, None, torch.Generator().manual_seed(0))
    picked = choose(found, COUNT)
    seconds = time.monotonic() - started
    memory_gb = torch.cuda.max_memory_allocated() / 1e9
    generator = torch.Generator().manual_seed(1)
    pool = clean_looks(found, POOL, generator)
    distance = usual_distance(found.candidates, found.rays, found.up.direction)
    size = (frame.width, frame.height)
    sets = {
        OURS: list(picked.cameras),
        "random free places": random_free(found, COUNT, generator),
        "random after the render check": pool[:COUNT],
        "farthest view": farthest(pool, COUNT, distance),
        "COVER": least_covered(found.splats, pool, COUNT),
        "orbit": orbit(
            found.splats, found.rays.towards.new_tensor(true_up), COUNT, size
        ),
        "real cameras": thinned(real, COUNT),
    }
    judge = Judge(found, thinned(real, MOST_REAL))
    measured = {name: judge.measure(cameras) for name, cameras in sets.items()}
    broken = np.argsort(measured[OURS].broken)[::-1][:TILES]
    ours = [
        row(found.splats, "chosen first", picked.cameras[:TILES]),
        row(found.splats, "then", picked.cameras[TILES : 2 * TILES]),
        row(found.splats, "chosen last", picked.cameras[-TILES:]),
        row(found.splats, "most broken", [picked.cameras[n] for n in broken]),
    ]
    others = [
        row(found.splats, name, thinned(cameras, TILES))
        for name, cameras in sets.items()
        if name != OURS
    ]
    target = Path("/work/compare") / folder.name
    target.mkdir(parents=True, exist_ok=True)
    poses = {name: [camera.world_to_camera for camera in sets[name]] for name in sets}
    np.savez(target / "sets.npz", **{name: np.stack(poses[name]) for name in poses})
    own_volume.commit()
    real_up = -np.mean([camera.world_to_camera[1, :3] for camera in real], axis=0)
    numbers = [""] * TILES
    return Compared(
        scene,
        degrees_between(picked.up, true_up),
        picked.up_certainty,
        degrees_between(real_up, true_up),
        seconds,
        memory_gb,
        {name: shares(measured[name]) for name in sets},
        picked.warnings,
        {
            "ours": draw_sheet(f"Our picker: {scene}", numbers, ours),
            "others": draw_sheet(f"Other ways: {scene}", numbers, others),
        },
    )


def table(result: Compared) -> str:
    lines = [
        f"| {result.scene} | " + " | ".join(COLUMNS.values()) + " |",
        "|---|" + "---:|" * len(COLUMNS),
    ]
    for name, row in result.rows.items():
        cells = [
            f"{row[column]:.0f} of {row['cameras']}"
            if column in ("inside", "nothing")
            else f"{row[column]:.1%}"
            for column in COLUMNS
        ]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    chosen = sys.argv[1:] or list(SCENES)
    job = Job(
        name="prove-cameras",
        work="splat to dataset",
        note=f"compares ways to place {COUNT} cameras on {', '.join(chosen)}",
        gpu="T4",
        cores=2,
        memory_gib=12,
        expected_minutes=4,
        max_minutes=9,
    )
    for scene in chosen:
        [result] = run_job(job, compare, [(scene,)])
        FOLDER.mkdir(parents=True, exist_ok=True)
        for name, sheet in result.sheets.items():
            (FOLDER / f"{scene.replace(' ', '_')}_{name}.jpg").write_bytes(sheet)
        summary = {
            key: value for key, value in asdict(result).items() if key != "sheets"
        }
        print(json.dumps(summary))
        print(table(result))


if __name__ == "__main__":
    main()
