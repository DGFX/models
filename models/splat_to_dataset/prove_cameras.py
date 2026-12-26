"""Compares the camera picker with other ways to place the same number of cameras."""

import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import modal
import numpy as np

from models.splat_to_dataset.on_modal import (
    COMPARED,
    COUNT,
    SCENES,
    image,
    own_volume,
    volumes,
)
from shared.cameras import Camera
from shared.modal_jobs import Job, paid, run_job
from shared.splats import read_ply

POOL = 300
MOST_REAL = 100
TILES = 8
TILE_PIXELS = 256
MOSTLY_UNKNOWN = 0.2
OURS = "ours"
SET_NAMES = {
    OURS: "Our picker",
    "random": "Random free places",
    "random_checked": "Random, after the render check",
    "farthest": "Farthest view",
    "cover": "COVER, from an empty grid",
    "orbit": "Orbit",
    "real": "The real cameras",
}
COLUMNS = {
    "pairs": "Covered pairs",
    "real_pairs": "Covered pairs of the real cameras",
    "surface": "Covered surface",
    "inside": "Inside something",
    "nothing": "Looking at nothing",
    "broken": "Broken part of a picture, mean",
    "worst": "Worst picture",
    "known": "Known from real photos, mean",
    "unknown": "Pictures of what no photo shows",
}
COUNTED = ("inside", "nothing", "unknown")
SHEETS = Path("research/splat_to_dataset")

app = modal.App()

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
    from models.splat_to_dataset.scenes import (
        credit_of,
        real_cameras,
        true_up,
        usual_frame,
        write_sets,
    )
    from models.splat_to_dataset.timed import timed
    from shared.camera_picker.choose import exchange, greedy
    from shared.camera_picker.explore import Explored, explore, usual_distance
    from shared.camera_picker.panorama import look_around
    from shared.camera_picker.picker import Picked, choose, coverage_of
    from shared.camera_picker.places import rings
    from shared.camera_picker.sight import picture_faults
    from shared.camera_picker.up import find_up
    from shared.pictures import SheetRow, draw_sheet
    from shared.renderer import SplatTensors, render_colour


@dataclass(frozen=True)
class Compared:
    scene: str
    splats: int
    up_off: float
    up_certainty: float
    real_up_off: float
    seconds: dict[str, float]
    memory_gb: float
    places: int
    rows: dict[str, dict[str, float]]
    warnings: tuple[str, ...]


def degrees_between(one: np.ndarray, other: np.ndarray) -> float:
    cosine = one @ other / np.linalg.norm(one) / np.linalg.norm(other)
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def summed_up(measured: "Measured") -> dict[str, float]:
    known = np.array(measured.known)
    return {
        "cameras": len(known),
        "pairs": measured.pairs,
        "real_pairs": measured.real_pairs,
        "surface": measured.surface,
        "inside": sum(measured.inside),
        "nothing": sum(measured.nothing),
        "broken": float(np.mean(measured.broken)),
        "worst": max(measured.broken),
        "known": float(known.mean()),
        "unknown": int((known < MOSTLY_UNKNOWN).sum()),
    }


def tile(splats: "SplatTensors", camera: Camera) -> np.ndarray:
    shrink = 2 * TILE_PIXELS / max(camera.width, camera.height)
    small = camera.resized(round(camera.width * shrink), round(camera.height * shrink))
    colour = render_colour(splats, small).clamp(0, 1)
    return (colour * 255).round().byte().cpu().numpy()


def row(splats: "SplatTensors", caption: str, cameras: Sequence[Camera]) -> "SheetRow":
    return SheetRow(caption, tuple(tile(splats, camera) for camera in cameras), None)


def sheets(
    scene: str,
    splats: "SplatTensors",
    sets: dict[str, list[Camera]],
    broken: Sequence[float],
) -> dict[str, bytes]:
    ours, worst = sets[OURS], np.argsort(broken)[::-1][:TILES]
    parts = {
        "The first ones": ours[:TILES],
        "The next ones": ours[TILES : 2 * TILES],
        "The last ones": ours[-TILES:],
        "The most broken ones": [ours[number] for number in worst],
    }
    others = {
        SET_NAMES[name]: thinned(cameras, TILES)
        for name, cameras in sets.items()
        if name != OURS
    }
    return {
        name: draw_sheet(
            f"{title}. The {scene}: {credit_of(SCENES[scene])}",
            [""] * TILES,
            [row(splats, caption, cameras) for caption, cameras in rows.items()],
        )
        for name, title, rows in (
            ("ours", f"The camera picker, {COUNT} cameras", parts),
            ("others", f"Other ways, {TILES} of {COUNT} cameras each", others),
        )
    }


@app.function(image=image, volumes=volumes)
@paid
def compare(scene: str) -> tuple[Compared, dict[str, bytes]]:
    torch.set_grad_enabled(False)
    folder = SCENES[scene]
    splat, up, real = (
        read_ply(folder / "splat.ply"),
        true_up(folder),
        real_cameras(folder),
    )
    frame = usual_frame(real)
    torch.cuda.reset_peak_memory_stats()

    def pick() -> tuple["Explored", Picked]:
        found = explore(splat, frame, None, None, torch.Generator().manual_seed(0))
        return found, choose(found, COUNT)

    (found, picked), seconds = timed(
        {
            "looking around": look_around,
            "up": find_up,
            "judging pictures": picture_faults,
            "rings": rings,
            "counting what is seen": coverage_of,
            "greedy": greedy,
            "exchange": exchange,
        },
        pick,
    )
    memory_gb = torch.cuda.max_memory_allocated() / 1e9
    generator = torch.Generator().manual_seed(1)
    pool = clean_looks(found, POOL, generator)
    distance = usual_distance(found.candidates, found.rays, found.up.direction)
    size = (frame.width, frame.height)
    sets = {
        OURS: list(picked.cameras),
        "random": random_free(found, COUNT, generator),
        "random_checked": pool[:COUNT],
        "farthest": farthest(pool, COUNT, distance),
        "cover": least_covered(found.splats, pool, COUNT),
        "orbit": orbit(found.splats, found.rays.towards.new_tensor(up), COUNT, size),
        "real": thinned(real, COUNT),
    }
    target = COMPARED / folder.name
    target.mkdir(parents=True, exist_ok=True)
    write_sets(target / "sets.json", frame, sets)
    judge = Judge(found, thinned(real, MOST_REAL))
    measured = {name: judge.measure(cameras) for name, cameras in sets.items()}
    result = Compared(
        scene=scene,
        splats=len(splat),
        up_off=degrees_between(picked.up, up),
        up_certainty=picked.up_certainty,
        real_up_off=degrees_between(
            -np.mean([camera.world_to_camera[1, :3] for camera in real], axis=0), up
        ),
        seconds=seconds,
        memory_gb=memory_gb,
        places=len(found.candidates),
        rows={name: summed_up(measured[name]) for name in sets},
        warnings=picked.warnings,
    )
    (target / "result.json").write_text(json.dumps(asdict(result)))
    drawn = sheets(scene, found.splats, sets, measured[OURS].broken)
    for name, sheet in drawn.items():
        (target / f"{name}.jpg").write_bytes(sheet)
    own_volume.commit()
    print(json.dumps(asdict(result)))
    return result, drawn


def table(result: Compared) -> str:
    lines = [
        f"| {result.scene} | " + " | ".join(COLUMNS.values()) + " |",
        "|---|" + "---:|" * len(COLUMNS),
    ]
    for name, numbers in result.rows.items():
        cells = [
            f"{numbers[column]:.0f} of {numbers['cameras']}"
            if column in COUNTED
            else f"{numbers[column]:.1%}"
            for column in COLUMNS
        ]
        lines.append(f"| {SET_NAMES[name]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    chosen = sys.argv[1:] or list(SCENES)
    job = Job(
        name="prove-cameras",
        work="splat to dataset",
        note=f"compares ways to place {COUNT} cameras: {', '.join(chosen)}",
        gpu="T4",
        cores=2,
        memory_gib=12,
        expected_minutes=3.5 * len(chosen),
        max_minutes=6 * len(chosen),
    )
    SHEETS.mkdir(parents=True, exist_ok=True)
    for result, drawn in run_job(job, compare, [(scene,) for scene in chosen]):
        for name, sheet in drawn.items():
            path = SHEETS / f"{result.scene.replace(' ', '_')}_{name}.jpg"
            path.write_bytes(sheet)
        print(f"{result.scene}: up {result.up_off:.1f} degrees off")
        print(table(result))


if __name__ == "__main__":
    main()
