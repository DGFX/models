"""Copies scenes side by side on Modal. Every source uses this in its own file."""

import json
import resource
import shutil
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import modal

from data.scene import SceneFacts, SceneWriter, count_vertices, write_cameras

USD_PER_CPU_SECOND = 0.0000131
USD_PER_GIB_SECOND = 0.00000222

SCENES = Path("/scenes")
volume = modal.Volume.from_name(
    "dgfx-models-training-scenes", create_if_missing=True, version=2
)
image = (
    modal.Image.debian_slim(python_version="3.13")
    .uv_sync(groups=["data"], extra_options="--no-dev")
    .add_local_python_source("data")
)


@dataclass(frozen=True)
class Machine:
    """What one container asks for, and how many of them may run at the same time."""

    cpu: float
    memory_gib: float
    max_containers: int


@dataclass(frozen=True)
class CopiedScene:
    counts: Mapping[str, int]
    seconds: float
    usd: float


def count_files(folder: Path) -> dict[str, int]:
    def files(name: str) -> int:
        return sum(path.is_file() for path in (folder / name).rglob("*"))

    return {
        "photos": files("images"),
        "masks": files("masks"),
        "depth_maps": files("depth"),
        "splats": count_vertices(folder / "splat.ply"),
        "points": count_vertices(folder / "points.ply"),
        "bytes": sum(
            path.stat().st_size for path in folder.rglob("*") if path.is_file()
        ),
    }


def copy_scene(
    source: str,
    scene: str,
    write_scene: Callable[[str, SceneWriter], SceneFacts],
    machine: Machine,
) -> CopiedScene | None:
    """Runs in the container. Returns nothing when the scene is already there."""
    folder = SCENES / source / scene
    if (folder / "scene.json").exists():
        return None
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)

    started = time.monotonic()
    cpu_started = time.process_time()
    writer = SceneWriter(folder)
    facts = write_scene(scene, writer)
    if writer.cameras:
        write_cameras(folder / "sparse/0", writer.cameras)
    counts = count_files(folder)
    if not counts["photos"] and not counts["splats"]:
        raise ValueError(f"{source}/{scene} has no photos and no splat")
    # The scene file says that everything else is there, so that has to be safe first.
    volume.commit()
    description = {
        "source": source,
        "scene": scene,
        **asdict(facts),
        "counts": counts,
    }
    (folder / "scene.json").write_text(json.dumps(description, indent=2) + "\n")
    volume.commit()

    # Modal bills what the container asked for, or what it used when that is more.
    seconds = time.monotonic() - started
    cpu_seconds = max(machine.cpu * seconds, time.process_time() - cpu_started)
    peak_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20)
    gib_seconds = max(machine.memory_gib, peak_gib) * seconds
    print(f"{source}/{scene}: {counts['photos']} photos in {seconds:.0f} s")
    return CopiedScene(
        counts=counts,
        seconds=seconds,
        usd=cpu_seconds * USD_PER_CPU_SECOND + gib_seconds * USD_PER_GIB_SECOND,
    )


def copy_scenes[Scene](
    copy: modal.Function,
    wanted: Mapping[Scene, float],
    machine: Machine,
    first: int | None,
) -> None:
    """Runs on the machine that starts the copy.

    `wanted` holds every wanted scene with its share of the work, for example the
    bytes to download. The forecast for all scenes is made with these shares.
    """
    scenes = list(wanted)[:first]
    copied: dict[Scene, CopiedScene] = {}
    failed: dict[Scene, BaseException] = {}
    results = copy.map(scenes, return_exceptions=True)
    for scene, result in zip(scenes, results, strict=True):
        if isinstance(result, BaseException):
            failed[scene] = result
        elif result:
            copied[scene] = result

    def total(name: str) -> int:
        return sum(scene.counts[name] for scene in copied.values())

    seconds = sum(scene.seconds for scene in copied.values())
    usd = sum(scene.usd for scene in copied.values())
    already_there = len(scenes) - len(copied) - len(failed)
    print(
        f"copied {len(copied)} scenes: {total('photos')} photos, "
        f"{total('splats')} splats, {total('bytes') / 1e9:.2f} GB, "
        f"{seconds:.0f} container seconds, {usd:.4f} USD"
    )
    print(f"already there: {already_there} scenes")
    if copied:
        copied_share = sum(wanted[scene] for scene in copied)
        scale = sum(wanted.values()) / copied_share
        longest = seconds * max(wanted.values()) / copied_share
        minutes = max(seconds * scale / machine.max_containers, longest) / 60
        print(
            f"forecast for all {len(wanted)} wanted scenes: "
            f"{total('bytes') * scale / 1e9:.1f} GB, {minutes:.1f} minutes, "
            f"{usd * scale:.2f} USD, without starting and stopping the containers"
        )
    if failed:
        errors = [
            f"  {scene}: {type(error).__name__}: {error}"
            for scene, error in failed.items()
        ]
        sys.exit("\n".join([f"failed: {len(failed)} scenes", *errors]))
