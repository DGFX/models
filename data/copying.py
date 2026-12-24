"""What the commands for the training scenes share, and the copy of a source."""

import json
import logging
import shutil
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import modal
from modal.exception import NotFoundError
from modal.types import FileEntryType
from modal.workspace import Workspace

from data.scene import (
    SceneFacts,
    SceneWriter,
    count_vertices,
    is_finished,
    read_scene,
    write_cameras,
    write_scene,
)
from shared.modal_jobs import Job, run_job

WORK = "training scenes"
SCENES = Path("/scenes")
logger = logging.getLogger(__name__)
volume = modal.Volume.from_name(
    "dgfx-models-training-scenes", create_if_missing=True, version=2
)
image = (
    modal.Image.debian_slim(python_version="3.13")
    .uv_sync(groups=["data"], extra_options="--no-dev")
    .add_local_python_source("data", "shared")
)


@dataclass(frozen=True)
class Machine:
    """What one container gets, and how many of them may run at the same time."""

    cores: float
    memory_gib: float
    max_containers: int


@dataclass(frozen=True)
class Expected:
    """What copying one scene takes in one container, as far as the source knows."""

    seconds: float
    bytes: float


@dataclass(frozen=True)
class CopiedScene:
    counts: Mapping[str, int]
    seconds: float


@dataclass(frozen=True)
class FailedScene:
    reason: str


def list_folders(path: str) -> list[str]:
    """Runs outside of Modal. Returns the scenes of a source, finished or not.

    For `/` it returns the sources.
    """
    try:
        entries = volume.listdir(path)
    except NotFoundError:
        sys.exit(f"{path} has no scenes on the volume")
    return sorted(
        Path(entry.path).name
        for entry in entries
        if entry.type == FileEntryType.DIRECTORY
    )


def change_scenes(changes: Mapping[str, Mapping[str, object]]) -> None:
    """Runs in the container. Changes these fields of `<source>/<scene>` and no other."""

    def change(name: str) -> None:
        write_scene(SCENES / name, {**read_scene(SCENES / name), **changes[name]})

    # Someone else can have changed a scene file since this container started.
    volume.reload()
    with ThreadPoolExecutor(32) as threads:
        list(threads.map(change, changes))
    volume.commit()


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


def write_scene_folder(
    source: str, scene: str, write_files: Callable[[str, SceneWriter], SceneFacts]
) -> CopiedScene:
    folder = SCENES / source / scene
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)

    started = time.monotonic()
    writer = SceneWriter(folder)
    facts = write_files(scene, writer)
    if writer.cameras:
        write_cameras(folder / "sparse/0", writer.cameras.values())
    counts = count_files(folder)
    if not counts["photos"] and not counts["splats"]:
        raise ValueError("no photos and no splat")
    # The scene file says that everything else is there, so that has to be safe first.
    volume.commit()
    names = {"source": source, "scene": scene}
    write_scene(folder, {**names, **asdict(facts), "counts": counts})
    volume.commit()
    seconds = time.monotonic() - started
    print(f"{source}/{scene}: {counts['photos']} photos in {seconds:.0f} s")
    return CopiedScene(counts, seconds)


def copy_scene(
    source: str, scene: str, write_files: Callable[[str, SceneWriter], SceneFacts]
) -> CopiedScene | FailedScene | None:
    """Runs in the container. Returns nothing when the scene is already there.

    An error becomes an answer, so that the other scenes and the totals survive it.
    """
    if is_finished(SCENES / source / scene):
        return None
    try:
        return write_scene_folder(source, scene, write_files)
    except Exception as error:
        logger.exception("%s/%s failed", source, scene)
        return FailedScene(f"{type(error).__name__}: {error}")


def plan_job(
    source: str, expected: Sequence[Expected], machine: Machine, note: str
) -> Job:
    seconds = sum(scene.seconds for scene in expected)
    longest = max(scene.seconds for scene in expected)
    # More containers than this would only wait for the longest scene.
    containers = min(machine.max_containers, max(1, int(seconds / longest)))
    minutes = seconds / containers / 60
    return Job(
        name=f"copy-{source}",
        work=WORK,
        note=note,
        expected_minutes=minutes,
        max_minutes=15 + 3 * minutes,
        cores=machine.cores,
        memory_gib=machine.memory_gib,
        containers=containers,
    )


def describe_total(counts: Sequence[Mapping[str, int]]) -> str:
    def total(name: str) -> int:
        return sum(scene[name] for scene in counts)

    return (
        f"{len(counts)} scenes: {total('photos')} photos, {total('splats')} splats, "
        f"{total('bytes') / 1e9:.2f} GB"
    )


def read_counts(source: str, scene: str) -> Mapping[str, int] | None:
    """Reads from the volume. Returns nothing when the scene is not finished."""
    try:
        content = b"".join(volume.read_file(f"{source}/{scene}/scene.json"))
    except FileNotFoundError:
        return None
    return json.loads(content)["counts"]


def describe_lost_containers(
    source: str, scenes: Sequence[str], errors: ExceptionGroup
) -> str:
    """`run_job` keeps no answers when a container dies, but the volume knows them."""
    with ThreadPoolExecutor(8) as threads:
        counts = list(threads.map(lambda scene: read_counts(source, scene), scenes))
    unfinished = [
        f"  {name}" for name, found in zip(scenes, counts, strict=True) if not found
    ]
    reasons = {f"  {type(error).__name__}: {error}" for error in errors.exceptions}
    return "\n".join(
        [
            f"on the volume: {describe_total([scene for scene in counts if scene])}",
            f"failed: {len(unfinished)} scenes",
            *unfinished,
            "because of",
            *reasons,
        ]
    )


def forecast[Scene](
    wanted: Mapping[Scene, Expected],
    copied: Mapping[Scene, CopiedScene],
    machine: Machine,
    hourly_usd: float,
) -> str:
    """Corrects what the source expects by what the copied scenes really took."""
    time_factor = size_factor = 1.0
    if copied:
        seconds = sum(scene.seconds for scene in copied.values())
        size = sum(scene.counts["bytes"] for scene in copied.values())
        time_factor = seconds / sum(wanted[scene].seconds for scene in copied)
        size_factor = size / sum(wanted[scene].bytes for scene in copied)
    gb = sum(scene.bytes for scene in wanted.values()) * size_factor / 1e9
    seconds = sum(scene.seconds for scene in wanted.values()) * time_factor
    longest = max(scene.seconds for scene in wanted.values()) * time_factor
    minutes = max(seconds / machine.max_containers, longest) / 60
    return (
        f"forecast for all {len(wanted)} wanted scenes, "
        f"{'measured on the copied ones' if copied else 'as the source expects'}: "
        f"{gb:.1f} GB, {minutes:.1f} minutes, {seconds / 3600 * hourly_usd:.2f} USD, "
        "without starting and stopping the containers"
    )


def copy_scenes[Scene](
    source: str,
    copy: modal.Function,
    wanted: Mapping[Scene, Expected],
    machine: Machine,
    first: int | None,
) -> None:
    """Runs on the machine that starts the copy.

    The forecast before the run is what the source expects for the scenes that are
    asked for. The one after it covers all wanted scenes and uses what was measured.
    """
    scenes = list(wanted)[:first]
    job = plan_job(
        source,
        [wanted[scene] for scene in scenes],
        machine,
        note=f"copy {len(scenes)} of the {len(wanted)} wanted scenes",
    )
    try:
        answers = run_job(job, copy, [(scene,) for scene in scenes])
    except ExceptionGroup as errors:
        names = [str(scene) for scene in scenes]
        sys.exit(describe_lost_containers(source, names, errors))
    by_scene = dict(zip(scenes, answers, strict=True))
    copied = {
        scene: answer
        for scene, answer in by_scene.items()
        if isinstance(answer, CopiedScene)
    }
    failed = [
        f"  {scene}: {answer.reason}"
        for scene, answer in by_scene.items()
        if isinstance(answer, FailedScene)
    ]
    print(f"copied {describe_total([scene.counts for scene in copied.values()])}")
    print(f"already there: {len(scenes) - len(copied) - len(failed)} scenes")

    hourly_usd = float(job.hourly_usd(Workspace.from_context().billing.rates()))
    print(forecast(wanted, copied, machine, hourly_usd))
    if failed:
        sys.exit("\n".join([f"failed: {len(failed)} scenes", *failed]))
