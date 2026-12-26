import argparse
import hashlib
import json
import shutil
import tempfile
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import modal

from shared.checks import Checks
from shared.copy_test_scenes import (
    VOLUME_FOLDER,
    camera_and_shot,
    fetch,
    image,
    open_source,
    photos_of,
    volume,
)
from shared.locked_scenes import (
    LockedSceneError,
    open_test_scene,
    read_scene_list,
    refuse_test_scenes,
    write_scene_list,
)
from shared.modal_jobs import Job, paid, run_job
from shared.splats import read_ply_header

SPLATS = ("splat.ply", "reference.ply")

app = modal.App()
with image.imports():
    from PIL import Image


def digests_in(folder: Path) -> dict[str, str]:
    def digest(path: Path) -> str:
        with path.open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()

    files = sorted(path for path in folder.rglob("*") if path.is_file())
    with ThreadPoolExecutor(8) as pool:
        digests = list(pool.map(digest, files))
    names = [str(path.relative_to(folder)) for path in files]
    return dict(zip(names, digests, strict=True))


def differences(found: dict[str, str], entry: dict[str, Any]) -> list[str]:
    photos = entry["fit_photos"] | entry["held_out_photos"]
    listed = {f"images/{photo}": digest for photo, digest in photos.items()}
    listed |= {f"sparse/0/{file}": digest for file, digest in entry["cameras"].items()}
    return [
        *(f"{file} is missing" for file in sorted(listed.keys() - found.keys())),
        *(
            f"{file} is not in the list"
            for file in sorted(found.keys() - listed.keys() - set(SPLATS))
        ),
        *(
            f"{file} has another checksum"
            for file in sorted(listed.keys() & found.keys())
            if listed[file] != found[file]
        ),
    ]


def held_out_by_source(name: str, entry: dict[str, Any]) -> set[str]:
    photos = photos_of(open_source(name, entry), entry["photo_folder"])
    if "held_out_camera" not in entry:
        return {photo for index, photo in enumerate(photos) if index % 8 == 0}
    held_out = json.loads(fetch(f"{entry['source']}splits.json"))["test"]
    shots = {camera_and_shot(path.split("/")[1]) for path in held_out}
    return {photo for photo in photos if camera_and_shot(photo) in shots}


def check_photo_sizes(checks: Checks, name: str, entry: dict[str, Any]) -> None:
    fit = open_test_scene(name, "fit")
    held_out = open_test_scene(name, "evaluate")
    cameras = fit.cameras | held_out.cameras

    def decoded_size(photo: str) -> tuple[int, int]:
        with Image.open(fit.photos / photo) as picture:
            picture.load()
            return picture.size

    with ThreadPoolExecutor(4) as pool:
        sizes = dict(zip(cameras, pool.map(decoded_size, cameras), strict=True))
    counts = dict(Counter(f"{width} x {height}" for width, height in sizes.values()))
    checks.expect(
        counts == entry["photo_sizes"]
        and all(
            sizes[photo] == (camera.width, camera.height)
            for photo, camera in cameras.items()
        ),
        f"{name}: every photo opens and is as large as its camera and the list say, "
        + ", ".join(f"{count} of {size}" for size, count in counts.items()),
    )
    checks.expect(
        len(fit.points) == entry["points"]
        and not fit.cameras.keys() & held_out.cameras.keys(),
        f"{name}: {len(fit.cameras)} photos to fit, {len(held_out.cameras)} other "
        f"photos to evaluate, {len(fit.points):,} points",
    )


def check_damaged_copy(checks: Checks, name: str, entry: dict[str, Any]) -> None:
    changed, removed, *_ = entry["fit_photos"]
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary) / "scene"
        shutil.copytree(VOLUME_FOLDER / name, folder)
        content = bytearray((folder / "images" / changed).read_bytes())
        content[len(content) // 2] ^= 1
        (folder / "images" / changed).write_bytes(content)
        (folder / "images" / removed).unlink()
        (folder / "images" / "new.jpg").touch()
        wrong = differences(digests_in(folder), entry)
    checks.expect(
        wrong
        == [
            f"images/{removed} is missing",
            "images/new.jpg is not in the list",
            f"images/{changed} has another checksum",
        ],
        f"a copy of {name} that we damaged on purpose is refused: {'; '.join(wrong)}",
    )


@app.function(
    image=image,
    volumes={str(VOLUME_FOLDER): volume.with_mount_options(read_only=True)},
)
@paid
def check_scene(name: str, with_damage: bool) -> tuple[int, dict[str, str]]:
    checks = Checks()
    entry = read_scene_list()["scenes"][name]
    found = digests_in(VOLUME_FOLDER / name)
    megabytes = (
        sum((VOLUME_FOLDER / name / file).stat().st_size for file in found) / 1e6
    )
    wrong = differences(found, entry)
    checks.expect(
        not wrong,
        f"{name}: {'; '.join(wrong[:5])}"
        if wrong
        else f"{name}: {len(found)} files, {megabytes:.1f} MB, all as listed",
    )
    checks.expect(
        held_out_by_source(name, entry) == entry["held_out_photos"].keys(),
        f"{name}: the {len(entry['held_out_photos'])} held-out photos are those that "
        "the source holds out",
    )
    if "reference.ply" in found:
        [table, *_] = read_ply_header(VOLUME_FOLDER / name / "reference.ply").elements
        checks.expect(
            table.count <= 1_000_000,
            f"{name}: reference.ply has {table.count:,} splats, at most 1,000,000",
        )
    if not wrong:
        check_photo_sizes(checks, name, entry)
        if with_damage:
            check_damaged_copy(checks, name, entry)
    return checks.failed, {file: found[file] for file in SPLATS if file in found}


def check_lock(checks: Checks, scenes: dict[str, Any]) -> None:
    def sentence_of(ask: Callable[[], object]) -> str:
        try:
            ask()
        except LockedSceneError as error:
            return str(error)
        return "NOT REFUSED"

    spellings = [
        *scenes,
        *(name.split("/")[1] for name in scenes),
        "Mip-NeRF 360/garden",
        "/data/360_v2/bicycle/images_4",
        "EyefulTower/office1a",
        Path("/test-scenes/mipnerf360/room"),
    ]
    missed = [
        str(scene)
        for scene in spellings
        if sentence_of(lambda scene=scene: refuse_test_scenes("wanderland/a", scene))
        == "NOT REFUSED"
    ]
    checks.expect(
        not missed,
        f"{len(spellings)} ways to name a test scene for training are refused"
        + "".join(f", but not {scene}" for scene in missed),
    )
    for ask in (
        lambda: refuse_test_scenes("mipnerf360/garden"),
        lambda: open_test_scene("mipnerf360/garden", "train"),
    ):
        sentence = sentence_of(ask)
        checks.expect(sentence != "NOT REFUSED", f"asked for training: {sentence}")
    others = ["blendedmvs/room", "wanderland/garden_1", "uco3d/umbrella/7", "treehouse"]
    checks.expect(
        all(
            sentence_of(lambda scene=scene: refuse_test_scenes(scene)) == "NOT REFUSED"
            for scene in others
        ),
        f"training scenes are let through: {', '.join(others)}",
    )


def check_splats(
    checks: Checks, name: str, listed: dict[str, str | None], found: dict[str, str]
) -> None:
    for file in SPLATS:
        if listed[file] is None and file not in found:
            print(f"open   {name}: {file} is not made yet")
        else:
            checks.expect(
                listed[file] == found.get(file),
                f"{name}: the checksum of {file} is the one in the list",
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scenes", nargs="*", help="all scenes when none is named")
    parser.add_argument(
        "--record-splats",
        action="store_true",
        help="write the checksums of the splats on the volume into the list",
    )
    arguments = parser.parse_args()
    scene_list = read_scene_list()
    scenes = scene_list["scenes"]
    names = arguments.scenes or list(scenes)

    checks = Checks()
    check_lock(checks, scenes)
    job = Job(
        name="check-test-scenes",
        work="shared base",
        note=f"compares {len(names)} test scenes with the list",
        expected_minutes=2,
        max_minutes=10,
        memory_gib=4,
        containers=min(5, len(names)),
    )
    answers = run_job(job, check_scene, [(name, name == names[0]) for name in names])
    for name, (failed, found) in zip(names, answers, strict=True):
        checks.expect(not failed, f"{name}: the checks on Modal hold")
        if arguments.record_splats:
            scenes[name]["splats"] = {file: found.get(file) for file in SPLATS}
        check_splats(checks, name, scenes[name]["splats"], found)
    if arguments.record_splats:
        write_scene_list(scene_list)
    checks.finish()
