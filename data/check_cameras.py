import sys
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from math import ceil

import cv2
import modal

from data.camera_errors import check_scene
from data.copying import SCENES, WORK, change_scenes, image, list_folders, volume
from data.scene import read_scene
from data.scene_list import PARTS
from shared.cameras import CameraFileError
from shared.modal_jobs import Job, paid, run_job
from shared.splats import SplatFileError

SCENES_PER_BATCH = 8
SECONDS_PER_SCENE = 10

app = modal.App(image=image)


def check_batch(source: str, names: list[str], again: bool) -> dict[str, dict]:
    def check_one(name: str) -> dict | None:
        folder = SCENES / source / name
        try:
            is_checked = bool(read_scene(folder).get("camera_check"))
            return check_scene(folder) if again or not is_checked else None
        except (
            CameraFileError,
            SplatFileError,
            OSError,
            ValueError,
            cv2.error,
        ) as error:
            return {"failed": str(error)}

    with ThreadPoolExecutor(4) as pool:
        checks = zip(names, pool.map(check_one, names), strict=True)
    return {name: camera_check for name, camera_check in checks if camera_check}


@app.function(volumes={str(SCENES): volume.read_only()})
@paid
def check(source: str, names: list[str], again: bool) -> dict[str, dict]:
    return check_batch(source, names, again)


@app.function(volumes={str(SCENES): volume})
@paid
def check_and_write(source: str, names: list[str], again: bool) -> dict[str, dict]:
    checks = check_batch(source, names, again)
    change_scenes(
        {
            f"{source}/{name}": {"camera_check": camera_check}
            for name, camera_check in checks.items()
            if "failed" not in camera_check
        }
    )
    return checks


def print_check(name: str, camera_check: dict) -> None:
    print(f"\n{name}")
    if "failed" in camera_check:
        print(f"  failed: {camera_check['failed']}")
        return
    for part, found in camera_check["parts"].items():
        fits, reason, with_mistakes_px, measured = (
            found["fits"],
            found.get("reason", ""),
            found.get("with_mistakes_px", {}),
            [
                f"{label} {value}"
                for label, value in found.items()
                if label not in ("fits", "reason", "with_mistakes_px")
            ],
        )
        print(f"  {part:8}{fits:8}{', '.join(measured)} {reason}".rstrip())
        if with_mistakes_px:
            print(f"{'':10}with mistakes: {list(with_mistakes_px.values())}")
    print(
        "  "
        + ", ".join(
            f"{label} {value}"
            for label, value in camera_check.items()
            if label != "parts" and value != []
        )
    )


def main() -> None:
    parser = ArgumentParser(description="Checks the scenes that have no check yet.")
    parser.add_argument("source")
    parser.add_argument("--scenes", help="check these again, for example a,b")
    parser.add_argument(
        "--write", action="store_true", help="put the results into the scene files"
    )
    options = parser.parse_args()
    names = (
        options.scenes.split(",") if options.scenes else list_folders(options.source)
    )
    batches = [list(batch) for batch in batched(names, SCENES_PER_BATCH)]
    containers = min(12, len(batches))
    minutes = 0.5 + SECONDS_PER_SCENE * ceil(len(names) / containers) / 60
    job = Job(
        name="check-cameras",
        work=WORK,
        note=f"checks the cameras of {len(names)} scenes of {options.source}",
        expected_minutes=minutes,
        max_minutes=3 * minutes + 2,
        cores=1,
        memory_gib=2,
        containers=containers,
    )
    checks = {}
    inputs = [(options.source, batch, bool(options.scenes)) for batch in batches]
    for found in run_job(job, check_and_write if options.write else check, inputs):
        checks |= found
    for name, camera_check in checks.items():
        print_check(name, camera_check)
    failed = [name for name, check in checks.items() if "failed" in check]
    print(f"\n{len(checks)} of {len(names)} scenes checked, {len(failed)} failed")
    for part in PARTS:
        verdicts = Counter(
            check["parts"][part]["fits"]
            for check in checks.values()
            if part in check.get("parts", {})
        )
        if verdicts:
            print(f"  {part:8}{dict(verdicts)}")
    if failed or not checks:
        sys.exit(1)
