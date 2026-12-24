import json
import sys
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from math import ceil

import modal

from data.camera_errors import check_scene
from data.scene_files import SCENES, image, list_scenes, read_scene, scenes_volume
from shared.cameras import CameraFileError
from shared.modal_jobs import Job, paid, run_job
from shared.splats import SplatFileError

SCENES_PER_BATCH = 16
SECONDS_PER_SCENE = 4

app = modal.App(image=image)


def check_batch(source: str, names: list[str], again: bool) -> dict[str, dict]:
    def check_one(name: str) -> dict | None:
        folder = SCENES / source / name
        try:
            is_checked = bool(read_scene(folder).get("camera_check"))
            return check_scene(folder) if again or not is_checked else None
        except (CameraFileError, SplatFileError, OSError, ValueError) as error:
            return {"result": "failed", "reason": str(error)}

    with ThreadPoolExecutor(4) as pool:
        checks = zip(names, pool.map(check_one, names), strict=True)
    return {name: camera_check for name, camera_check in checks if camera_check}


@app.function(volumes={str(SCENES): scenes_volume.read_only()})
@paid
def check(source: str, names: list[str], again: bool) -> dict[str, dict]:
    return check_batch(source, names, again)


@app.function(volumes={str(SCENES): scenes_volume})
@paid
def check_and_write(source: str, names: list[str], again: bool) -> dict[str, dict]:
    checks = check_batch(source, names, again)
    # Someone else can have changed a scene file since this container started.
    scenes_volume.reload()
    for name, camera_check in checks.items():
        if camera_check["result"] == "failed":
            continue
        folder = SCENES / source / name
        scene = {**read_scene(folder), "camera_check": camera_check}
        unfinished = folder / "scene.json.new"
        unfinished.write_text(json.dumps(scene, indent=2, ensure_ascii=False) + "\n")
        unfinished.replace(folder / "scene.json")
    scenes_volume.commit()
    return checks


def print_check(name: str, camera_check: dict) -> None:
    print(f"\n{name}: {camera_check['result']} {camera_check.get('reason', '')}")
    if "errors" not in camera_check:
        return
    print(
        f"  {camera_check['pairs']} pairs, {camera_check['matches']} matches,"
        f" worst pair {camera_check['worst_pair_px']} px"
    )
    rows = {"cameras as they are": camera_check["errors"], **camera_check["wrong"]}
    for label, errors in rows.items():
        values = [
            f"{part} {'out of view' if value is None else value}"
            for part, value in errors.items()
        ]
        print(f"  {label:42}{', '.join(values)}")


def main() -> None:
    parser = ArgumentParser(description="Checks the scenes that have no check yet.")
    parser.add_argument("--source", required=True)
    parser.add_argument("--scenes", help="check these again, for example a,b")
    parser.add_argument(
        "--write", action="store_true", help="put the results into the scene files"
    )
    options = parser.parse_args()
    names = options.scenes.split(",") if options.scenes else list_scenes(options.source)
    if not names:
        sys.exit(f"{options.source} has no scenes on the volume")
    batches = [list(batch) for batch in batched(names, SCENES_PER_BATCH)]
    containers = min(4, len(batches))
    minutes = 0.5 + SECONDS_PER_SCENE * ceil(len(names) / containers) / 60
    job = Job(
        name="check-cameras",
        work="training scenes",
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
    results = Counter(camera_check["result"] for camera_check in checks.values())
    print(f"\n{len(checks)} of {len(names)} scenes checked: {dict(results)}")
    if results["failed"] or not checks:
        sys.exit(1)


if __name__ == "__main__":
    main()
