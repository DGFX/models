import json
import sys
from concurrent.futures import ThreadPoolExecutor

import modal

from data.camera_errors import check_scene
from data.scene_files import SCENES, get_scenes, image, read_scene, scenes_volume

app = modal.App("dgfx-models-check-cameras", image=image)


@app.function(
    timeout=120,
    max_containers=1,
    scaledown_window=2,
    volumes={str(SCENES): scenes_volume.read_only()},
)
def list_unchecked(source: str) -> list[str]:
    def is_unchecked(name: str) -> bool:
        folder = SCENES / source / name
        is_checked = bool(read_scene(folder).get("camera_check"))
        return (folder / "sparse").exists() and not is_checked

    names = get_scenes(source)
    with ThreadPoolExecutor(16) as pool:
        unchecked = pool.map(is_unchecked, names)
    return [name for name, wanted in zip(names, unchecked, strict=True) if wanted]


@app.function(
    cpu=(1.0, 1.0),
    memory=(1024, 4096),
    timeout=180,
    max_containers=4,
    scaledown_window=2,
    volumes={str(SCENES): scenes_volume.read_only()},
)
@modal.concurrent(max_inputs=4)
def check(source: str, name: str) -> dict:
    return check_scene(SCENES / source / name)


@app.function(
    timeout=600,
    max_containers=1,
    scaledown_window=2,
    volumes={str(SCENES): scenes_volume},
)
def write_checks(source: str, checks: dict[str, dict]) -> None:
    for name, camera_check in checks.items():
        folder = SCENES / source / name
        scene = {**read_scene(folder), "camera_check": camera_check}
        unfinished = folder / "scene.json.new"
        unfinished.write_text(json.dumps(scene, indent=2, ensure_ascii=False) + "\n")
        unfinished.replace(folder / "scene.json")
    scenes_volume.commit()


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


@app.local_entrypoint()
def main(source: str, scenes: str = "", write: bool = False) -> None:
    """Checks the scenes that have no check yet, or the ones named in --scenes a,b.
    Only --write puts the results into the scene files."""
    names = scenes.split(",") if scenes else list_unchecked.remote(source)
    if not names:
        sys.exit(f"{source} has no finished scene without a check")
    checks = {}
    failed = []
    try:
        found = check.starmap(
            ((source, name) for name in names), return_exceptions=True
        )
        for name, camera_check in zip(names, found, strict=True):
            if isinstance(camera_check, Exception):
                failed.append(f"{name}: {camera_check}")
                continue
            checks[name] = camera_check
            print_check(name, camera_check)
    finally:
        if write and checks:
            write_checks.remote(source, checks)
    print(f"\n{len(checks)} of {len(names)} scenes checked")
    if failed:
        sys.exit("\n".join(failed))
