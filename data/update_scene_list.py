"""Brings data/scenes.csv up to date with the scene files on the volume."""

import csv
import json
import re
import sys
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor

import modal

from data.copying import SCENES, image, volume
from data.scene_list import (
    ALLOWED,
    COLUMNS,
    COUNTS,
    SCENE_LIST,
    check_each_scene_once,
    name_of,
    read_scene_list,
)

app = modal.App("dgfx-models-scene-list", image=image, volumes={str(SCENES): volume})


def read_scene(name: str) -> dict[str, str]:
    """Returns the row of a scene without its place and its split."""
    scene = json.loads((SCENES / name / "scene.json").read_text())
    tier = re.search(r"/\d+_(showcase|evaluation_ready|training_ready)/", scene["url"])
    roles = set(scene["roles"].values())
    return {
        "source": scene["source"],
        "scene": scene["scene"],
        "licence": scene["licence"],
        "kind": scene["kind"] or "",
        "place": "",
        "split": "",
        **{count: str(scene["counts"][count]) for count in COUNTS},
        "caption": "yes" if scene["captions"] else "no",
        "defects": "; ".join(scene["defects"]),
        "tier": tier[1] if tier else "",
        "photo_roles": ("unknown" if "unknown" in roles else "known") if roles else "",
    }


@app.function(cpu=1, memory=1024, max_containers=1, timeout=600, scaledown_window=2)
def read_scenes() -> tuple[dict[str, dict[str, str]], list[str]]:
    """Returns the finished scenes and the names of the folders without scene file."""
    names = [
        f"{folder.parent.name}/{folder.name}"
        for folder in sorted(SCENES.glob("*/*"))
        if folder.is_dir()
    ]
    with ThreadPoolExecutor(32) as threads:
        has_file = threads.map(
            lambda name: (SCENES / name / "scene.json").exists(), names
        )
        is_finished = dict(zip(names, has_file, strict=True))
        finished = [name for name in names if is_finished[name]]
        scenes = dict(zip(finished, threads.map(read_scene, finished), strict=True))
    return scenes, [name for name in names if not is_finished[name]]


@app.function(cpu=1, memory=1024, max_containers=1, timeout=600, scaledown_window=2)
def write_kinds(kinds: Mapping[str, str]) -> None:
    """Writes the kinds from the list into the scene files."""

    def write_kind(name: str) -> None:
        path = SCENES / name / "scene.json"
        scene = json.loads(path.read_text()) | {"kind": kinds[name]}
        path.write_text(json.dumps(scene, indent=2) + "\n")

    with ThreadPoolExecutor(32) as threads:
        list(threads.map(write_kind, kinds))
    volume.commit()


@app.local_entrypoint()
def main() -> None:
    rows = read_scene_list() if SCENE_LIST.exists() else {}
    problems = list(check_each_scene_once(rows))
    problems += [
        f"line {line}, {name_of(row)}: the kind {row['kind']!r} is not allowed"
        for line, row in rows.items()
        if row["kind"] not in ("", *ALLOWED["kind"])
    ]
    if problems:
        sys.exit("\n".join(f"{SCENE_LIST}: {problem}" for problem in problems))

    listed = {name_of(row): row for row in rows.values()}
    scenes, unfinished = read_scenes.remote()
    missing = [name for name in listed if name not in scenes]
    if missing:
        sys.exit(
            "\n".join(
                f"{SCENE_LIST}: {name} is not finished on the volume"
                for name in missing
            )
        )

    kinds = {
        name: row["kind"]
        for name, row in listed.items()
        if row["kind"] and row["kind"] != scenes[name]["kind"]
    }
    if kinds:
        write_kinds.remote(kinds)
    for name, row in listed.items():
        scenes[name] |= {column: row[column] for column in ("kind", "place", "split")}

    with SCENE_LIST.open("w", newline="") as table:
        writer = csv.DictWriter(table, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(scenes[name] for name in sorted(scenes))
    print(
        f"{SCENE_LIST}: {len(scenes)} scenes, {len(scenes) - len(listed)} of them new. "
        f"Changed the kind in {len(kinds)} scene files"
    )
    if unfinished:
        print(f"left out, because they are not finished: {', '.join(unfinished)}")
