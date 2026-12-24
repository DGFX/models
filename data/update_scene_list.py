"""Brings data/scenes.csv up to date with the scene files on the volume."""

import csv
import json
import re
import sys
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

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
from shared.modal_jobs import Job, paid, run_job

app = modal.App(image=image.add_local_python_source("shared"))


@dataclass(frozen=True)
class ScenesOnVolume:
    """`rows` holds the finished scenes, `unfinished` the folders without scene file."""

    rows: dict[str, dict[str, str]]
    unfinished: list[str]
    changed_kinds: int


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


def write_kind(name: str, kind: str) -> None:
    path = SCENES / name / "scene.json"
    scene = json.loads(path.read_text()) | {"kind": kind}
    path.write_text(json.dumps(scene, indent=2) + "\n")


@app.function(volumes={str(SCENES): volume})
@paid
def read_scenes(kinds: Mapping[str, str]) -> ScenesOnVolume:
    """Writes the kinds of the listed scenes into the scene files as well.

    It writes nothing when one of the listed scenes is not finished.
    """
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
        rows = dict(zip(finished, threads.map(read_scene, finished), strict=True))
        changed = {}
        if kinds.keys() <= rows.keys():
            changed = {
                name: kind
                for name, kind in kinds.items()
                if kind and kind != rows[name]["kind"]
            }
        list(threads.map(write_kind, changed.keys(), changed.values()))
    volume.commit()
    unfinished = [name for name in names if not is_finished[name]]
    return ScenesOnVolume(rows, unfinished, len(changed))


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
    job = Job(
        name="scene-list",
        work="training scenes",
        note="brings the list of scenes up to date",
        expected_minutes=1,
        max_minutes=10,
        cores=1,
        memory_gib=1,
    )
    kinds = {name: row["kind"] for name, row in listed.items()}
    (on_volume,) = run_job(job, read_scenes, [(kinds,)])
    scenes = on_volume.rows
    missing = [name for name in listed if name not in scenes]
    if missing:
        sys.exit(
            "\n".join(
                f"{SCENE_LIST}: {name} is not finished on the volume"
                for name in missing
            )
        )

    for name, row in listed.items():
        scenes[name] |= {column: row[column] for column in ("kind", "place", "split")}

    with SCENE_LIST.open("w", newline="") as table:
        writer = csv.DictWriter(table, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(scenes[name] for name in sorted(scenes))
    print(
        f"{SCENE_LIST}: {len(scenes)} scenes, {len(scenes) - len(listed)} of them new. "
        f"Changed the kind in {on_volume.changed_kinds} scene files"
    )
    if on_volume.unfinished:
        names = ", ".join(on_volume.unfinished)
        print(f"left out, because they are not finished: {names}")


if __name__ == "__main__":
    main()
