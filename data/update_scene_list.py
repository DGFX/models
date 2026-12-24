"""Brings data/scenes.csv up to date with the scene files on the volume."""

import csv
import re
from argparse import ArgumentParser
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor

import modal

from data.copying import SCENES, WORK, change_scenes, image, list_folders, volume
from data.scene import is_finished, read_scene
from data.scene_list import (
    ALLOWED,
    COLUMNS,
    COUNTS,
    LICENCES,
    PARTS,
    SCENE_LIST,
    check_each_scene_once,
    name_of,
    read_scene_list,
    stop_if_any,
)
from shared.modal_jobs import Job, paid, run_job

app = modal.App(image=image)


def read_row(name: str) -> dict[str, str] | None:
    """Returns the row of a finished scene without its place and its split."""
    if not is_finished(SCENES / name):
        return None
    scene = read_scene(SCENES / name)
    tier = re.search(r"/\d+_(showcase|evaluation_ready|training_ready)/", scene["url"])
    roles = set(scene["roles"].values())
    parts = (scene.get("camera_check") or {}).get("parts", {})
    return {
        "source": scene["source"],
        "scene": scene["scene"],
        "licence": scene["licence"],
        "kind": scene["kind"] or "",
        "place": "",
        "split": "",
        **{count: str(scene["counts"][count]) for count in COUNTS},
        **{
            f"{part}_fit": parts[part]["fits"] if part in parts else ""
            for part in PARTS
        },
        "caption": "yes" if scene["captions"] else "no",
        "defects": "; ".join(scene["defects"]),
        "tier": tier[1] if tier else "",
        "photo_roles": ("unknown" if "unknown" in roles else "known") if roles else "",
    }


@app.function(volumes={str(SCENES): volume})
@paid
def read_scenes(
    names: Sequence[str], kinds: Mapping[str, str]
) -> tuple[dict[str, dict[str, str]], int]:
    """Returns the rows of the finished scenes, and how many kinds it changed.

    It writes the kinds of the listed scenes into the scene files, but none of them
    when one of these scenes is not finished.
    """
    with ThreadPoolExecutor(32) as threads:
        found = zip(names, threads.map(read_row, names), strict=True)
        rows = {name: row for name, row in found if row}
    changed = {}
    if kinds.keys() <= rows.keys():
        changed = {
            name: {"kind": kind}
            for name, kind in kinds.items()
            if kind and kind != rows[name]["kind"]
        }
    change_scenes(changed)
    return rows, len(changed)


def main() -> None:
    ArgumentParser(description=__doc__).parse_args()
    rows = read_scene_list() if SCENE_LIST.exists() else {}
    problems = list(check_each_scene_once(rows))
    problems += [
        f"line {line}, {name_of(row)}: the kind {row['kind']!r} is not allowed"
        for line, row in rows.items()
        if row["kind"] not in ("", *ALLOWED["kind"])
    ]
    stop_if_any(problems)

    listed = {name_of(row): row for row in rows.values()}
    job = Job(
        name="scene-list",
        work=WORK,
        note="brings the list of scenes up to date",
        expected_minutes=1,
        max_minutes=10,
        cores=1,
        memory_gib=1,
    )
    kinds = {name: row["kind"] for name, row in listed.items()}
    names = [
        f"{source}/{scene}"
        for source in list_folders("/")
        if source in LICENCES
        for scene in list_folders(source)
    ]
    ((scenes, changed_kinds),) = run_job(job, read_scenes, [(names, kinds)])
    missing = [name for name in listed if name not in scenes]
    stop_if_any([f"{name} is not finished on the volume" for name in missing])

    for name, row in listed.items():
        scenes[name] |= {column: row[column] for column in ("kind", "place", "split")}

    with SCENE_LIST.open("w", newline="") as table:
        writer = csv.DictWriter(table, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(scenes[name] for name in sorted(scenes))
    print(
        f"{SCENE_LIST}: {len(scenes)} scenes, {len(scenes) - len(listed)} of them new. "
        f"Changed the kind in {changed_kinds} scene files"
    )
    unfinished = [name for name in names if name not in scenes]
    if unfinished:
        print(f"left out, because they are not finished: {', '.join(unfinished)}")
