import hashlib
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import modal

from models.compressor.image import SCENES, scene_volume, tools_image
from shared.modal_jobs import Job, paid, run_job

with tools_image.imports():
    import numpy as np

    from models.compressor.tool import ONE_BLOCK, UNCHANGED, ToolError, thin
    from shared.splats import Splat, read_ply, write_ply

THINNED = 500_000
JOINED = 3_000_000
APART = 200

app = modal.App(include_source=False)


def below_the_limit(folder: Path) -> dict[str, Any]:
    source = SCENES / "10T6/3dgs.ply"
    answer: dict[str, Any] = {"splats": len(read_ply(source))}
    for name, program in (("unchanged", UNCHANGED), ("changed", ONE_BLOCK)):
        target = folder / f"{name}.ply"
        effort = thin(source, target, THINNED, program)
        answer[name] = {
            **asdict(effort),
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        }
    return answer


def above_the_limit(folder: Path) -> dict[str, Any]:
    source = SCENES / "1160/3dgs.ply"
    answer: dict[str, Any] = {"splats": len(read_ply(source))}
    try:
        thin(source, folder / "unchanged.ply", THINNED, UNCHANGED)
    except ToolError as error:
        answer["unchanged"] = str(error)
    effort = thin(source, folder / "changed.ply", THINNED)
    splats = len(read_ply(folder / "changed.ply"))
    answer["changed"] = {**asdict(effort), "splats": splats}
    return answer


def joined_scenes(folder: Path) -> dict[str, Any]:
    first = read_ply(SCENES / "1sGq/3dgs.ply")
    second = read_ply(SCENES / "10T6/3dgs.ply").table[: JOINED - len(first)]
    second["x"] += APART
    source = folder / "joined.ply"
    write_ply(source, Splat(np.concatenate([first.table, second]), first.notes))
    effort = thin(source, folder / "changed.ply", THINNED)
    return {"splats": JOINED, "changed": asdict(effort)}


CASES = {
    "below the limit": below_the_limit,
    "above the limit": above_the_limit,
    "joined scenes": joined_scenes,
}


@app.function(image=tools_image, volumes={str(SCENES): scene_volume})
@paid
def try_case(name: str) -> dict[str, Any]:
    with TemporaryDirectory() as folder:
        return {"case": name, **CASES[name](Path(folder))}


def main() -> None:
    job = Job(
        name="compressor-block-limit",
        work="compressor",
        note="thins below and above the block limit with and without our change",
        expected_minutes=6,
        max_minutes=15,
        cores=4,
        memory_gib=12,
        containers=len(CASES),
    )
    for answer in run_job(job, try_case, [(name,) for name in CASES]):
        print(answer)


if __name__ == "__main__":
    main()
