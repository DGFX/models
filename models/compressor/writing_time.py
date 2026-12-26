import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import modal

from models.compressor.image import SCENES, scene_volume, tools_image
from shared.modal_jobs import Job, paid, run_job

with tools_image.imports():
    from models.compressor.tool import splat_transform
    from shared.splats import Splat, read_ply, write_ply

SCENE = "10T6"
PIECE = 100_000
CASES = {
    "as the tool does it, 1 round": (PIECE, "65536", "1"),
    "as the tool does it, 2 rounds": (PIECE, "65536", "2"),
    "small palette 250": (250_000, "1024", "3"),
    "small palette 500": (500_000, "1024", "3"),
    "small palette 1000": (1_000_000, "1024", "3"),
    "medium palette 250": (250_000, "4096", "3"),
}

app = modal.App(include_source=False)


@app.function(image=tools_image, volumes={str(SCENES): scene_volume})
@paid
def write_on_cpu(count: int, entries: str, rounds: str) -> dict[str, Any]:
    folder = SCENES / SCENE / "tool"
    source, file = folder / f"{count}.ply", Path(f"/tmp/{count}.sog")
    if count == PIECE:
        whole = read_ply(folder / "500000.ply")
        source = Path("/tmp/piece.ply")
        write_ply(source, Splat(whole.table[:: len(whole) // count][:count]))
    effort = splat_transform(
        "--sh-palette-size", entries, "--sh-iterations", rounds, source, file
    )
    if count != PIECE:
        kept = folder / f"{count}-{entries}-entries.sog"
        kept.write_bytes(file.read_bytes())
    return {
        "splats": count,
        "entries": entries,
        "rounds": rounds,
        "bytes": file.stat().st_size,
        **asdict(effort),
    }


def main() -> None:
    names = sys.argv[1:] or list(CASES)
    job = Job(
        name="compressor-writing-time",
        work="compressor",
        note="times how long the public tool needs to write SOG on a CPU",
        expected_minutes=6,
        max_minutes=20,
        cores=1,
        memory_gib=4,
        containers=len(names),
    )
    for answer in run_job(job, write_on_cpu, [CASES[name] for name in names]):
        print(json.dumps(answer))


if __name__ == "__main__":
    main()
