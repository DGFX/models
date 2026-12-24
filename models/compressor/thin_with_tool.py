import json
import sys
from dataclasses import asdict
from typing import Any

import modal

from models.compressor.image import SCENES, scene_volume, tools_image
from models.compressor.scenes import WANDERLAND
from shared.modal_jobs import Job, paid, run_job

with tools_image.imports():
    from models.compressor.tool import thin

SIZES = (1_000_000, 500_000, 250_000)

app = modal.App(include_source=False)


@app.function(image=tools_image, volumes={str(SCENES): scene_volume})
@paid
def thin_scene(scene: str, count: int) -> dict[str, Any]:
    folder = SCENES / scene / "tool"
    folder.mkdir(exist_ok=True)
    effort = thin(
        SCENES / scene / "without-floaters.ply", folder / f"{count}.ply", count
    )
    (folder / f"{count}.json").write_text(json.dumps(asdict(effort)))
    return {"scene": scene, "splats": count, **asdict(effort)}


def main() -> None:
    scenes = sys.argv[1:] or list(WANDERLAND)
    inputs = [(scene, count) for scene in scenes for count in SIZES]
    job = Job(
        name="compressor-tool-thins",
        work="compressor",
        note=f"the public tool thins {len(scenes)} scenes to {len(SIZES)} sizes",
        expected_minutes=6,
        max_minutes=15,
        cores=2,
        memory_gib=6,
        containers=min(6, len(inputs)),
    )
    for answer in run_job(job, thin_scene, inputs):
        print(json.dumps(answer))


if __name__ == "__main__":
    main()
