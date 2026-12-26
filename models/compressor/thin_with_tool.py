import json
import sys
from dataclasses import asdict
from typing import Any

import modal

from models.compressor.image import SCENES, gpu_image, scene_volume, tools_image
from models.compressor.scenes import WANDERLAND
from shared.modal_jobs import Job, paid, run_job

with tools_image.imports():
    from models.compressor.tool import thin

with gpu_image.imports():
    import numpy as np

    from models.compressor.infer import Clock, flag_all_but, look_around, tensors_of
    from shared.splats import Splat, read_ply, write_ply

SIZES = (1_000_000, 500_000, 250_000)

app = modal.App(include_source=False)


@app.function(image=gpu_image, volumes={str(SCENES): scene_volume})
@paid
def write_wanted(scene: str) -> dict[str, Any]:
    folder = SCENES / scene
    splat = read_ply(folder / "3dgs.ply")
    is_flagged = flag_all_but(np.load(folder / "kept-rows.npy"), len(splat))
    is_wanted = look_around(tensors_of(splat), is_flagged, Clock()).is_wanted
    wanted = splat.table[is_wanted.cpu().numpy()]
    write_ply(folder / "wanted.ply", Splat(wanted, splat.notes))
    return {
        "scene": scene,
        "splats": len(splat),
        "flagged": int(is_flagged.sum()),
        "put back": int((is_flagged & is_wanted).sum()),
        "wanted": len(wanted),
    }


@app.function(image=tools_image, volumes={str(SCENES): scene_volume})
@paid
def thin_scene(scene: str, count: int) -> dict[str, Any]:
    folder = SCENES / scene / "tool"
    folder.mkdir(exist_ok=True)
    effort = thin(SCENES / scene / "wanted.ply", folder / f"{count}.ply", count)
    (folder / f"{count}.json").write_text(json.dumps(asdict(effort)))
    (folder / f"{count}.sog.json").unlink(missing_ok=True)
    return {"scene": scene, "splats": count, **asdict(effort)}


def main() -> None:
    scenes = sys.argv[1:] or list(WANDERLAND)
    start = Job(
        name="compressor-wanted",
        work="compressor",
        note=f"writes the splats that both sides start from, {len(scenes)} scenes",
        expected_minutes=0.3 * len(scenes),
        max_minutes=1 + len(scenes),
        gpu="L4",
        cores=2,
        memory_gib=8,
    )
    for answer in run_job(start, write_wanted, [(scene,) for scene in scenes]):
        print(json.dumps(answer))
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
