"""How long the picker and the whole folder take, and which parts take the longest."""

import json
import sys
from pathlib import Path

import modal

from models.splat_to_dataset.on_modal import COUNT, SCENES, image, volumes
from shared.modal_jobs import Job, paid, run_job
from shared.splats import read_ply

app = modal.App()

with image.imports():
    import torch

    from models.splat_to_dataset import folder
    from models.splat_to_dataset.timed import timed
    from shared.camera_picker import explore, picker


@app.function(image=image, volumes=volumes)
@paid
def measure(scene: str) -> dict[str, str | int | float | dict[str, float]]:
    torch.zeros(1).cuda()
    splat, reading = timed({}, lambda: read_ply(SCENES[scene] / "splat.ply"))
    picked, picking = timed(
        {
            "free space": (explore, "space_of"),
            "looking around": (explore, "look_around"),
            "up": (explore, "find_up"),
            "judging pictures": (explore, "picture_faults"),
            "surface": (explore, "surface_around"),
            "rings": (explore, "rings"),
            "counting what is seen": (picker, "coverage_of"),
            "greedy": (picker, "greedy"),
            "exchange": (picker, "exchange"),
        },
        lambda: picker.pick_cameras(splat, COUNT),
    )
    picking_gb = torch.cuda.max_memory_allocated() / 1e9
    torch.cuda.reset_peak_memory_stats()
    _, writing = timed(
        {
            "drawing the layers": (folder, "look_through"),
            "turning them into pictures": (folder, "pictures"),
            "start points": (folder, "points_from_depth"),
        },
        lambda: folder.write_folder(Path("/tmp/folder"), splat, picked),
    )
    return {
        "scene": scene,
        "splats": len(splat),
        "seconds to read the file": reading["all"],
        "seconds to pick": picking,
        "GB to pick": round(picking_gb, 1),
        "seconds to write": writing,
        "GB to write": round(torch.cuda.max_memory_allocated() / 1e9, 1),
    }


def main() -> None:
    gpu, *rest = sys.argv[1:]
    scenes = rest or list(SCENES)
    job = Job(
        name="measure-picker",
        work="splat to dataset",
        note=f"seconds and memory of the picker and the folder: {', '.join(scenes)}",
        gpu=gpu,
        cores=2,
        memory_gib=12,
        expected_minutes=1 + 2 * len(scenes),
        max_minutes=3 + 5 * len(scenes),
    )
    print(json.dumps(run_job(job, measure, [(scene,) for scene in scenes]), indent=1))


if __name__ == "__main__":
    main()
