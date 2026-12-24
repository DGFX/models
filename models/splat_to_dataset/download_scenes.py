import sys
import time
import urllib.request
from pathlib import Path

import modal

from shared.modal_jobs import Job, paid, run_job

WANDERLAND = (
    "https://huggingface.co/datasets/ai4ce/wanderland/resolve/"
    "2ef8b26ff077af751bb37440b5d8fc6b27f8acbc/data/v1"
)
WANDERLAND_FILES = {
    "3dgs.ply": "splat.ply",
    "sparse/0/cameras.bin": "sparse/0/cameras.bin",
    "sparse/0/images.bin": "sparse/0/images.bin",
    "sparse/0/points3D.bin": "sparse/0/points3D.bin",
}
OWN = Path("/work")
own_volume = modal.Volume.from_name(
    "dgfx-models-splat-to-dataset", create_if_missing=True
)

app = modal.App()
image = modal.Image.debian_slim(python_version="3.13").add_local_python_source(
    "shared", "models"
)


@app.function(image=image, volumes={str(OWN): own_volume})
@paid
def download(scene: str) -> str:
    started = time.monotonic()
    folder = OWN / "scenes" / scene.split("/")[1]
    for source, target in WANDERLAND_FILES.items():
        (folder / target).parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{WANDERLAND}/{scene}/{source}", folder / target)
    own_volume.commit()
    size_mb = sum(file.stat().st_size for file in folder.rglob("*.*")) / 1e6
    return f"{scene}: {size_mb:.0f} MB in {time.monotonic() - started:.0f} s"


def main() -> None:
    scenes = sys.argv[1:]
    job = Job(
        name="splat-to-dataset-scenes",
        work="splat to dataset",
        note=f"downloads {len(scenes)} public splats that can never become test scenes",
        expected_minutes=1,
        max_minutes=6,
        cores=1,
        memory_gib=2,
        containers=len(scenes),
    )
    for line in run_job(job, download, [(scene,) for scene in scenes]):
        print(line)


if __name__ == "__main__":
    main()
