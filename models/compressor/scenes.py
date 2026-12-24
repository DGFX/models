import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import modal

from models.compressor.image import SCENES, scene_volume, tools_image
from shared.modal_jobs import Job, paid, run_job

with tools_image.imports():
    import numpy as np

    from models.compressor.tool import rows_without_floaters
    from shared.splats import Splat, read_ply, write_ply

SOURCE = (
    "https://huggingface.co/datasets/ai4ce/wanderland/resolve/"
    "2ef8b26ff077af751bb37440b5d8fc6b27f8acbc/data/v1"
)
WANDERLAND = {
    "1sGq": "01_showcase/1sGqN9LMZ4kiA3DQ-qN8XX5E1ZkxEFOGq",
    "1SgX": "01_showcase/1SgXNp5ImRjkyo83kXPT6lju6aJJ-79Em",
    "10T6": "03_training_ready/10T6pHE4lTzb8CxretC33lWF3PLiHGmod",
    "1160": "03_training_ready/1160-uaebkLWzoBR7OBT-N-GgzY25LvBl",
}
WRONG_PHOTOS = ("1160",)
FILES = (
    "3dgs.ply",
    "sparse/0/cameras.bin",
    "sparse/0/images.bin",
    "sparse/0/points3D.bin",
    "nvs_split/train.txt",
    "nvs_split/val.txt",
)

app = modal.App(include_source=False)


def fetch(address: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(address, target)


def fetch_pictures(address: str, names: set[str], folder: Path) -> int:
    folder.mkdir(parents=True, exist_ok=True)
    found = 0
    with (
        urllib.request.urlopen(address) as response,
        tarfile.open(fileobj=response, mode="r|gz") as archive,
    ):
        for member in archive:
            name = Path(member.name).name
            content = archive.extractfile(member)
            if name in names and content is not None:
                (folder / name).write_bytes(content.read())
                found += 1
    return found


@app.function(image=tools_image, volumes={str(SCENES): scene_volume})
@paid
def fetch_scene(scene: str) -> dict[str, Any]:
    folder = SCENES / scene
    source = f"{SOURCE}/{WANDERLAND[scene]}"
    for name in FILES:
        fetch(f"{source}/{name}", folder / name)
    names = set((folder / "nvs_split/val.txt").read_text().split())
    photos = fetch_pictures(f"{source}/images.tar.gz", names, folder / "photos")
    masks = fetch_pictures(f"{source}/images_mask.tar.gz", names, folder / "masks")

    splat = read_ply(folder / "3dgs.ply")
    started = time.monotonic()
    kept = rows_without_floaters(splat)
    seconds = time.monotonic() - started
    np.save(folder / "kept-rows.npy", kept)
    write_ply(folder / "without-floaters.ply", Splat(splat.table[kept], splat.notes))
    return {
        "scene": scene,
        "splats": len(splat),
        "floaters": len(splat) - len(kept),
        "seconds for the floater rule": round(seconds, 1),
        "photos": photos,
        "masks": masks,
        "kept-out cameras": len(names),
    }


def main() -> None:
    scenes = sys.argv[1:] or list(WANDERLAND)
    job = Job(
        name="compressor-scenes",
        work="compressor",
        note=f"downloads {len(scenes)} scenes and runs the floater rule",
        expected_minutes=3,
        max_minutes=12,
        cores=2,
        memory_gib=8,
        containers=len(scenes),
    )
    for answer in run_job(job, fetch_scene, [(scene,) for scene in scenes]):
        print(answer)


if __name__ == "__main__":
    main()
