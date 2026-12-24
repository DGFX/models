from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from data.copying import (
    SCENES,
    CopiedScene,
    Expected,
    FailedScene,
    Machine,
    copy_scene,
    copy_scenes,
    image,
    volume,
)
from data.download import RemoteZip, list_hugging_face_files
from data.scene import SceneFacts, SceneWriter
from shared.cameras import pinhole_cameras, read_colmap
from shared.modal_jobs import paid

REPOSITORY = "nvidia/PhysicalAI-NuRec-PPISP"
REVISION = "2521064a3af6ab1c1caa2ba1b01ddde7eecded69"
MACHINE = Machine(cores=1, memory_gib=2, max_containers=8)

# The scenes with their number of photos.
SEQUENCES = {
    "valiant": 529,
    "valiant_auto": 81,
    "toro": 480,
    "toro_auto": 88,
    "struktur28": 518,
    "struktur28_auto": 59,
    "huerstholz": 707,
    "huerstholz_auto": 123,
}

app = modal.App(image=image, volumes={str(SCENES): volume})


def write_sequence(scene: str, writer: SceneWriter) -> SceneFacts:
    place = scene.removesuffix("_auto")
    files = list_hugging_face_files(REPOSITORY, REVISION, "colmap")
    archive = RemoteZip(files[f"colmap/{place}_colmap.zip"])
    with TemporaryDirectory() as folder:
        for name in ("cameras.bin", "images.bin", "points3D.bin"):
            content = archive.read(f"{scene}/sparse/0/{name}")
            (Path(folder) / name).write_bytes(content)
        model = read_colmap(Path(folder))
    writer.write_points(model.points["position"], model.points["colour"])

    cameras = pinhole_cameras(model)
    photo_folder = f"{scene}/images/"
    photos = [
        path.removeprefix(photo_folder)
        for path, member in archive.members.items()
        if path.startswith(photo_folder) and not member.is_dir()
    ]

    def write_photo(name: str) -> None:
        writer.write_photo(
            name.replace(".JPG", ".jpg"),
            archive.read(f"{photo_folder}{name}"),
            camera=cameras[name],
        )

    with ThreadPoolExecutor(8) as threads:
        list(threads.map(write_photo, photos))
    if scene == place:
        notes = [
            (
                "The brightness changes from photo to photo on purpose: the source "
                "took them with exposure bracketing of +/-2 EV."
            ),
            f"The scene {place}_auto is the same place with automatic exposure.",
        ]
    else:
        notes = [
            (
                "The source processed these photos again with automatic exposure and "
                "white balance."
            ),
            f"The scene {place} is the same place with exposure bracketing.",
        ]
    return SceneFacts(
        url=f"https://huggingface.co/datasets/{REPOSITORY}/tree/{REVISION}/colmap",
        revision=REVISION,
        licence="CC BY 4.0",
        credit="PPISP Dataset, NVIDIA Corporation",
        kind="object",
        notes=notes,
    )


@app.function()
@paid
def copy_sequence(scene: str) -> CopiedScene | FailedScene | None:
    return copy_scene("ppisp", scene, write_sequence)


def main(first: int | None) -> None:
    # Measured on the 529 photos of valiant.
    expected = {
        scene: Expected(seconds=0.09 * photos, bytes=0.39e6 * photos)
        for scene, photos in SEQUENCES.items()
    }
    copy_scenes("ppisp", copy_sequence, expected, MACHINE, first)
