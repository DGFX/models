import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import modal
import numpy as np
from numpy.typing import NDArray

from data.copying import (
    SCENES,
    CopiedScene,
    Machine,
    copy_scene,
    copy_scenes,
    image,
    volume,
)
from data.download import RemoteZip, list_hugging_face_files
from data.scene import SceneFacts, SceneWriter, read_cameras

REPOSITORY = "nvidia/PhysicalAI-NuRec-PPISP"
REVISION = "2521064a3af6ab1c1caa2ba1b01ddde7eecded69"
MACHINE = Machine(cpu=1, memory_gib=2, max_containers=8)

app = modal.App("dgfx-models-copy-ppisp", image=image, volumes={str(SCENES): volume})


def open_archive(place: str) -> RemoteZip:
    files = list_hugging_face_files(REPOSITORY, REVISION, "colmap")
    return RemoteZip(files[f"colmap/{place}_colmap.zip"])


def list_photos(archive: RemoteZip, scene: str) -> list[str]:
    folder = f"{scene}/images/"
    return [
        path.removeprefix(folder)
        for path, member in archive.members.items()
        if path.startswith(folder) and not member.is_dir()
    ]


def parse_points(
    content: bytes,
) -> tuple[NDArray[np.float64], NDArray[np.uint8]]:
    """Reads the points of a binary COLMAP model without the photos that see them."""
    (count,) = struct.unpack_from("<Q", content)
    positions = np.empty((count, 3))
    colours = np.empty((count, 3), np.uint8)
    start = 8
    for point in range(count):
        _, *position, red, green, blue, _, photo_count = struct.unpack_from(
            "<Q3d3BdQ", content, start
        )
        positions[point] = position
        colours[point] = red, green, blue
        start += 51 + photo_count * 8
    return positions, colours


def write_sequence(scene: str, writer: SceneWriter) -> SceneFacts:
    place = scene.removesuffix("_auto")
    archive = open_archive(place)
    with TemporaryDirectory() as model:
        for name in ("cameras.bin", "images.bin"):
            content = archive.read(f"{scene}/sparse/0/{name}")
            (Path(model) / name).write_bytes(content)
        cameras = read_cameras(Path(model))
    writer.write_points(*parse_points(archive.read(f"{scene}/sparse/0/points3D.bin")))

    def write_photo(name: str) -> None:
        writer.write_photo(
            name.replace(".JPG", ".jpg"),
            archive.read(f"{scene}/images/{name}"),
            camera=cameras[name],
        )

    with ThreadPoolExecutor(8) as threads:
        list(threads.map(write_photo, list_photos(archive, scene)))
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


@app.function(cpu=1, memory=1024, timeout=300, max_containers=1, scaledown_window=2)
def list_sequences() -> dict[str, float]:
    """Returns the scenes and the bytes to download for each."""
    sizes = {}
    for place in ("valiant", "toro", "struktur28", "huerstholz"):
        archive = open_archive(place)
        for scene in (place, f"{place}_auto"):
            sizes[scene] = sum(
                archive.members[f"{scene}/images/{name}"].compress_size
                for name in list_photos(archive, scene)
            )
    return sizes


@app.function(
    cpu=MACHINE.cpu,
    memory=int(MACHINE.memory_gib * 1024),
    max_containers=MACHINE.max_containers,
    timeout=1200,
    scaledown_window=2,
)
def copy_sequence(scene: str) -> CopiedScene | None:
    return copy_scene("ppisp", scene, write_sequence, MACHINE)


@app.local_entrypoint()
def main(first: int | None = None) -> None:
    copy_scenes(copy_sequence, list_sequences.remote(), MACHINE, first)
