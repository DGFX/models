import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import cache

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
from data.download import RemoteFile, RemoteZip
from data.scene import Camera, Lens, SceneFacts, SceneWriter

RELEASE = "https://github.com/YoYo000/BlendedMVS/releases/download/v1.0.0/BlendedMVS"
MACHINE = Machine(cpu=1, memory_gib=1, max_containers=10)

app = modal.App(
    "dgfx-models-copy-blendedmvs", image=image, volumes={str(SCENES): volume}
)


@cache
def open_archive() -> RemoteZip:
    return RemoteZip(
        *(RemoteFile(f"{RELEASE}.z{part:02d}", 1_950_000_000) for part in range(1, 16)),
        RemoteFile(f"{RELEASE}.zip", 281_708_973),
    )


def parse_camera(text: str) -> Camera:
    numbers = [
        float(word) for word in text.split() if word not in ("extrinsic", "intrinsic")
    ]
    fx, _, cx, _, fy, cy = numbers[16:22]
    return Camera(Lens(768, 576, fx, fy, cx, cy), np.array(numbers[:16]).reshape(4, 4))


def parse_pfm(content: bytes) -> NDArray[np.float32]:
    _, size, scale, pixels = content.split(b"\n", 3)
    width, height = map(int, size.split())
    byte_order = "<" if float(scale) < 0 else ">"
    rows_from_below = np.frombuffer(pixels, f"{byte_order}f4").reshape(height, width)
    return rows_from_below[::-1]


def write_place(place: str, writer: SceneWriter) -> SceneFacts:
    archive = open_archive()
    folder = f"BlendedMVS/{place}"

    def write_photo(number: str) -> None:
        camera = archive.read(f"{folder}/cams/{number}_cam.txt")
        depth = archive.read(f"{folder}/rendered_depth_maps/{number}.pfm")
        writer.write_photo(
            f"{number}.jpg",
            archive.read(f"{folder}/blended_images/{number}.jpg"),
            camera=parse_camera(camera.decode()),
            depth=parse_pfm(depth),
        )

    photo_path = re.compile(rf"{folder}/blended_images/(\d+)\.jpg")
    numbers = [
        match[1] for match in map(photo_path.fullmatch, archive.members) if match
    ]
    with ThreadPoolExecutor(8) as threads:
        list(threads.map(write_photo, numbers))
    return SceneFacts(
        url="https://github.com/YoYo000/BlendedMVS",
        revision="release v1.0.0",
        licence="CC BY 4.0",
        credit="BlendedMVS, Yao et al., CVPR 2020",
    )


@app.function(cpu=1, memory=1024, timeout=300, max_containers=1, scaledown_window=2)
def list_places() -> dict[str, float]:
    """Returns the places with at least 20 photos and the bytes to download for each."""
    needed = re.compile(
        r"BlendedMVS/(\w+)/(?:blended_images/\d+\.jpg|rendered_depth_maps/\d+\.pfm)"
    )
    photos = Counter[str]()
    size = Counter[str]()
    for path, member in open_archive().members.items():
        if match := needed.fullmatch(path):
            photos[match[1]] += path.endswith(".jpg")
            size[match[1]] += member.compress_size
    return {place: size[place] for place in sorted(photos) if photos[place] >= 20}


@app.function(
    cpu=MACHINE.cpu,
    memory=int(MACHINE.memory_gib * 1024),
    max_containers=MACHINE.max_containers,
    timeout=1200,
    scaledown_window=2,
)
def copy_place(place: str) -> CopiedScene | None:
    return copy_scene("blendedmvs", place, write_place, MACHINE)


@app.local_entrypoint()
def main(first: int | None = None) -> None:
    copy_scenes(copy_place, list_places.remote(), MACHINE, first)
