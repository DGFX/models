import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import cache

import modal
import numpy as np
from numpy.typing import NDArray

from data.copying import (
    SCENES,
    WORK,
    CopiedScene,
    Expected,
    FailedScene,
    Machine,
    copy_scene,
    copy_scenes,
    image,
    volume,
)
from data.download import RemoteFile, RemoteZip
from data.scene import SceneFacts, SceneWriter
from shared.cameras import Camera
from shared.modal_jobs import Job, paid, run_job

RELEASE = "https://github.com/YoYo000/BlendedMVS/releases/download/v1.0.0/BlendedMVS"
# Every photo of this doll shows lines of other views, 47 of 107 on the doll itself.
BROKEN_PLACE = "5bf21799d43923194842c001"
# Photos in which lines of another view run over the object itself, chosen by eye.
# Photos with such lines only behind the object, or on one small spot of it, stay.
DOUBLE_EXPOSURES = {
    "5be3a5fb8cfdd56947f6b67c": (172, 185, 209, 220, 264, 276),
    "5bf03590d4392319481971dc": (24, 61, 118, 121, 124, 133),
}
# Found by comparing the backgrounds of photos whose cameras look in other directions.
# In all of them the depth maps cover the object, but hardly anything behind it.
TURNING_OBJECTS = (
    "5a7d3db14989e929563eb153",
    "5a8aa0fab18050187cbe060e",
    "5a969eea91dfc339a9a3ad2c",
    "5ab8b8e029f5351f7f2ccf59",
    "5ae2e9c5fe405c5076abc6b2",
    "5b21e18c58e2823a67a10dd8",
    "5bcf979a6d5f586b95c258cd",
    "5beb6e66abd34c35e18e66b9",
    "5c189f2326173c3a09ed7ef3",
)
MACHINE = Machine(cores=1, memory_gib=1, max_containers=10)

app = modal.App(image=image, volumes={str(SCENES): volume})


@cache
def open_archive() -> RemoteZip:
    return RemoteZip(
        *(RemoteFile(f"{RELEASE}.z{part:02d}", 1_950_000_000) for part in range(1, 16)),
        RemoteFile(f"{RELEASE}.zip", 281_708_973),
    )


def parse_camera(photo: str, text: str) -> Camera:
    numbers = [
        float(word) for word in text.split() if word not in ("extrinsic", "intrinsic")
    ]
    focal_x, _, centre_x, _, focal_y, centre_y = numbers[16:22]
    return Camera(
        name=photo,
        width=768,
        height=576,
        focal=(focal_x, focal_y),
        centre=(centre_x, centre_y),
        world_to_camera=np.array(numbers[:16]).reshape(4, 4),
    )


def parse_pfm(content: bytes) -> NDArray[np.float32]:
    _, size, scale, pixels = content.split(b"\n", 3)
    width, height = map(int, size.split())
    byte_order = "<" if float(scale) < 0 else ">"
    rows_from_below = np.frombuffer(pixels, f"{byte_order}f4").reshape(height, width)
    return rows_from_below[::-1]


def notes_of(place: str) -> list[str]:
    notes = []
    if place in DOUBLE_EXPOSURES:
        photos = ", ".join(f"{number:08d}.jpg" for number in DOUBLE_EXPOSURES[place])
        notes.append(f"left out, because they show two views at once: {photos}")
    if place in TURNING_OBJECTS:
        notes.append(
            "the object turns and the background does not, so the cameras are right"
            " only where the depth map has a value"
        )
    return notes


def write_place(place: str, writer: SceneWriter) -> SceneFacts:
    archive = open_archive()
    folder = f"BlendedMVS/{place}"

    def write_photo(number: str) -> None:
        photo = f"{number}.jpg"
        camera = archive.read(f"{folder}/cams/{number}_cam.txt")
        depth = archive.read(f"{folder}/rendered_depth_maps/{number}.pfm")
        writer.write_photo(
            photo,
            archive.read(f"{folder}/blended_images/{photo}"),
            camera=parse_camera(photo, camera.decode()),
            depth=parse_pfm(depth),
        )

    photo_path = re.compile(rf"{folder}/blended_images/(\d+)\.jpg")
    numbers = [
        match[1]
        for match in map(photo_path.fullmatch, archive.members)
        if match and int(match[1]) not in DOUBLE_EXPOSURES.get(place, ())
    ]
    with ThreadPoolExecutor(8) as threads:
        list(threads.map(write_photo, numbers))
    return SceneFacts(
        url="https://github.com/YoYo000/BlendedMVS",
        revision="release v1.0.0",
        licence="CC BY 4.0",
        credit="BlendedMVS, Yao et al., CVPR 2020",
        notes=notes_of(place),
    )


@app.function()
@paid
def list_places() -> dict[str, Expected]:
    """Returns the good places with at least 20 photos."""
    needed = re.compile(
        r"BlendedMVS/(\w+)/(?:blended_images/\d+\.jpg|rendered_depth_maps/\d+\.pfm)"
    )
    photos = Counter[str]()
    size = Counter[str]()
    for path, member in open_archive().members.items():
        if match := needed.fullmatch(path):
            photos[match[1]] += path.endswith(".jpg")
            size[match[1]] += member.compress_size
    # Measured: one container copies 15 MB of the download per second, and the scenes
    # on the volume are three quarters as large as the download.
    return {
        place: Expected(seconds=size[place] / 15e6, bytes=0.75 * size[place])
        for place in sorted(photos)
        if photos[place] >= 20 and place != BROKEN_PLACE
    }


@app.function()
@paid
def copy_place(place: str) -> CopiedScene | FailedScene | None:
    return copy_scene("blendedmvs", place, write_place)


def main(first: int | None) -> None:
    listing = Job(
        name="list-blendedmvs",
        work=WORK,
        note="list the places of BlendedMVS",
        expected_minutes=0.2,
        max_minutes=5,
        cores=1,
        memory_gib=1,
    )
    (places,) = run_job(listing, list_places, [()])
    copy_scenes("blendedmvs", copy_place, places, MACHINE, first)
