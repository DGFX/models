import json
from pathlib import Path

import cv2
import modal
import numpy as np
from modal.types import FileEntryType

from shared.cameras import Camera, pinhole_cameras, read_colmap
from shared.splats import POSITION, Splat, read_ply_header

SCENES = Path("/scenes")
scenes_volume = modal.Volume.from_name("dgfx-models-training-scenes", version=2)
image = (
    modal.Image.debian_slim("3.13")
    .uv_pip_install("numpy==2.5.5", "opencv-python-headless==5.1.0.95")
    .add_local_python_source("data", "shared")
)


def list_scenes(source: str) -> list[str]:
    return sorted(
        Path(entry.path).name
        for entry in scenes_volume.listdir(source)
        if entry.type == FileEntryType.DIRECTORY
    )


def read_scene(folder: Path) -> dict:
    return json.loads((folder / "scene.json").read_text())


def read_cameras(folder: Path) -> list[Camera]:
    cameras = pinhole_cameras(read_colmap(folder / "sparse/0"))
    return [cameras[photo] for photo in sorted(cameras)]


def read_image(path: Path, flags: int) -> np.ndarray:
    pixels = cv2.imread(str(path), flags | cv2.IMREAD_IGNORE_ORIENTATION)
    if pixels is None:
        raise ValueError(f"{path} is missing or is not a picture")
    return pixels


def read_photo(folder: Path, camera: Camera, flags: int) -> np.ndarray:
    photo = read_image(folder / "images" / camera.name, flags)
    if photo.shape[:2] != (camera.height, camera.width):
        raise ValueError(
            f"{folder / 'images' / camera.name} has {photo.shape[1]} x {photo.shape[0]}"
            f" pixels, its camera has {camera.width} x {camera.height}"
        )
    return photo


def read_mask(folder: Path, photo: str) -> np.ndarray | None:
    path = folder / "masks" / f"{photo}.png"
    return read_image(path, cv2.IMREAD_GRAYSCALE) if path.exists() else None


def read_depth(folder: Path, photo: str) -> np.ndarray | None:
    path = folder / "depth" / f"{photo}.tif"
    return cv2.imread(str(path), cv2.IMREAD_UNCHANGED) if path.exists() else None


def read_some_rows(path: Path, max_rows: int) -> Splat:
    header = read_ply_header(path)
    vertex = header.elements[0]
    blocks = 32 if vertex.count > max_rows else 1
    rows = min(vertex.count, max_rows) // blocks
    first_rows = np.linspace(0, vertex.count - rows, blocks).astype(int)
    return Splat(
        np.concatenate(
            [
                np.fromfile(
                    path,
                    vertex.dtype,
                    rows,
                    offset=header.size + int(first) * vertex.dtype.itemsize,
                )
                for first in first_rows
            ]
        )
    )


def read_opaque_splats(folder: Path) -> Splat:
    splat = read_some_rows(folder / "splat.ply", max_rows=300_000)
    return Splat(splat.table[splat.opacities() > 0.5])


def read_object_splats(folder: Path) -> np.ndarray:
    splat = read_opaque_splats(folder)
    return splat.columns(POSITION)[splat.table["object"] == 1]


def read_clouds(folder: Path) -> dict[str, np.ndarray]:
    clouds = {}
    if (folder / "splat.ply").exists():
        clouds["splat"] = read_opaque_splats(folder).columns(POSITION)
    if (folder / "points.ply").exists():
        points = read_some_rows(folder / "points.ply", max_rows=600_000)
        clouds["points"] = points.columns(POSITION)
    return clouds
