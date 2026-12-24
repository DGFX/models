import json
import struct
from dataclasses import dataclass
from pathlib import Path

import cv2
import modal
import numpy as np

SCENES = Path("/scenes")
scenes_volume = modal.Volume.from_name("dgfx-models-training-scenes", version=2)
image = (
    modal.Image.debian_slim("3.13")
    .uv_pip_install("numpy==2.5.5", "opencv-python-headless==5.1.0.95")
    .add_local_python_source("data")
)


@dataclass(frozen=True)
class Camera:
    photo: str
    width: int
    height: int
    intrinsics: np.ndarray
    world_to_camera: np.ndarray


def get_scenes(source: str) -> list[str]:
    return sorted(path.parent.name for path in (SCENES / source).glob("*/scene.json"))


def read_scene(folder: Path) -> dict:
    return json.loads((folder / "scene.json").read_text())


def read_intrinsics(path: Path) -> dict[int, tuple[int, int, np.ndarray]]:
    model = path.read_bytes()
    intrinsics = {}
    offset = 8
    for _ in range(struct.unpack_from("<Q", model)[0]):
        camera_id, kind, width, height = struct.unpack_from("<iiQQ", model, offset)
        offset += 24
        if kind == 0:
            f, cx, cy = struct.unpack_from("<3d", model, offset)
            fx = fy = f
            offset += 24
        elif kind == 1:
            fx, fy, cx, cy = struct.unpack_from("<4d", model, offset)
            offset += 32
        else:
            raise ValueError(f"{path}: camera model {kind} is not a pinhole camera")
        matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        intrinsics[camera_id] = (width, height, matrix)
    return intrinsics


def rotation_from_quaternion(w: float, x: float, y: float, z: float) -> np.ndarray:
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def read_cameras(folder: Path) -> list[Camera]:
    intrinsics = read_intrinsics(folder / "sparse/0/cameras.bin")
    model = (folder / "sparse/0/images.bin").read_bytes()
    cameras = []
    offset = 8
    for _ in range(struct.unpack_from("<Q", model)[0]):
        _, *pose, camera_id = struct.unpack_from("<i7di", model, offset)
        offset += 64
        name_end = model.index(b"\0", offset)
        photo = model[offset:name_end].decode()
        points_in_photo = struct.unpack_from("<Q", model, name_end + 1)[0]
        offset = name_end + 9 + 24 * points_in_photo

        world_to_camera = np.eye(4)
        world_to_camera[:3, :3] = rotation_from_quaternion(*pose[:4])
        world_to_camera[:3, 3] = pose[4:]
        cameras.append(Camera(photo, *intrinsics[camera_id], world_to_camera))
    return sorted(cameras, key=lambda camera: camera.photo)


def read_image(path: Path, flags: int) -> np.ndarray:
    pixels = cv2.imread(str(path), flags | cv2.IMREAD_IGNORE_ORIENTATION)
    if pixels is None:
        raise ValueError(f"{path} is missing or is not a picture")
    return pixels


def read_photo(folder: Path, camera: Camera, flags: int) -> np.ndarray:
    photo = read_image(folder / "images" / camera.photo, flags)
    if photo.shape[:2] != (camera.height, camera.width):
        raise ValueError(
            f"{folder / 'images' / camera.photo} has {photo.shape[1]} x {photo.shape[0]}"
            f" pixels, its camera has {camera.width} x {camera.height}"
        )
    return photo


def read_mask(folder: Path, photo: str) -> np.ndarray | None:
    path = folder / "masks" / f"{photo}.png"
    return read_image(path, cv2.IMREAD_GRAYSCALE) if path.exists() else None


def read_depth(folder: Path, photo: str) -> np.ndarray | None:
    path = folder / "depth" / f"{photo}.tif"
    return cv2.imread(str(path), cv2.IMREAD_UNCHANGED) if path.exists() else None


def read_ply(path: Path, max_rows: int) -> np.ndarray:
    types = {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4"}
    with path.open("rb") as ply:
        header = []
        while (line := ply.readline().decode().strip()) != "end_header":
            if not line:
                raise ValueError(f"{path}: the header has no end")
            header.append(line.split())
        start = ply.tell()
    if ["format", "binary_little_endian", "1.0"] not in header:
        raise ValueError(f"{path} is not a binary little-endian file")
    elements = [line for line in header if line[0] == "element"]
    if len(elements) != 1:
        raise ValueError(f"{path} has more than one element")
    rows = int(elements[0][2])
    row = np.dtype(
        [(line[2], types[line[1]]) for line in header if line[0] == "property"]
    )
    if rows <= max_rows:
        return np.fromfile(path, row, rows, offset=start)
    blocks = 32
    first_rows = np.linspace(0, rows - max_rows // blocks, blocks).astype(int)
    return np.concatenate(
        [
            np.fromfile(
                path, row, max_rows // blocks, offset=start + int(first) * row.itemsize
            )
            for first in first_rows
        ]
    )


def read_opaque_splats(folder: Path) -> np.ndarray:
    splats = read_ply(folder / "splat.ply", max_rows=300_000)
    return splats[splats["opacity"] > 0]


def positions_from_rows(rows: np.ndarray) -> np.ndarray:
    return np.stack([rows["x"], rows["y"], rows["z"]], axis=1).astype(np.float32)


def read_clouds(folder: Path) -> dict[str, np.ndarray]:
    clouds = {}
    if (folder / "splat.ply").exists():
        clouds["splat"] = positions_from_rows(read_opaque_splats(folder))
    if (folder / "points.ply").exists():
        points = read_ply(folder / "points.ply", max_rows=600_000)
        clouds["points"] = positions_from_rows(points)
    return clouds
