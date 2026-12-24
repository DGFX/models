import json
import struct
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

LENS_MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}
LENS_IDS = {name: lens_id for lens_id, (name, _) in LENS_MODELS.items()}
NERFSTUDIO_LENSES = {
    "OPENCV": ("fl_x", "fl_y", "cx", "cy", "k1", "k2", "p1", "p2"),
    "OPENCV_FISHEYE": ("fl_x", "fl_y", "cx", "cy", "k1", "k2", "k3", "k4"),
}
FLIP_Y_AND_Z = np.diag([1.0, -1.0, -1.0, 1.0])

FEATURE = np.dtype([("x", "<f8"), ("y", "<f8"), ("point", "<i8")])
POINT = np.dtype(
    [
        ("id", "<u8"),
        ("position", "<f8", 3),
        ("colour", "u1", 3),
        ("error", "<f8"),
        ("sightings", "<u8"),
    ]
)
SIGHTING = np.dtype([("photo", "<i4"), ("feature", "<i4")])


class CameraFileError(Exception):
    pass


@dataclass(frozen=True)
class Lens:
    model: str
    width: int
    height: int
    parameters: tuple[float, ...]


@dataclass(frozen=True)
class Photo:
    name: str
    lens: int
    rotation: tuple[float, ...]
    translation: tuple[float, ...]
    features: np.ndarray


@dataclass(frozen=True)
class Reconstruction:
    lenses: dict[int, Lens]
    photos: dict[int, Photo]
    points: np.ndarray
    sightings: np.ndarray


@dataclass(frozen=True)
class Camera:
    name: str
    width: int
    height: int
    focal: tuple[float, float]
    centre: tuple[float, float]
    world_to_camera: np.ndarray

    @property
    def position(self) -> np.ndarray:
        rotation = self.world_to_camera[:3, :3]
        return -rotation.T @ self.world_to_camera[:3, 3]

    def resized(self, width: int, height: int) -> "Camera":
        across = width / self.width
        down = height / self.height
        return replace(
            self,
            width=width,
            height=height,
            focal=(self.focal[0] * across, self.focal[1] * down),
            centre=(self.centre[0] * across, self.centre[1] * down),
        )


def rotation_matrix(quaternion: tuple[float, ...]) -> np.ndarray:
    w, x, y, z = np.asarray(quaternion) / np.linalg.norm(quaternion)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def quaternion_of(rotation: np.ndarray) -> tuple[float, ...]:
    diagonal = np.diag(rotation)
    squares = np.array(
        [1 + diagonal.sum(), *(1 + 2 * diagonal - diagonal.sum())],
    )
    largest = int(np.argmax(squares))
    lower = rotation - rotation.T
    sums = rotation + rotation.T
    rows = np.array(
        [
            [squares[0], lower[2, 1], lower[0, 2], lower[1, 0]],
            [lower[2, 1], squares[1], sums[0, 1], sums[0, 2]],
            [lower[0, 2], sums[0, 1], squares[2], sums[1, 2]],
            [lower[1, 0], sums[0, 2], sums[1, 2], squares[3]],
        ]
    )
    quaternion = rows[largest] / np.linalg.norm(rows[largest])
    return tuple(
        float(value) for value in quaternion * (1 if quaternion[0] >= 0 else -1)
    )


def pinhole_cameras(reconstruction: Reconstruction) -> dict[str, Camera]:
    cameras = {}
    for photo in reconstruction.photos.values():
        lens = reconstruction.lenses[photo.lens]
        match lens.model:
            case "PINHOLE":
                focal_x, focal_y, centre_x, centre_y = lens.parameters
            case "SIMPLE_PINHOLE":
                focal_x, centre_x, centre_y = lens.parameters
                focal_y = focal_x
            case _:
                raise CameraFileError(
                    f"{photo.name} was taken with a {lens.model} lens. "
                    "Remove the distortion first, for example with "
                    "`colmap image_undistorter`."
                )
        world_to_camera = np.eye(4)
        world_to_camera[:3, :3] = rotation_matrix(photo.rotation)
        world_to_camera[:3, 3] = photo.translation
        cameras[photo.name] = Camera(
            name=photo.name,
            width=lens.width,
            height=lens.height,
            focal=(focal_x, focal_y),
            centre=(centre_x, centre_y),
            world_to_camera=world_to_camera,
        )
    return cameras


def read_lenses_binary(data: bytes) -> dict[int, Lens]:
    (count,) = struct.unpack_from("<Q", data)
    offset = 8
    lenses = {}
    for _ in range(count):
        lens_id, model, width, height = struct.unpack_from("<iiQQ", data, offset)
        name, parameter_count = LENS_MODELS[model]
        parameters = struct.unpack_from(f"<{parameter_count}d", data, offset + 24)
        lenses[lens_id] = Lens(name, width, height, parameters)
        offset += 24 + 8 * parameter_count
    return lenses


def read_photos_binary(data: bytes) -> dict[int, Photo]:
    (count,) = struct.unpack_from("<Q", data)
    offset = 8
    photos = {}
    for _ in range(count):
        photo_id, *pose, lens = struct.unpack_from("<i7di", data, offset)
        name_end = data.index(b"\0", offset + 64)
        name = data[offset + 64 : name_end].decode("utf-8", "surrogateescape")
        (feature_count,) = struct.unpack_from("<Q", data, name_end + 1)
        features = np.frombuffer(data, FEATURE, feature_count, name_end + 9)
        photos[photo_id] = Photo(name, lens, tuple(pose[:4]), tuple(pose[4:]), features)
        offset = name_end + 9 + features.nbytes
    return photos


def read_points_binary(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    (count,) = struct.unpack_from("<Q", data)
    if count * POINT.itemsize > len(data):
        raise ValueError(count)
    length_at = POINT.fields["sightings"][1] if POINT.fields else 0
    starts = np.empty(count, np.int64)
    offset = 8
    for index in range(count):
        starts[index] = offset
        (sightings,) = struct.unpack_from("<Q", data, offset + length_at)
        offset += POINT.itemsize + SIGHTING.itemsize * sightings

    raw = np.frombuffer(data, np.uint8, offset)
    point_bytes = starts[:, None] + np.arange(POINT.itemsize)
    is_sighting = np.ones(offset, bool)
    is_sighting[:8] = False
    is_sighting[point_bytes] = False
    points = raw[point_bytes].reshape(-1).view(POINT)
    return points, raw[is_sighting].view(SIGHTING)


def write_lenses_binary(lenses: dict[int, Lens]) -> bytes:
    parts = [struct.pack("<Q", len(lenses))]
    for lens_id, lens in lenses.items():
        parts.append(
            struct.pack(
                f"<iiQQ{len(lens.parameters)}d",
                lens_id,
                LENS_IDS[lens.model],
                lens.width,
                lens.height,
                *lens.parameters,
            )
        )
    return b"".join(parts)


def write_photos_binary(photos: dict[int, Photo]) -> bytes:
    parts = [struct.pack("<Q", len(photos))]
    for photo_id, photo in photos.items():
        parts += [
            struct.pack(
                "<i7di", photo_id, *photo.rotation, *photo.translation, photo.lens
            ),
            photo.name.encode("utf-8", "surrogateescape") + b"\0",
            struct.pack("<Q", len(photo.features)),
            photo.features.tobytes(),
        ]
    return b"".join(parts)


def sightings_by_point(points: np.ndarray, sightings: np.ndarray) -> list[np.ndarray]:
    ends = np.cumsum(points["sightings"].astype(np.int64))
    return np.split(sightings, ends[:-1]) if len(points) else []


def write_points_binary(points: np.ndarray, sightings: np.ndarray) -> bytes:
    parts = [struct.pack("<Q", len(points))]
    for point, seen in zip(points, sightings_by_point(points, sightings), strict=True):
        parts += [point.tobytes(), seen.tobytes()]
    return b"".join(parts)


def data_lines(text: str) -> Iterator[str]:
    return (line for line in text.split("\n") if not line.startswith("#"))


def read_lenses_text(text: str) -> dict[int, Lens]:
    lenses = {}
    for line in filter(str.strip, data_lines(text)):
        lens_id, model, width, height, *parameters = line.split()
        if len(parameters) != LENS_MODELS[LENS_IDS[model]][1]:
            raise ValueError(line)
        values = tuple(float(value) for value in parameters)
        lenses[int(lens_id)] = Lens(model, int(width), int(height), values)
    return lenses


def read_photos_text(text: str) -> dict[int, Photo]:
    photos = {}
    lines = data_lines(text)
    for line in lines:
        if not line.strip():
            continue
        photo_id, *pose, lens, name = line.strip().split(maxsplit=9)
        values = tuple(float(value) for value in pose)
        fields = next(lines, "").split()
        features = np.zeros(len(fields) // 3, FEATURE)
        features["x"] = fields[0::3]
        features["y"] = fields[1::3]
        features["point"] = [int(value) for value in fields[2::3]]
        photos[int(photo_id)] = Photo(name, int(lens), values[:4], values[4:], features)
    return photos


def read_points_text(text: str) -> tuple[np.ndarray, np.ndarray]:
    rows = [line.split() for line in filter(str.strip, data_lines(text))]
    points = np.zeros(len(rows), POINT)
    points["id"] = [int(row[0]) for row in rows]
    points["position"] = np.array([row[1:4] for row in rows], float).reshape(-1, 3)
    points["colour"] = np.array([row[4:7] for row in rows], int).reshape(-1, 3)
    points["error"] = [float(row[7]) for row in rows]
    points["sightings"] = [(len(row) - 8) // 2 for row in rows]
    pairs = np.array([int(value) for row in rows for value in row[8:]], "<i4")
    return points, pairs.view(SIGHTING)


def in_full(values: np.ndarray | tuple[float, ...]) -> str:
    return " ".join(f"{value:.17g}" for value in values)


def write_lenses_text(lenses: dict[int, Lens]) -> str:
    lines = ["# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]"]
    lines += [
        f"{lens_id} {lens.model} {lens.width} {lens.height} {in_full(lens.parameters)}"
        for lens_id, lens in lenses.items()
    ]
    return "\n".join(lines) + "\n"


def write_photos_text(photos: dict[int, Photo]) -> str:
    lines = [
        "# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
        "# POINTS2D[] as (X, Y, POINT3D_ID)",
    ]
    for photo_id, photo in photos.items():
        pose = in_full((*photo.rotation, *photo.translation))
        lines.append(f"{photo_id} {pose} {photo.lens} {photo.name}")
        lines.append(
            " ".join(
                f"{x:.17g} {y:.17g} {point}" for x, y, point in photo.features.tolist()
            )
        )
    return "\n".join(lines) + "\n"


def write_points_text(points: np.ndarray, sightings: np.ndarray) -> str:
    lines = [
        "# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)"
    ]
    for point, seen in zip(points, sightings_by_point(points, sightings), strict=True):
        colour = " ".join(str(value) for value in point["colour"])
        track = "".join(f" {photo} {feature}" for photo, feature in seen.tolist())
        lines.append(
            f"{point['id']} {in_full(point['position'])} {colour} "
            f"{point['error']:.17g}{track}"
        )
    return "\n".join(lines) + "\n"


def refuse_impossible_cameras(reconstruction: Reconstruction) -> None:
    for lens in reconstruction.lenses.values():
        if min(lens.width, lens.height) < 1 or not np.isfinite(lens.parameters).all():
            raise ValueError(lens)
    for photo in reconstruction.photos.values():
        pose = (*photo.rotation, *photo.translation)
        if photo.lens not in reconstruction.lenses:
            raise ValueError(photo.name)
        if not np.isfinite(pose).all() or not any(photo.rotation):
            raise ValueError(photo.name)


def read_colmap(folder: Path) -> Reconstruction:
    is_binary = (folder / "cameras.bin").exists()
    suffix = ".bin" if is_binary else ".txt"
    try:
        files = [
            folder / f"{name}{suffix}" for name in ("cameras", "images", "points3D")
        ]
        if is_binary:
            lens_data, photo_data, point_data = (file.read_bytes() for file in files)
            lenses = read_lenses_binary(lens_data)
            photos = read_photos_binary(photo_data)
            points, sightings = read_points_binary(point_data)
        else:
            lens_text, photo_text, point_text = (
                file.read_text("utf-8", "surrogateescape") for file in files
            )
            lenses = read_lenses_text(lens_text)
            photos = read_photos_text(photo_text)
            points, sightings = read_points_text(point_text)
        reconstruction = Reconstruction(lenses, photos, points, sightings)
        refuse_impossible_cameras(reconstruction)
    except OSError as error:
        raise CameraFileError(
            f"{folder.name} does not hold cameras, images and points3D "
            "as .bin or .txt files."
        ) from error
    except (struct.error, LookupError, ValueError, OverflowError) as error:
        raise CameraFileError(
            f"The camera files in {folder.name} are broken or cut off."
        ) from error
    return reconstruction


def write_colmap(
    folder: Path, reconstruction: Reconstruction, *, as_text: bool = False
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    points = (reconstruction.points, reconstruction.sightings)
    if as_text:
        (folder / "cameras.txt").write_text(write_lenses_text(reconstruction.lenses))
        (folder / "images.txt").write_text(
            write_photos_text(reconstruction.photos), "utf-8", "surrogateescape"
        )
        (folder / "points3D.txt").write_text(write_points_text(*points))
    else:
        (folder / "cameras.bin").write_bytes(write_lenses_binary(reconstruction.lenses))
        (folder / "images.bin").write_bytes(write_photos_binary(reconstruction.photos))
        (folder / "points3D.bin").write_bytes(write_points_binary(*points))


def nerfstudio_lens(values: dict[str, Any]) -> Lens:
    model = values.get("camera_model", "OPENCV")
    if model != "OPENCV_FISHEYE":
        model = "OPENCV"
    pinhole = [float(values[name]) for name in ("fl_x", "fl_y", "cx", "cy")]
    distortion = [float(values.get(name, 0)) for name in NERFSTUDIO_LENSES[model][4:]]
    if model == "OPENCV" and not any(distortion):
        return Lens("PINHOLE", int(values["w"]), int(values["h"]), tuple(pinhole))
    return Lens(model, int(values["w"]), int(values["h"]), (*pinhole, *distortion))


def read_nerfstudio(path: Path) -> Reconstruction:
    lens_ids: dict[Lens, int] = {}
    photos = {}
    try:
        scene = json.loads(path.read_text())
        to_original_world = np.linalg.inv(
            [*scene.get("applied_transform", np.eye(4)[:3].tolist()), [0, 0, 0, 1]]
        )
        for photo_id, frame in enumerate(scene["frames"], start=1):
            camera_to_world = to_original_world @ frame["transform_matrix"]
            rotation = (camera_to_world @ FLIP_Y_AND_Z)[:3, :3].T
            if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-3):
                raise ValueError(frame["file_path"])
            photos[photo_id] = Photo(
                name=frame["file_path"],
                lens=lens_ids.setdefault(
                    nerfstudio_lens(scene | frame), len(lens_ids) + 1
                ),
                rotation=quaternion_of(rotation),
                translation=tuple((-rotation @ camera_to_world[:3, 3]).tolist()),
                features=np.zeros(0, FEATURE),
            )
        lenses = {lens_id: lens for lens, lens_id in lens_ids.items()}
        reconstruction = Reconstruction(
            lenses, photos, np.zeros(0, POINT), np.zeros(0, SIGHTING)
        )
        refuse_impossible_cameras(reconstruction)
    except (
        OSError,
        AttributeError,
        LookupError,
        TypeError,
        ValueError,
        OverflowError,
        RecursionError,
    ) as error:
        raise CameraFileError(
            f"{path.name} is not a complete Nerfstudio camera file. It needs "
            "w, h, fl_x, fl_y, cx, cy and frames that each have a file_path and "
            "a transform_matrix without scaling."
        ) from error
    return reconstruction


def nerfstudio_intrinsics(lens: Lens) -> tuple[str, dict[str, float]]:
    model = "OPENCV"
    match lens.model, lens.parameters:
        case "SIMPLE_PINHOLE", (focal, *centre):
            values = (focal, focal, *centre)
        case "PINHOLE", values:
            pass
        case "SIMPLE_RADIAL" | "RADIAL", (focal, centre_x, centre_y, *radial):
            values = (focal, focal, centre_x, centre_y, *radial)
        case ("OPENCV" | "OPENCV_FISHEYE") as model, values:
            pass
        case _:
            raise CameraFileError(f"Nerfstudio does not know the lens {lens.model}.")
    names = NERFSTUDIO_LENSES[model]
    return model, {"w": lens.width, "h": lens.height} | dict(
        zip(names, (*values, *[0.0] * (len(names) - len(values))), strict=True)
    )


def write_nerfstudio(path: Path, reconstruction: Reconstruction) -> None:
    models = set()
    frames = []
    for photo in reconstruction.photos.values():
        model, intrinsics = nerfstudio_intrinsics(reconstruction.lenses[photo.lens])
        models.add(model)
        camera_to_world = np.eye(4)
        camera_to_world[:3, :3] = rotation_matrix(photo.rotation).T
        camera_to_world[:3, 3] = -camera_to_world[:3, :3] @ photo.translation
        frames.append(
            {
                "file_path": photo.name,
                **intrinsics,
                "transform_matrix": (camera_to_world @ FLIP_Y_AND_Z).tolist(),
            }
        )
    if len(models) > 1:
        raise CameraFileError(
            "Nerfstudio cannot mix fisheye photos with others in one file."
        )
    scene = {"camera_model": next(iter(models), "OPENCV"), "frames": frames}
    path.write_text(json.dumps(scene, indent=1) + "\n")
