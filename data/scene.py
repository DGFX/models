"""Writes and reads the files of a scene, see docs/training-scenes.md."""

import struct
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

LONGEST_SIDE = 1024
JPEG_OPTIONS = (
    cv2.IMWRITE_JPEG_QUALITY,
    95,
    cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
    cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444,
)
DEPTH_OPTIONS = (
    cv2.IMWRITE_TIFF_COMPRESSION,
    cv2.IMWRITE_TIFF_COMPRESSION_ADOBE_DEFLATE,
    cv2.IMWRITE_TIFF_PREDICTOR,
    cv2.IMWRITE_TIFF_PREDICTOR_FLOATINGPOINT,
)
COLMAP_SIMPLE_PINHOLE = 0
COLMAP_PINHOLE = 1


@dataclass(frozen=True)
class Lens:
    """A pinhole in pixels. The corner of the first pixel is 0, 0, as in COLMAP."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float


@dataclass(frozen=True)
class Camera:
    """`world_to_camera` is 3 x 4 or 4 x 4, with x right, y down and z forward."""

    lens: Lens
    world_to_camera: NDArray[np.floating]


@dataclass(frozen=True, kw_only=True)
class SceneFacts:
    """What a source says about a scene, in the words of docs/training-scenes.md."""

    url: str
    revision: str
    licence: str
    credit: str
    kind: (
        Literal["object", "room", "building", "street", "nature", "single photo"] | None
    ) = None
    units: Literal["metres", "unknown"] = "unknown"
    up: tuple[float, float, float] | None = None
    defects: Sequence[str] = ()
    notes: Sequence[str] = ()
    mask_white: Literal["object", "keep"] | None = None
    roles: Mapping[str, Literal["train", "val", "unknown"]] = field(
        default_factory=dict
    )
    captions: Sequence[str] = ()
    scores: Mapping[str, float] = field(default_factory=dict)
    camera_check: Mapping[str, float] | None = None


def encode(extension: str, pixels: NDArray, options: Sequence[int] = ()) -> bytes:
    encoded, content = cv2.imencode(extension, pixels, options)
    if not encoded:
        raise ValueError(f"cannot write {pixels.dtype} {pixels.shape} as {extension}")
    return content.tobytes()


def decode_photo(name: str, content: bytes) -> NDArray:
    pixels = cv2.imdecode(
        np.frombuffer(content, np.uint8),
        cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
    )
    if pixels is None:
        raise ValueError(f"{name} is not a picture")
    return pixels


def spread(photos: Collection[str], count: int) -> list[str]:
    """Returns at most `count` photos, evenly spread over their names in order."""
    ordered = sorted(photos)
    picks = np.linspace(0, len(ordered) - 1, min(count, len(ordered)))
    return [ordered[pick] for pick in picks.round().astype(int)]


class SceneWriter:
    """Many threads can write photos of the same scene at the same time."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.cameras: dict[str, Camera] = {}

    def _write(self, path: str, content: bytes) -> None:
        (self.folder / path).parent.mkdir(parents=True, exist_ok=True)
        (self.folder / path).write_bytes(content)

    def write_photo(
        self,
        name: str,
        photo: bytes | NDArray[np.uint8],
        *,
        camera: Camera | None = None,
        mask: NDArray[np.bool] | None = None,
        depth: NDArray[np.float32] | None = None,
    ) -> None:
        """Writes one photo with everything that belongs to it.

        `photo` is the content of a picture file, or pixels as blue, green, red.
        `camera` belongs to the photo as given, before it is made smaller.
        `mask` is true where it is white. `depth` is 0 where it has no value.
        """
        if not name.endswith(".jpg"):
            raise ValueError(f"{name}: the name of a photo ends with .jpg")
        pixels = decode_photo(name, photo) if isinstance(photo, bytes) else photo
        height, width = pixels.shape[:2]
        if camera and (camera.lens.width, camera.lens.height) != (width, height):
            raise ValueError(f"{name}: {width} x {height} px, but {camera.lens}")

        shrink = LONGEST_SIDE / max(width, height)
        if shrink < 1:
            size = round(width * shrink), round(height * shrink)
            pixels = cv2.resize(pixels, size, interpolation=cv2.INTER_AREA)
        if (
            shrink >= 1
            and isinstance(photo, bytes)
            and photo.startswith(b"\xff\xd8\xff")
        ):
            content = photo
        else:
            content = encode(".jpg", pixels, JPEG_OPTIONS)
        self._write(f"images/{name}", content)

        new_height, new_width = pixels.shape[:2]
        if camera:
            x_scale = new_width / width
            y_scale = new_height / height
            lens = replace(
                camera.lens,
                width=new_width,
                height=new_height,
                fx=camera.lens.fx * x_scale,
                fy=camera.lens.fy * y_scale,
                cx=camera.lens.cx * x_scale,
                cy=camera.lens.cy * y_scale,
            )
            self.cameras[name] = replace(camera, lens=lens)
        if mask is not None:
            white = cv2.resize(
                mask.astype(np.uint8) * 255,
                (new_width, new_height),
                interpolation=cv2.INTER_NEAREST,
            )
            self._write(f"masks/{name}.png", encode(".png", white))
        if depth is not None:
            if not np.all(np.isfinite(depth) & (depth >= 0)):
                raise ValueError(f"{name}: depth below 0 or not a number")
            self._write(
                f"depth/{name}.tif",
                encode(".tif", depth.astype(np.float32), DEPTH_OPTIONS),
            )

    def write_points(
        self, positions: NDArray[np.floating], colours: NDArray[np.uint8]
    ) -> None:
        """`colours` are red, green, blue."""
        write_ply(
            self.folder / "points.ply",
            {
                **dict(zip("xyz", positions.T, strict=True)),
                **dict(zip(("red", "green", "blue"), colours.T, strict=True)),
            },
        )

    def write_splat(
        self,
        *,
        positions: NDArray[np.floating],
        sh0: NDArray[np.floating],
        sh_rest: NDArray[np.floating],
        opacities: NDArray[np.floating],
        scales: NDArray[np.floating],
        rotations: NDArray[np.floating],
        is_object: NDArray[np.bool] | None = None,
    ) -> None:
        """All values are as in a trained splat file: opacities before the sigmoid,
        scales as logarithms, rotations with w first, and `sh_rest` with one row per
        splat that holds all values of red, then green, then blue.
        """
        columns = {
            **dict(zip("xyz", positions.T, strict=True)),
            **{f"f_dc_{i}": column for i, column in enumerate(sh0.T)},
            **{f"f_rest_{i}": column for i, column in enumerate(sh_rest.T)},
            "opacity": opacities,
            **{f"scale_{i}": column for i, column in enumerate(scales.T)},
            **{f"rot_{i}": column for i, column in enumerate(rotations.T)},
        }
        if is_object is not None:
            columns["object"] = is_object.astype(np.uint8)
        write_ply(self.folder / "splat.ply", columns)


def write_ply(path: Path, columns: Mapping[str, NDArray]) -> None:
    types = {
        name: "u1" if column.dtype == np.uint8 else "<f4"
        for name, column in columns.items()
    }
    vertices = np.empty(
        len(next(iter(columns.values()))), np.dtype(list(types.items()))
    )
    for name, column in columns.items():
        vertices[name] = column
    properties = [
        f"property {'uchar' if kind == 'u1' else 'float'} {name}"
        for name, kind in types.items()
    ]
    header = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {len(vertices)}",
        *properties,
        "end_header\n",
    ]
    with path.open("wb") as output:
        output.write("\n".join(header).encode())
        output.write(vertices.data)


def count_vertices(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("rb") as ply:
        for line in ply:
            if line.startswith(b"element vertex"):
                return int(line.split()[2])
            if line.startswith(b"end_header"):
                break
    raise ValueError(f"{path} has no vertices")


def write_cameras(folder: Path, cameras: Mapping[str, Camera]) -> None:
    """Writes a binary COLMAP model. `cameras` are by the name of the photo."""
    lens_ids: dict[Lens, int] = {}
    images = []
    for image_id, (name, camera) in enumerate(sorted(cameras.items()), start=1):
        lens_id = lens_ids.setdefault(camera.lens, len(lens_ids) + 1)
        rotation = Rotation.from_matrix(camera.world_to_camera[:3, :3])
        images.append(
            struct.pack(
                "<i7di",
                image_id,
                *rotation.as_quat(canonical=True, scalar_first=True),
                *camera.world_to_camera[:3, 3],
                lens_id,
            )
            + name.encode()
            + b"\0"
            + struct.pack("<Q", 0)
        )
    lenses = [
        struct.pack(
            "<2i2Q4d",
            lens_id,
            COLMAP_PINHOLE,
            lens.width,
            lens.height,
            lens.fx,
            lens.fy,
            lens.cx,
            lens.cy,
        )
        for lens, lens_id in lens_ids.items()
    ]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "cameras.bin").write_bytes(
        struct.pack("<Q", len(lenses)) + b"".join(lenses)
    )
    (folder / "images.bin").write_bytes(
        struct.pack("<Q", len(images)) + b"".join(images)
    )
    (folder / "points3D.bin").write_bytes(struct.pack("<Q", 0))


def read_cameras(folder: Path) -> dict[str, Camera]:
    """Reads a binary COLMAP model without its points."""
    content = (folder / "cameras.bin").read_bytes()
    (lens_count,) = struct.unpack_from("<Q", content)
    position = 8
    lenses = {}
    for _ in range(lens_count):
        lens_id, model, width, height = struct.unpack_from("<2i2Q", content, position)
        position += 24
        if model == COLMAP_PINHOLE:
            fx, fy, cx, cy = struct.unpack_from("<4d", content, position)
            position += 32
        elif model == COLMAP_SIMPLE_PINHOLE:
            fx, cx, cy = struct.unpack_from("<3d", content, position)
            fy = fx
            position += 24
        else:
            raise ValueError(f"{folder}: camera model {model} is not a pinhole")
        lenses[lens_id] = Lens(width, height, fx, fy, cx, cy)

    content = (folder / "images.bin").read_bytes()
    (image_count,) = struct.unpack_from("<Q", content)
    position = 8
    cameras = {}
    for _ in range(image_count):
        _, *pose, lens_id = struct.unpack_from("<i7di", content, position)
        name_end = content.index(b"\0", position + 64)
        name = content[position + 64 : name_end].decode()
        (point_count,) = struct.unpack_from("<Q", content, name_end + 1)
        position = name_end + 9 + point_count * 24
        world_to_camera = np.eye(4)
        rotation = Rotation.from_quat(pose[:4], scalar_first=True)
        world_to_camera[:3, :3] = rotation.as_matrix()
        world_to_camera[:3, 3] = pose[4:]
        cameras[name] = Camera(lenses[lens_id], world_to_camera)
    return cameras
