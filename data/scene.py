"""Writes and reads the files of a scene, see docs/training-scenes.md."""

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from numpy.lib.recfunctions import append_fields
from numpy.typing import NDArray

from data.scene_list import Kind
from shared.cameras import (
    FEATURE,
    POINT,
    SIGHTING,
    Camera,
    Lens,
    Photo,
    Reconstruction,
    pinhole_cameras,
    quaternion_of,
    read_colmap,
    write_colmap,
)
from shared.splats import POSITION, Splat, read_ply_header, write_ply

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


@dataclass(frozen=True, kw_only=True)
class SceneFacts:
    """What a source says about a scene, in the words of docs/training-scenes.md."""

    url: str
    revision: str
    licence: str
    credit: str
    kind: Kind | None = None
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


def encode(extension: str, pixels: NDArray, options: Sequence[int] = ()) -> bytes:
    encoded, content = cv2.imencode(extension, pixels, options)
    if not encoded:
        raise ValueError(f"cannot write {pixels.dtype} {pixels.shape} as {extension}")
    return content.tobytes()


def decode_photo(name: str, content: bytes, flags: int = cv2.IMREAD_COLOR) -> NDArray:
    pixels = cv2.imdecode(
        np.frombuffer(content, np.uint8),
        flags | cv2.IMREAD_IGNORE_ORIENTATION,
    )
    if pixels is None:
        raise ValueError(f"{name} is not a picture")
    return pixels


def spread[Name: (str, Path)](photos: Iterable[Name], count: int) -> list[Name]:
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
        `camera` belongs to the photo as given, before it is made smaller. It is
        written with the name of the photo.
        `mask` is true where it is white. `depth` is 0 where it has no value.
        """
        if not name.endswith(".jpg"):
            raise ValueError(f"{name}: the name of a photo ends with .jpg")
        pixels = decode_photo(name, photo) if isinstance(photo, bytes) else photo
        height, width = pixels.shape[:2]
        if camera and (camera.width, camera.height) != (width, height):
            raise ValueError(f"{name}: {width} x {height} px, but {camera}")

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
            fitting = camera.resized(new_width, new_height)
            self.cameras[name] = replace(fitting, name=name)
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
        places = [(name, "<f4") for name in "xyz"]
        channels = [(name, "u1") for name in ("red", "green", "blue")]
        table = np.empty(len(positions), np.dtype(places + channels))
        columns = [*positions.T, *colours.T]
        for (name, _), column in zip(places + channels, columns, strict=True):
            table[name] = column
        write_ply(self.folder / "points.ply", Splat(table))

    def write_splat(
        self, splat: Splat, is_object: NDArray[np.bool] | None = None
    ) -> None:
        if is_object is not None:
            flags = is_object.astype(np.uint8)
            splat = replace(
                splat,
                table=append_fields(splat.table, "object", flags, usemask=False),
            )
        write_ply(self.folder / "splat.ply", splat)


def count_vertices(path: Path) -> int:
    return read_ply_header(path).elements[0].count if path.exists() else 0


def write_cameras(folder: Path, cameras: Iterable[Camera]) -> None:
    """Writes a binary COLMAP model without points, with the photos in order."""
    lens_ids: dict[Lens, int] = {}
    photos = {}
    by_name = sorted(cameras, key=lambda camera: camera.name)
    for photo_id, camera in enumerate(by_name, start=1):
        numbers = (*camera.focal, *camera.centre)
        lens = Lens("PINHOLE", camera.width, camera.height, numbers)
        photos[photo_id] = Photo(
            name=camera.name,
            lens=lens_ids.setdefault(lens, len(lens_ids) + 1),
            rotation=quaternion_of(camera.world_to_camera[:3, :3]),
            translation=tuple(camera.world_to_camera[:3, 3].tolist()),
            features=np.zeros(0, FEATURE),
        )
    lenses = {lens_id: lens for lens, lens_id in lens_ids.items()}
    no_points = np.zeros(0, POINT), np.zeros(0, SIGHTING)
    write_colmap(folder, Reconstruction(lenses, photos, *no_points))


def write_scene(folder: Path, scene: Mapping[str, object]) -> None:
    """The file gets its name when it is complete, so nobody reads half of it."""
    unfinished = folder / "scene.json.new"
    text = json.dumps(scene, indent=2, ensure_ascii=False) + "\n"
    unfinished.write_text(text, "utf-8")
    unfinished.replace(folder / "scene.json")


def is_finished(folder: Path) -> bool:
    return (folder / "scene.json").exists()


def read_scene(folder: Path) -> dict:
    return json.loads((folder / "scene.json").read_bytes())


def read_cameras(folder: Path, model: str = "sparse/0") -> list[Camera]:
    cameras = pinhole_cameras(read_colmap(folder / model))
    return [cameras[photo] for photo in sorted(cameras)]


def read_image(path: Path, flags: int) -> NDArray:
    return decode_photo(str(path), path.read_bytes(), flags)


def read_photo(folder: Path, camera: Camera, flags: int) -> NDArray:
    photo = read_image(folder / "images" / camera.name, flags)
    if photo.shape[:2] != (camera.height, camera.width):
        raise ValueError(
            f"{folder / 'images' / camera.name} has {photo.shape[1]} x {photo.shape[0]}"
            f" pixels, its camera has {camera.width} x {camera.height}"
        )
    return photo


def read_mask(folder: Path, photo: str) -> NDArray | None:
    path = folder / "masks" / f"{photo}.png"
    return read_image(path, cv2.IMREAD_GRAYSCALE) if path.exists() else None


def read_depth(folder: Path, photo: str) -> NDArray | None:
    path = folder / "depth" / f"{photo}.tif"
    return read_image(path, cv2.IMREAD_UNCHANGED) if path.exists() else None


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


def marks_object(folder: Path) -> bool:
    return "object" in read_some_rows(folder / "splat.ply", max_rows=1).names


def read_object_splats(folder: Path) -> NDArray:
    splat = read_opaque_splats(folder)
    return splat.columns(POSITION)[splat.table["object"] == 1]


def read_clouds(folder: Path) -> dict[str, NDArray]:
    clouds = {}
    if (folder / "splat.ply").exists():
        clouds["splat"] = read_opaque_splats(folder).columns(POSITION)
    if (folder / "points.ply").exists():
        points = read_some_rows(folder / "points.ply", max_rows=600_000)
        clouds["points"] = points.columns(POSITION)
    return clouds
