import hashlib
import io
import re
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from collections import Counter
from collections.abc import Buffer, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import modal
import numpy as np

from shared.cameras import (
    SIGHTING,
    Lens,
    Photo,
    Reconstruction,
    pinhole_cameras,
    read_colmap,
    write_colmap,
)
from shared.check_cameras import COLMAP_FILES, mean_distance
from shared.checks import Checks
from shared.locked_scenes import SCENE_LIST, read_scene_list, write_scene_list
from shared.modal_jobs import Job, paid, run_job

MAX_FIT_PHOTOS = 500
VOLUME_FOLDER = Path("/test-scenes")

app = modal.App()
volume = modal.Volume.from_name(
    "dgfx-models-test-scenes", create_if_missing=True, version=2
)
image = (
    modal.Image.debian_slim(python_version="3.13")
    .uv_pip_install("numpy==2.5.5", "pillow==13.0.0", "pycolmap==4.2.1")
    .add_local_python_source("shared")
    .add_local_file(SCENE_LIST, "/root/data/test-scenes.json")
)
with image.imports():
    import pycolmap
    from PIL import Image


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


class RemoteFile(io.RawIOBase):
    def __init__(self, url: str, etag: str) -> None:
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=60) as response:
            self.size = int(response.headers["Content-Length"])
            found = response.headers["ETag"].strip('"')
        if found != etag:
            raise ValueError(f"{url} has changed: its ETag is {found}, not {etag}")
        self.url = url
        self.position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.position = offset + (0, self.position, self.size)[whence]
        return self.position

    def readinto(self, buffer: Buffer) -> int:
        view = memoryview(buffer)
        end = min(self.position + len(view), self.size)
        if end <= self.position:
            return 0
        part = {"Range": f"bytes={self.position}-{end - 1}"}
        request = urllib.request.Request(self.url, headers=part)
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.status != 206:
                raise ValueError(f"{self.url} does not send parts of the file")
            content = response.read()
        view[: len(content)] = content
        self.position += len(content)
        return len(content)


class ZipFolder:
    downloads_at_once = 1

    def __init__(self, url: str, etag: str, folder: str) -> None:
        self.archive = zipfile.ZipFile(
            io.BufferedReader(RemoteFile(url, etag), 16 * 1024**2)
        )
        self.folder = folder
        self.files = [
            name.removeprefix(folder)
            for name in self.archive.namelist()
            if name.startswith(folder) and not name.endswith("/")
        ]

    def read(self, name: str) -> bytes:
        return self.archive.read(self.folder + name)


class WebFolder:
    downloads_at_once = 16

    def __init__(self, url: str) -> None:
        self.url = url
        lines = fetch(f"{url}md5sums.txt").decode().splitlines()
        self.md5_of = {name: md5 for md5, name in (line.split() for line in lines)}
        self.files = list(self.md5_of)

    def read(self, name: str) -> bytes:
        content = fetch(self.url + name)
        md5 = hashlib.md5(content).hexdigest()
        if md5 != self.md5_of[name]:
            raise ValueError(f"{self.url}{name} has the MD5 sum {md5}")
        return content


def open_source(name: str, entry: Mapping[str, Any]) -> ZipFolder | WebFolder:
    if "source_etag" in entry:
        folder = f"{name.split('/')[1]}/"
        return ZipFolder(entry["source"], entry["source_etag"], folder)
    return WebFolder(f"{entry['source']}colmap/")


def photos_of(source: ZipFolder | WebFolder, folder: str) -> list[str]:
    return sorted(
        name.removeprefix(f"{folder}/")
        for name in source.files
        if name.startswith(f"{folder}/") and name.lower().endswith(".jpg")
    )


def camera_and_shot(photo: str) -> tuple[str, str]:
    match = re.match(r"(\d+)_([A-Z]+\d+)", photo)
    if match is None:
        raise ValueError(f"{photo} does not name its camera and its shot")
    return match[1], match[2]


def split_photos(
    photos: list[str], held_out_camera: str | None
) -> tuple[list[str], list[str]]:
    if held_out_camera is None:
        held_out = photos[::8]
        return [photo for photo in photos if photo not in held_out], held_out
    held_out = [
        photo for photo in photos if camera_and_shot(photo)[0] == held_out_camera
    ]
    others = sorted(
        (photo for photo in photos if photo not in held_out),
        key=lambda photo: camera_and_shot(photo)[::-1],
    )
    count = min(MAX_FIT_PHOTOS, len(others))
    return sorted(others[i * len(others) // count] for i in range(count)), held_out


def at_photo_size(
    original: Reconstruction, sizes: Mapping[str, tuple[int, int]]
) -> Reconstruction:
    cameras = pinhole_cameras(original)
    lenses: dict[int, Lens] = {}
    photos: dict[int, Photo] = {}
    for photo_id, photo in original.photos.items():
        if photo.name not in sizes:
            continue
        camera = cameras[photo.name].resized(*sizes[photo.name])
        lens = Lens(
            "PINHOLE", camera.width, camera.height, (*camera.focal, *camera.centre)
        )
        if lenses.setdefault(photo.lens, lens) != lens:
            raise ValueError(f"The photos of lens {photo.lens} differ in size")
        features = photo.features.copy()
        features["x"] *= camera.width / cameras[photo.name].width
        features["y"] *= camera.height / cameras[photo.name].height
        photos[photo_id] = replace(photo, features=features)
    if missing := sizes.keys() - {photo.name for photo in photos.values()}:
        raise ValueError(f"No camera for {sorted(missing)[:3]}")
    return replace(original, lenses=lenses, photos=photos)


def without_sightings(scene: Reconstruction) -> Reconstruction:
    seen = np.concatenate([photo.features["point"] for photo in scene.photos.values()])
    points = scene.points[np.isin(scene.points["id"].astype(np.int64), seen)]
    points["sightings"] = 0
    photos = {
        photo_id: replace(photo, features=photo.features[:0])
        for photo_id, photo in scene.photos.items()
    }
    return Reconstruction(scene.lenses, photos, points, np.zeros(0, SIGHTING))


def error_by_colmap(folder: Path) -> float:
    scene = pycolmap.Reconstruction(folder)
    scene.update_point_3d_errors()
    points = scene.points3D.values()
    return float(
        np.average(
            [point.error for point in points],
            weights=[point.track.length() for point in points],
        )
    )


def check_projection(
    checks: Checks, scene: Reconstruction, folder: Path, expected: float | None
) -> None:
    cameras = pinhole_cameras(read_colmap(folder))
    with_points = {
        photo_id: photo
        for photo_id, photo in scene.photos.items()
        if (photo.features["point"] >= 0).any()
    }

    def project(photo: Photo, points: np.ndarray) -> np.ndarray:
        camera = cameras[photo.name]
        in_camera = points @ camera.world_to_camera[:3, :3].T
        in_camera += camera.world_to_camera[:3, 3]
        return in_camera[:, :2] / in_camera[:, 2:] * camera.focal + camera.centre

    distance = mean_distance(replace(scene, photos=with_points), project)
    sentence = (
        f"through the cameras we wrote, the points fall {distance:.4f} pixels from "
        f"where the authors saw them, in the {len(with_points)} of {len(scene.photos)} "
        "photos that see points"
    )
    if expected is None:
        checks.expect(distance < 0.5, sentence)
    else:
        checks.expect(
            abs(distance - expected) < 0.001,
            f"{sentence}, and COLMAP itself gets {expected:.4f}",
        )


@app.function(image=image, volumes={str(VOLUME_FOLDER): volume})
@paid
def copy_scene(name: str, entry: dict[str, Any]) -> dict[str, Any]:
    source = open_source(name, entry)
    fit_photos, held_out_photos = split_photos(
        photos_of(source, entry["photo_folder"]), entry.get("held_out_camera")
    )
    folder = VOLUME_FOLDER / name
    for part in ("images", "sparse"):
        shutil.rmtree(folder / part, ignore_errors=True)
    (folder / "images").mkdir(parents=True)

    def copy_photo(photo: str) -> tuple[tuple[int, int], str]:
        content = source.read(f"{entry['photo_folder']}/{photo}")
        (folder / "images" / photo).write_bytes(content)
        with Image.open(io.BytesIO(content)) as picture:
            return picture.size, hashlib.sha256(content).hexdigest()

    photos = sorted([*fit_photos, *held_out_photos])
    with ThreadPoolExecutor(source.downloads_at_once) as pool:
        copied = dict(zip(photos, pool.map(copy_photo, photos), strict=True))

    with tempfile.TemporaryDirectory() as temporary:
        for file in COLMAP_FILES:
            (Path(temporary) / file).write_bytes(source.read(f"sparse/0/{file}"))
        original = read_colmap(Path(temporary))
        has_all_photos = len(photos) == len(original.photos)
        expected = error_by_colmap(Path(temporary)) if has_all_photos else None
    scene = at_photo_size(
        original, {photo: size for photo, (size, _) in copied.items()}
    )
    slim = without_sightings(scene)
    camera_folder = folder / "sparse" / "0"
    write_colmap(camera_folder, slim)
    volume.commit()

    print(f"{name}: {len(fit_photos)} photos to fit, {len(held_out_photos)} held out")
    checks = Checks()
    if expected is not None:
        lens_id, lens = next(iter(scene.lenses.items()))
        expected *= lens.width / original.lenses[lens_id].width
    check_projection(checks, scene, camera_folder, expected)
    if checks.failed:
        raise ValueError(f"The cameras of {name} are wrong")
    return {
        **entry,
        "photo_sizes": dict(
            Counter(f"{width} x {height}" for (width, height), _ in copied.values())
        ),
        "points": len(slim.points),
        "splats": entry.get("splats", {"splat.ply": None, "reference.ply": None}),
        "cameras": {
            file: hashlib.sha256((camera_folder / file).read_bytes()).hexdigest()
            for file in COLMAP_FILES
        },
        "held_out_photos": {photo: copied[photo][1] for photo in held_out_photos},
        "fit_photos": {photo: copied[photo][1] for photo in fit_photos},
    }


def main() -> None:
    scene_list = read_scene_list()
    scenes = scene_list["scenes"]
    names = sys.argv[1:] or [name for name in scenes if "cameras" not in scenes[name]]
    if not names:
        sys.exit("Every scene is copied. Name a scene to copy it again.")
    job = Job(
        name="copy-test-scenes",
        work="shared base",
        note=f"copies {len(names)} test scenes to their volume",
        expected_minutes=3,
        max_minutes=10,
        containers=min(5, len(names)),
        retries=1,
    )
    changed = []
    copies = run_job(job, copy_scene, [(name, scenes[name]) for name in names])
    for name, copy in zip(names, copies, strict=True):
        if "cameras" in scenes[name] and copy != scenes[name]:
            changed.append(name)
        else:
            scenes[name] = copy
    write_scene_list(scene_list)
    if changed:
        sys.exit(
            f"{', '.join(changed)}: the copy differs from data/test-scenes.json. "
            "The file still holds the old checksums."
        )
