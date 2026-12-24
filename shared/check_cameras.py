import json
import shutil
import struct
import tempfile
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from shared.cameras import (
    CameraFileError,
    Lens,
    Photo,
    Reconstruction,
    pinhole_cameras,
    quaternion_of,
    read_colmap,
    read_nerfstudio,
    rotation_matrix,
    write_colmap,
    write_nerfstudio,
)
from shared.checks import Checks

POSTER = (
    "https://huggingface.co/datasets/nerfstudioteam/datasets/resolve/"
    "461701c17e83c3f4d2481db32315aa7df703d2f8/poster/"
)
ROOM = (
    "https://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15.s3.amazonaws.com/"
    "EyefulTower/lounge_room/colmap/"
)
COLMAP_FILES = ("cameras.bin", "images.bin", "points3D.bin")


def download(folder: Path) -> None:
    sources = {
        "poster/transforms.json": f"{POSTER}transforms.json",
        **{
            f"poster/{name}": f"{POSTER}colmap/sparse/0/{name}" for name in COLMAP_FILES
        },
        **{f"room/{name}": f"{ROOM}sparse/0/{name}" for name in COLMAP_FILES},
    }
    for name in ("poster", "room"):
        (folder / name).mkdir()

    def fetch(name: str) -> None:
        with (
            urllib.request.urlopen(sources[name], timeout=60) as response,
            (folder / name).open("wb") as file,
        ):
            shutil.copyfileobj(response, file)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, sources))


def same_files(first: Path, second: Path) -> bool:
    return all(
        (first / name).read_bytes() == (second / name).read_bytes()
        for name in COLMAP_FILES
    )


def check_colmap_files(checks: Checks, folder: Path, name: str) -> None:
    original = read_colmap(folder / name)
    write_colmap(folder / f"{name}-binary", original)
    checks.expect(
        same_files(folder / name, folder / f"{name}-binary"),
        f"COLMAP's binary files of {name} ({len(original.photos)} photos, "
        f"{len(original.points)} points) keep every byte when read and written",
    )


def check_text_files(checks: Checks, folder: Path) -> None:
    write_colmap(folder / "text", read_colmap(folder / "poster"), as_text=True)
    write_colmap(folder / "back", read_colmap(folder / "text"))
    checks.expect(
        same_files(folder / "poster", folder / "back"),
        "the files of poster keep every byte on the way through COLMAP's text format",
    )


def largest_difference(first: Reconstruction, second: Reconstruction) -> float:
    others = {Path(photo.name).name: photo for photo in second.photos.values()}
    differences = []
    for photo in first.photos.values():
        other = others[Path(photo.name).name]
        differences += [
            rotation_matrix(photo.rotation) - rotation_matrix(other.rotation),
            np.subtract(photo.translation, other.translation),
        ]
    return max(np.abs(difference).max() for difference in differences)


def check_nerfstudio_files(checks: Checks, folder: Path) -> None:
    colmap = read_colmap(folder / "poster")
    nerfstudio = read_nerfstudio(folder / "poster" / "transforms.json")
    lens = colmap.lenses[1]
    difference = largest_difference(nerfstudio, colmap)
    checks.expect(
        difference < 1e-5 and nerfstudio.lenses[1].parameters == lens.parameters,
        f"Nerfstudio's own file of poster gives the {len(nerfstudio.photos)} cameras "
        f"of the COLMAP files it was made from, off by at most {difference:.0e}",
    )
    write_nerfstudio(folder / "ours.json", colmap)
    difference = largest_difference(read_nerfstudio(folder / "ours.json"), colmap)
    checks.expect(
        difference < 1e-12,
        f"poster written as Nerfstudio and read again is off by {difference:.0e}",
    )

    frame = {"file_path": "a.png", "transform_matrix": np.eye(4).tolist()}
    scene = {name: 100 for name in ("fl_x", "fl_y", "cx", "cy", "w", "h")}
    (folder / "one.json").write_text(json.dumps({**scene, "frames": [frame]}))
    camera = pinhole_cameras(read_nerfstudio(folder / "one.json"))["a.png"]
    above_and_ahead = camera.world_to_camera @ [0, 1, -5, 1]
    checks.expect(
        above_and_ahead.tolist() == [0, -1, 5, 1],
        "Nerfstudio's identity camera looks along -z with y up: a point 5 ahead and "
        "1 above lies at z 5 and y -1 in our camera",
    )


def check_rotations(checks: Checks) -> None:
    quaternions = np.random.default_rng(3).normal(size=(2000, 4))
    quaternions[:4] = np.eye(4)
    quaternions /= np.linalg.norm(quaternions, axis=1, keepdims=True)
    again = [quaternion_of(rotation_matrix(tuple(row))) for row in quaternions]
    difference = np.abs(np.abs((quaternions * again).sum(axis=1)) - 1).max()
    checks.expect(
        difference < 1e-12 and np.allclose(rotation_matrix((1, 0, 0, 1))[1], [1, 0, 0]),
        "2,000 rotations survive matrix and quaternion, half turns included, "
        "and a quarter turn about z sends x to y",
    )


def bent_by_lens(lens: Lens, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    focal_x, focal_y, centre_x, centre_y, k1, k2, p1, p2 = lens.parameters
    square = x * x + y * y
    stretch = 1 + k1 * square + k2 * square**2
    bent_x = x * stretch + 2 * p1 * x * y + p2 * (square + 2 * x * x)
    bent_y = y * stretch + 2 * p2 * x * y + p1 * (square + 2 * y * y)
    return np.stack([focal_x * bent_x + centre_x, focal_y * bent_y + centre_y], axis=1)


def mean_distance(
    scene: Reconstruction, project: Callable[[Photo, np.ndarray], np.ndarray]
) -> float:
    position_of = dict(
        zip(scene.points["id"].tolist(), scene.points["position"], strict=True)
    )
    distances = []
    for photo in scene.photos.values():
        seen = photo.features[photo.features["point"] >= 0]
        points = np.array([position_of[point] for point in seen["point"].tolist()])
        found = np.stack([seen["x"], seen["y"]], axis=1)
        distances.append(np.linalg.norm(project(photo, points) - found, axis=1))
    return float(np.concatenate(distances).mean())


def check_projection(checks: Checks, folder: Path) -> None:
    poster = read_colmap(folder / "poster")

    def through_opencv_lens(photo: Photo, points: np.ndarray) -> np.ndarray:
        in_camera = points @ rotation_matrix(photo.rotation).T + photo.translation
        x, y = (in_camera[:, :2] / in_camera[:, 2:]).T
        return bent_by_lens(poster.lenses[photo.lens], x, y)

    stated = np.average(poster.points["error"], weights=poster.points["sightings"])
    ours = mean_distance(poster, through_opencv_lens)
    checks.expect(
        abs(ours - stated) < 0.01,
        f"the points of poster fall {ours:.4f} pixels from where COLMAP saw them, "
        f"and COLMAP itself states {stated:.4f}",
    )

    room = read_colmap(folder / "room")
    cameras = pinhole_cameras(room)

    def through_our_camera(photo: Photo, points: np.ndarray) -> np.ndarray:
        camera = cameras[photo.name]
        in_camera = points @ camera.world_to_camera[:3, :3].T
        in_camera += camera.world_to_camera[:3, 3]
        return in_camera[:, :2] / in_camera[:, 2:] * camera.focal + camera.centre

    ours = mean_distance(room, through_our_camera)
    checks.expect(
        ours < 1,
        f"the points of room fall {ours:.4f} pixels from where COLMAP saw them "
        f"({room.points['sightings'].sum():,} sightings) through our pinhole cameras",
    )


def check_broken_files(checks: Checks, folder: Path) -> None:
    whole = {name: (folder / "poster" / name).read_bytes() for name in COLMAP_FILES}
    huge = struct.pack("<Q", 2**63)
    broken: dict[str, dict[str, bytes]] = {
        "no files": {},
        "photos cut off": {**whole, "images.bin": whole["images.bin"][:-99]},
        "points cut off": {**whole, "points3D.bin": whole["points3D.bin"][:-99]},
        "10^19 points": {**whole, "points3D.bin": huge + whole["points3D.bin"][8:]},
        "unknown lens": {**whole, "cameras.bin": struct.pack("<QiiQQ", 1, 1, 99, 5, 5)},
        "no lenses": {**whole, "cameras.bin": struct.pack("<Q", 0)},
        "text with words": {
            name.replace(".bin", ".txt"): b"one two three" for name in COLMAP_FILES
        },
    }
    texts = {
        "a list": "[1]",
        "nested 100,000 times": "[" * 100_000,
        "no lens": '{"frames": [{"file_path": "a", "transform_matrix": []}]}',
        "endless width": '{"fl_x": 1, "fl_y": 1, "cx": 1, "cy": 1, "w": Infinity, '
        '"h": 1, "frames": [{}]}',
    }

    def sentence_of(read: Callable[[], Reconstruction]) -> str:
        try:
            read()
        except CameraFileError as error:
            return str(error)
        return "NOT REFUSED"

    for name, files in broken.items():
        case = folder / name / "scene"
        case.mkdir(parents=True)
        for file_name, data in files.items():
            (case / file_name).write_bytes(data)
        sentence = sentence_of(lambda case=case: read_colmap(case))
        checks.expect(not sentence.startswith("NOT"), f"COLMAP, {name}: {sentence}")
    for name, text in texts.items():
        file = folder / name / "transforms.json"
        file.parent.mkdir()
        file.write_text(text)
        sentence = sentence_of(lambda file=file: read_nerfstudio(file))
        checks.expect(not sentence.startswith("NOT"), f"Nerfstudio, {name}: {sentence}")


def check_distorted_lens(checks: Checks, folder: Path) -> None:
    poster = read_colmap(folder / "poster")
    try:
        pinhole_cameras(poster)
        sentence = "NOT REFUSED"
    except CameraFileError as error:
        sentence = str(error)
    checks.expect("undistorter" in sentence, f"poster itself: {sentence}")


def check_all() -> Checks:
    checks = Checks()
    with tempfile.TemporaryDirectory(prefix="check-cameras-") as name:
        folder = Path(name)
        download(folder)
        check_rotations(checks)
        for scene in ("poster", "room"):
            check_colmap_files(checks, folder, scene)
        check_text_files(checks, folder)
        check_nerfstudio_files(checks, folder)
        check_projection(checks, folder)
        check_distorted_lens(checks, folder)
        check_broken_files(checks, folder)
    return checks


def main() -> None:
    check_all().finish()
