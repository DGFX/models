"""The real cameras of a scene, and the cameras that a comparison placed in it."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np

from shared.camera_picker.looks import Frame
from shared.cameras import Camera, pinhole_cameras, read_colmap

MOST_PIXELS = 800


def real_cameras(scene: Path) -> list[Camera]:
    cameras = pinhole_cameras(read_colmap(scene / "sparse" / "0"))
    return [cameras[name] for name in sorted(cameras)]


def true_up(scene: Path) -> np.ndarray:
    return np.array(json.loads((scene / "scene.json").read_text())["up"])


def credit_of(scene: Path) -> str:
    notes = json.loads((scene / "scene.json").read_text())
    return f"{notes['credit']}, {notes['licence']}"


def usual_frame(cameras: Sequence[Camera]) -> Frame:
    """The size and the lens in the middle of all real ones, without its shift."""
    middle = sorted(cameras, key=lambda camera: camera.focal[0] / camera.width)
    camera = middle[len(middle) // 2]
    shrink = MOST_PIXELS / max(camera.width, camera.height)
    small = camera.resized(round(camera.width * shrink), round(camera.height * shrink))
    return Frame(
        small.width, small.height, small.focal, (small.width / 2, small.height / 2)
    )


def with_frame(frame: Frame, poses: Sequence[np.ndarray]) -> list[Camera]:
    return [
        Camera(
            f"{number:04}.png",
            frame.width,
            frame.height,
            frame.focal,
            frame.centre,
            pose,
        )
        for number, pose in enumerate(poses, 1)
    ]


def write_sets(path: Path, frame: Frame, sets: Mapping[str, Sequence[Camera]]) -> None:
    poses = {
        name: [camera.world_to_camera.tolist() for camera in cameras]
        for name, cameras in sets.items()
    }
    path.write_text(json.dumps({"frame": asdict(frame), "sets": poses}))


def read_sets(path: Path) -> tuple[Frame, dict[str, list[Camera]]]:
    saved = json.loads(path.read_text())
    lens = saved["frame"]
    frame = Frame(
        lens["width"], lens["height"], tuple(lens["focal"]), tuple(lens["centre"])
    )
    sets = {
        name: with_frame(frame, [np.array(pose) for pose in poses])
        for name, poses in saved["sets"].items()
    }
    return frame, sets
