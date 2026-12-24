import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from shared.cameras import Camera, pinhole_cameras, read_colmap

SCENE_LIST = Path(__file__).parent.parent / "data" / "test-scenes.json"
LOCKED_SOURCES = ("mipnerf360", "360v2", "360extrascenes", "eyefultower")


class LockedSceneError(Exception):
    pass


@dataclass(frozen=True)
class TestScene:
    name: str
    folder: Path
    cameras: dict[str, Camera]
    points: np.ndarray

    @property
    def photos(self) -> Path:
        return self.folder / "images"

    @property
    def splat(self) -> Path:
        return self.folder / "splat.ply"

    @property
    def reference(self) -> Path:
        return self.folder / "reference.ply"


def read_scene_list() -> dict[str, Any]:
    return json.loads(SCENE_LIST.read_text())


def write_scene_list(scene_list: dict[str, Any]) -> None:
    SCENE_LIST.write_text(json.dumps(scene_list, indent=2, ensure_ascii=False) + "\n")


def refuse_test_scenes(*requested: str | Path) -> None:
    def plain(text: str) -> str:
        return re.sub(r"[^a-z0-9]", "", text.lower())

    locked_names = {plain(name.split("/")[1]) for name in read_scene_list()["scenes"]}
    for scene in requested:
        asked = plain(str(scene))
        if asked in locked_names or any(source in asked for source in LOCKED_SOURCES):
            raise LockedSceneError(
                f"{scene} is a locked test scene: no model may be trained on it, "
                "so choose a training scene that data/DATASETS.md allows."
            )


def open_test_scene(
    name: str,
    purpose: Literal["fit", "evaluate", "train"],
    volume_folder: Path = Path("/test-scenes"),
) -> TestScene:
    scenes = read_scene_list()["scenes"]
    if name not in scenes:
        raise LookupError(f"{name} is not a test scene. We have {', '.join(scenes)}.")
    match purpose:
        case "fit":
            photos = scenes[name]["fit_photos"]
        case "evaluate":
            photos = scenes[name]["held_out_photos"]
        case _:
            raise LockedSceneError(
                f"{name} is a locked test scene: it is only there to fit its own "
                f"splat and to evaluate models, not to {purpose} one."
            )
    folder = volume_folder / name
    scene = read_colmap(folder / "sparse" / "0")
    cameras = pinhole_cameras(scene)
    return TestScene(
        name=name,
        folder=folder,
        cameras={photo: cameras[photo] for photo in photos},
        points=scene.points,
    )
