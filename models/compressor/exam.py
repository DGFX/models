from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from models.compressor.drawings import BROWSER, CONVERTER
from shared.cameras import Camera, pinhole_cameras, read_colmap
from shared.picture_metrics import PictureMetrics
from shared.renderer import SplatTensors, render_colour

LEAST_SHARE = 0.2
ALIGNED = "left_"

Scores = dict[str, float]


@dataclass(frozen=True)
class Exam:
    cameras: list[Camera]
    renders: dict[str, list[np.ndarray]]
    photos: list[np.ndarray] = field(default_factory=list)
    masks: list[np.ndarray] = field(default_factory=list)


@cache
def metrics() -> PictureMetrics:
    return PictureMetrics("cuda")


@torch.no_grad()
def picture(splats: SplatTensors, camera: Camera, drawing: str) -> np.ndarray:
    colour = render_colour(splats, camera, drawing)
    return (colour.clamp(0, 1) * 255).round().byte().cpu().numpy()


def draw(splats: SplatTensors, cameras: list[Camera], drawing: str) -> list[np.ndarray]:
    return [picture(splats, camera, drawing) for camera in cameras]


def evenly[T](values: list[T], most: int) -> list[T]:
    chosen = np.linspace(0, len(values) - 1, min(most, len(values)))
    return [values[at] for at in chosen.round().astype(int)]


def cameras_of(folder: Path, part: str) -> list[Camera]:
    cameras = pinhole_cameras(read_colmap(folder / "sparse/0"))
    names = (folder / "nvs_split" / f"{part}.txt").read_text().split()
    return [cameras[name] for name in names if name in cameras]


def open_exam(folder: Path, given: SplatTensors, most: int) -> Exam:
    aligned = [
        camera
        for camera in cameras_of(folder, "val")
        if camera.name.startswith(ALIGNED)
    ]
    kept = []
    for camera in evenly(aligned, 2 * most):
        mask = np.asarray(Image.open(folder / "masks" / camera.name).convert("L"))
        if (mask > 127).mean() >= LEAST_SHARE:
            kept.append((camera, mask > 127))
    kept = evenly(kept, most)
    cameras = [camera for camera, _ in kept]
    return Exam(
        cameras,
        {drawing: draw(given, cameras, drawing) for drawing in (BROWSER, CONVERTER)},
        [
            np.asarray(Image.open(folder / "photos" / camera.name).convert("RGB"))
            for camera in cameras
        ],
        [mask for _, mask in kept],
    )


def mean_of(rows: list[Scores]) -> Scores:
    return {name: float(np.mean([row[name] for row in rows])) for name in rows[0]}


def grade(ours: list[np.ndarray], exam: Exam, drawing: str) -> dict[str, Scores]:
    pairs = zip(ours, exam.renders[drawing], strict=True)
    grades = {"renders": mean_of([metrics().compare(*pair) for pair in pairs])}
    if exam.photos:
        triples = zip(ours, exam.photos, exam.masks, strict=True)
        rows = [metrics().compare_inside(*triple) for triple in triples]
        grades["photos"] = mean_of(rows)
    return grades
