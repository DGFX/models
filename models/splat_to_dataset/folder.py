"""Writes the cameras and everything they see as a folder that others can train on."""

import json
import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from models.splat_to_dataset.depth import Layers, look_through
from models.splat_to_dataset.points import DepthView, StartPoints, points_from_depth
from shared.camera_picker.picker import Picked
from shared.cameras import (
    Camera,
    Lens,
    Photo,
    Reconstruction,
    quaternion_of,
    write_colmap,
    write_nerfstudio,
)
from shared.drawing import CardSplats, camera_tensors, draw, to_card
from shared.splats import Splat

START_POINTS = 100_000
NERFSTUDIO_DEPTH_UNIT = 1e-3
MOST_STEPS = 2**16 - 1
QUICK_LOOK = 256
PICTURES = ("images", "depths", "depths_expected", "normals", "masks")
TRAIN_COMMAND = (
    "ns-train splatfacto --data . nerfstudio-data --orientation-method none "
    "--center-method none --auto-scale-poses False --depth-unit-scale-factor {unit:g}"
)
EXPLANATION = {
    "depths": "Median depth along the viewing axis in 16 bits, times the unit. "
    "0 where a pixel shows more than one surface or nothing.",
    "depths_expected": "The mean depth, 0 where the picture shows nothing solid.",
    "normals": "Camera axes, x right, y up, z towards the viewer, as (n + 1) / 2. "
    "Black where the depth and the splats disagree.",
    "masks": "White where the picture shows something solid.",
}


def depth_unit(splats: CardSplats, cameras: Sequence[Camera]) -> float:
    """Nerfstudio's own unit if it reaches far enough and is fine enough."""
    depths = []
    for camera in cameras:
        shrink = QUICK_LOOK / max(camera.width, camera.height)
        small = camera.resized(
            round(camera.width * shrink), round(camera.height * shrink)
        )
        drawing = draw(splats, *camera_tensors([small]), small.width, small.height)
        depths.append(drawing.depth[drawing.opacity > 0.5])
    sample = torch.cat(depths)
    sample = sample[:: len(sample) // 2**20 + 1]
    if len(sample) == 0:
        return NERFSTUDIO_DEPTH_UNIT
    usual, farthest = sample.quantile(sample.new_tensor([0.5, 0.999])).tolist()
    if farthest < MOST_STEPS * NERFSTUDIO_DEPTH_UNIT and usual > 0.5:
        return NERFSTUDIO_DEPTH_UNIT
    return 10.0 ** math.ceil(math.log10(farthest / MOST_STEPS))


def depth_picture(depth: torch.Tensor, valid: torch.Tensor, unit: float) -> np.ndarray:
    steps = (depth / unit).round()
    steps = torch.where(valid & (steps <= MOST_STEPS), steps, 0)
    return steps.cpu().numpy().astype(np.uint16)


def colour_picture(values: torch.Tensor) -> np.ndarray:
    return (values * 255).round().byte().cpu().numpy()[..., ::-1]


def pictures(layers: Layers, unit: float) -> dict[str, np.ndarray]:
    flip = torch.tensor([1, -1, -1], device=layers.normals.device)
    normals = (layers.normals * flip + 1) / 2
    normals = normals * (layers.one_surface & layers.normals_agree)[..., None]
    return {
        "images": colour_picture(layers.photo),
        "depths": depth_picture(layers.median, layers.one_surface, unit),
        "depths_expected": depth_picture(layers.expected, layers.solid, unit),
        "normals": colour_picture(normals),
        "masks": layers.solid.byte().mul(255).cpu().numpy(),
    }


def write_picture(path: Path, picture: np.ndarray) -> None:
    if not cv2.imwrite(str(path), picture):
        raise OSError(f"{path} could not be written.")


def write_points(path: Path, points: np.ndarray) -> None:
    table = np.zeros(
        len(points),
        [(axis, "<f4") for axis in "xyz"]
        + [(colour, "u1") for colour in ("red", "green", "blue")],
    )
    for number, axis in enumerate("xyz"):
        table[axis] = points["position"][:, number]
    for number, colour in enumerate(("red", "green", "blue")):
        table[colour] = points["colour"][:, number]
    kinds = {"<f4": "float", "|u1": "uchar"}
    lines = [f"property {kinds[kind]} {name}" for name, kind in table.dtype.descr]
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(table)}"]
    text = "\n".join([*header, *lines, "end_header", ""])
    path.write_bytes(text.encode() + table.tobytes())


def as_reconstruction(cameras: Sequence[Camera], start: StartPoints) -> Reconstruction:
    lenses: dict[Lens, int] = {}
    photos = {}
    for number, (camera, features) in enumerate(
        zip(cameras, start.features, strict=True), 1
    ):
        lens = Lens(
            "PINHOLE", camera.width, camera.height, (*camera.focal, *camera.centre)
        )
        photos[number] = Photo(
            camera.name,
            lenses.setdefault(lens, len(lenses) + 1),
            quaternion_of(camera.world_to_camera[:3, :3]),
            tuple(camera.world_to_camera[:3, 3].tolist()),
            features,
        )
    return Reconstruction(
        {number: lens for lens, number in lenses.items()},
        photos,
        start.points,
        start.sightings,
    )


def add_pictures_to_transforms(path: Path) -> None:
    scene = json.loads(path.read_text())
    for frame in scene["frames"]:
        name = frame["file_path"]
        frame["file_path"] = f"images/{name}"
        frame["depth_file_path"] = f"depths/{name}"
        frame["mask_path"] = f"masks/{name}"
    scene["ply_file_path"] = "points.ply"
    scene["orientation_override"] = "none"
    path.write_text(json.dumps(scene, indent=1) + "\n")


def report_of(picked: Picked, unit: float, safe: float, points: int) -> dict[str, Any]:
    return {
        "photos": len(picked.cameras),
        "up": picked.up.tolist(),
        "up_certainty": picked.up_certainty,
        "scale": "unknown",
        "surface_covered": picked.surface.round(4).tolist(),
        "directions_covered": picked.directions.round(4).tolist(),
        "depth_unit": unit,
        "share_of_pixels_with_safe_depth": round(safe, 4),
        "start_points": points,
        "warnings": list(picked.warnings),
        "pictures": EXPLANATION,
        "nerfstudio": TRAIN_COMMAND.format(unit=unit),
    }


def write_folder(folder: Path, splat: Splat, picked: Picked, seed: int = 0) -> None:
    splats = to_card(splat)
    unit = depth_unit(splats, picked.cameras)
    for name in PICTURES:
        (folder / name).mkdir(parents=True, exist_ok=True)
    views, written = [], []
    with ThreadPoolExecutor() as pool:
        for camera in picked.cameras:
            poses, lenses = camera_tensors([camera])
            size = camera.width, camera.height
            layers = look_through(splats, poses[0], lenses[0], size)
            for name, picture in pictures(layers, unit).items():
                path = folder / name / camera.name
                written.append(pool.submit(write_picture, path, picture))
            safe_depth = torch.where(layers.one_surface, layers.median, 0)
            photo = (layers.photo * 255).round().byte()
            views.append(DepthView(poses[0], lenses[0], safe_depth, photo))
        for picture in written:
            picture.result()
    generator = torch.Generator().manual_seed(seed)
    start = points_from_depth(views, START_POINTS, generator)
    reconstruction = as_reconstruction(picked.cameras, start)
    write_colmap(folder / "sparse" / "0", reconstruction)
    write_points(folder / "points.ply", start.points)
    write_nerfstudio(folder / "transforms.json", reconstruction)
    add_pictures_to_transforms(folder / "transforms.json")
    safe = np.mean([(view.depth > 0).float().mean().item() for view in views])
    report = report_of(picked, unit, float(safe), len(start.points))
    (folder / "report.json").write_text(json.dumps(report, indent=1) + "\n")
