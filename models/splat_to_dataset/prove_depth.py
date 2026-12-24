"""Measures the depth and the normals of our folder on splats that we built ourselves."""

import modal
import numpy as np

from models.splat_to_dataset.known_shapes import (
    Ball,
    Shape,
    Sheet,
    depths_of,
    shape_at,
    splat_of,
)
from shared.cameras import Camera
from shared.checks import Checks
from shared.gpu_image import gpu_image
from shared.modal_jobs import Job, paid, run_job

SIZE = (1024, 768)
FOCAL = 900
EDGE = 0.03
MID_AIR = 0.05
GREY, RED, GREEN, BLUE = (
    (0.6, 0.6, 0.6),
    (0.8, 0.2, 0.2),
    (0.2, 0.7, 0.2),
    (0.2, 0.3, 0.8),
)
WALL = Sheet((0, 0, 5), (4, 0, 0), (0, 3, 0), GREY, spacing=0.02)
FLOOR = Sheet((0, 1.2, 5), (3, 0, 0), (0, 0, 3), GREEN, spacing=0.05)
SCENES: dict[str, tuple[Shape, ...]] = {
    "three planes one behind the other": (
        Sheet((-0.6, 0, 2), (0.4, 0, 0), (0, 0.6, 0), RED),
        Sheet((0, 0, 3), (0.8, 0, 0), (0, 1, 0), GREEN),
        WALL,
    ),
    "glass that stops 30% in front of a wall": (
        Sheet((0, 0, 2), (0.6, 0, 0), (0, 0.6, 0), BLUE, covers=0.3),
        WALL,
    ),
    "glass that stops 70% in front of a wall": (
        Sheet((0, 0, 2), (0.6, 0, 0), (0, 0.6, 0), BLUE, covers=0.7),
        WALL,
    ),
    "a sphere in front of a wall": (Ball((0, 0, 3), 0.8, RED), WALL),
    "a thin fence in front of a wall": (
        *(
            Sheet((x, 0, 2), (0.02, 0, 0), (0, 0.8, 0), RED)
            for x in np.arange(-0.9, 1, 0.2).tolist()
        ),
        Sheet((0, 0, 3), (3, 0, 0), (0, 2, 0), GREY),
    ),
    "a floor of large splats": (FLOOR, WALL),
}

app = modal.App()
image = gpu_image.add_local_python_source("shared", "models")

with image.imports():
    import torch

    from models.splat_to_dataset.depth import FIRST, HALF, look_through
    from shared.renderer import to_tensors


def rays_of(camera: Camera) -> np.ndarray:
    down, across = np.indices((camera.height, camera.width)) + 0.5
    places = np.stack([across, down], -1)
    rays = (places - camera.centre) / camera.focal
    return np.concatenate([rays, np.ones((*rays.shape[:2], 1))], -1)


def degrees_off(
    shapes: tuple[Shape, ...], rays: np.ndarray, numbers: np.ndarray, ours: np.ndarray
) -> np.ndarray:
    depth = np.take_along_axis(depths_of(shapes, rays), numbers, -1)
    truth = np.stack([shape.normals(rays * depth) for shape in shapes], -2)
    truth = np.take_along_axis(truth, numbers[..., None], -2)[..., 0, :]
    truth = truth * -np.sign((truth * rays).sum(-1, keepdims=True))
    return np.degrees(np.arccos((truth * ours).sum(-1).clip(-1, 1)))


def measure_scene(shapes: tuple[Shape, ...]) -> dict[str, float]:
    middle = (SIZE[0] / 2, SIZE[1] / 2)
    camera = Camera("", *SIZE, (FOCAL, FOCAL), middle, np.eye(4))
    with torch.no_grad():
        layers = look_through(to_tensors(splat_of(shapes)), camera)
    rays = rays_of(camera)
    truth, wider, narrower = (
        depths_of(shapes, rays, grown) for grown in (0, EDGE, -EDGE)
    )
    clear = (np.isfinite(wider) == np.isfinite(narrower)).all(-1)
    clear &= np.isfinite(truth).any(-1)
    solid, kept = layers.solid.cpu().numpy(), layers.one_surface.cpu().numpy()
    result = {
        "away from edges": clear.mean(),
        "kept": (kept & solid).sum() / solid.sum(),
    }
    for name, share in (("first", FIRST), ("median", HALF), ("expected", HALF)):
        depth = getattr(layers, name).cpu().numpy()
        right = np.take_along_axis(truth, shape_at(shapes, truth, share), -1)[..., 0]
        errors = np.abs(depth[clear] / right[clear] - 1)
        result[f"{name} error"] = np.quantile(errors, 0.99)
        nearest = np.abs(depth[..., None] / wider - 1).min(-1)
        result[f"{name} in mid-air"] = (nearest[solid] > MID_AIR).mean()
        if name == "median":
            result["kept in mid-air"] = (nearest[kept] > MID_AIR).mean()
    halfway = shape_at(shapes, truth, HALF)
    off = degrees_off(shapes, rays, halfway, layers.normals.cpu().numpy())
    result["normals"] = np.quantile(off[clear & kept], 0.99)
    return {name: float(value) for name, value in result.items()}


@app.function(image=image)
@paid
def measure() -> dict[str, dict[str, float]]:
    return {name: measure_scene(shapes) for name, shapes in SCENES.items()}


def main() -> None:
    job = Job(
        name="prove-depth",
        work="splat to dataset",
        note="measures our depth on splats whose depth is known exactly",
        gpu="T4",
        expected_minutes=1,
        max_minutes=5,
    )
    [results] = run_job(job, measure, [()])
    columns = list(next(iter(results.values())))
    print(" | ".join(["scene", *columns]))
    for scene, result in results.items():
        cells = [f"{result[column]:.2%}" for column in columns[:-1]]
        print(" | ".join([scene, *cells, f"{result['normals']:.1f} degrees"]))
    checks = Checks()
    for scene, result in results.items():
        for name in ("first", "median"):
            checks.expect(
                result[f"{name} error"] < 0.05,
                f"{scene}: the {name} depth is right for 99% of the pixels",
            )
        checks.expect(
            result["kept in mid-air"] < 0.005,
            f"{scene}: the depth that we keep lies on a surface",
        )
    checks.finish()


if __name__ == "__main__":
    main()
