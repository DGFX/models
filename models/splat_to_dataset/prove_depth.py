"""Measures the depth of our folder on splats whose depth we know exactly."""

import modal
import numpy as np

from models.splat_to_dataset.image import picker_image
from models.splat_to_dataset.known_shapes import Ball, Sheet, splat_of, true_depth
from shared.modal_jobs import Job, paid, run_job

SIZE = (1024, 768)
FIELD_OF_VIEW = 60
EDGE = 0.03
GREY, RED, GREEN, BLUE = (
    (0.6, 0.6, 0.6),
    (0.8, 0.2, 0.2),
    (0.2, 0.7, 0.2),
    (0.2, 0.3, 0.8),
)
WALL = Sheet((0, 0, 5), (4, 0, 0), (0, 3, 0), GREY, spacing=0.02)
SCENES = {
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
    "a slanted floor of large splats": (
        Sheet((0, 0.7, 4), (3, 0, 0), (0, 0.5, 3), GREEN, spacing=0.05),
    ),
}

app = modal.App()

with picker_image.imports():
    import torch

    from models.splat_to_dataset.depth import look_through
    from shared.camera_picker.looks import frame_of
    from shared.drawing import to_card


def rays_of(focal: float) -> np.ndarray:
    down, across = np.indices(SIZE[::-1]) + 0.5
    return np.stack(
        [
            (across - SIZE[0] / 2) / focal,
            (down - SIZE[1] / 2) / focal,
            np.ones_like(down),
        ],
        -1,
    )


@app.function(image=picker_image)
@paid
def measure() -> list[str]:
    frame = frame_of(SIZE, FIELD_OF_VIEW)
    rays = rays_of(frame.focal)
    lines = []
    for name, shapes in SCENES.items():
        layers = look_through(
            to_card(splat_of(shapes)), torch.eye(4, device="cuda"), frame.lens, SIZE
        )
        truth = true_depth(shapes, rays)
        near_edge = np.zeros(truth.shape, bool)
        for grown in (-EDGE, EDGE):
            near_edge |= np.abs(true_depth(shapes, rays, grown) - truth) > EDGE
        safe = layers.one_surface.cpu().numpy()
        for what, chosen in (
            ("away from edges", ~near_edge),
            ("near edges", near_edge),
            ("marked safe", safe),
        ):
            chosen = chosen & np.isfinite(truth)
            for depth_name in ("median", "expected"):
                depth = getattr(layers, depth_name).cpu().numpy()
                errors = np.abs(depth - truth)[chosen] / truth[chosen]
                lines.append(
                    f"{name} | {what} | {depth_name} | {chosen.mean():.1%} | "
                    f"{np.median(errors):.3%} | {np.quantile(errors, 0.99):.2%} | "
                    f"{np.mean(errors > 0.05):.2%}"
                )
    return lines


def main() -> None:
    job = Job(
        name="prove-depth",
        work="splat to dataset",
        note="measures our depth on splats whose depth is known exactly",
        gpu="T4",
        expected_minutes=1,
        max_minutes=5,
    )
    [lines] = run_job(job, measure, [()])
    print("scene | pixels | depth | share | median error | 99% below | over 5% off")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
