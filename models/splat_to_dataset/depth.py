import math
from dataclasses import dataclass

import torch

from shared.cameras import Camera
from shared.renderer import SplatTensors, render

BINS = 64
NEAR = 0.01
FIRST = 0.1
HALF = 0.5
SOLID_FROM = 0.5
SAME_DEPTH = 0.05
SAME_DIRECTION = math.cos(math.radians(30))


@dataclass(frozen=True)
class Layers:
    """What one camera sees. Depth is measured along the viewing axis.

    `first` and `median` are the depths at which a tenth and half of the light is
    stopped. Where these two and the mean agree, the pixel shows one surface.
    """

    drawing: str
    photo: torch.Tensor
    solid: torch.Tensor
    expected: torch.Tensor
    median: torch.Tensor
    first: torch.Tensor
    normals: torch.Tensor
    one_surface: torch.Tensor
    normals_agree: torch.Tensor


def in_view(points: torch.Tensor, sizes: torch.Tensor, camera: Camera) -> torch.Tensor:
    focal = points.new_tensor(camera.focal)
    slopes = points.new_tensor([camera.width, camera.height]) / 2 / focal
    reach = 3 * sizes.amax(1, keepdim=True) * (1 + slopes**2).sqrt()
    inside = (points[:, :2].abs() < slopes * points[:, 2:] + reach).all(1)
    return (inside & (points[:, 2] > NEAR)).nonzero()[:, 0]


def bins_of(depths: torch.Tensor) -> torch.Tensor:
    """Bins that all have the same ratio of far to near."""
    logs = depths.log()
    sample = logs[:: len(logs) // 2**20 + 1]
    near, far = sample.quantile(logs.new_tensor([0.001, 0.999]))
    return ((logs - near) / (far - near) * BINS).long().clamp(0, BINS - 1)


def depth_normals(depth: torch.Tensor, camera: Camera) -> torch.Tensor:
    across, down = (
        (torch.arange(count, device=depth.device) + 0.5 - middle) / focal
        for count, middle, focal in zip(
            depth.shape[::-1], camera.centre, camera.focal, strict=True
        )
    )
    down, across = torch.meshgrid(down, across, indexing="ij")
    points = torch.stack([across, down, torch.ones_like(down)], -1) * depth[..., None]
    down_step, across_step = torch.gradient(points, dim=(0, 1))
    normals = torch.linalg.cross(down_step, across_step)
    return torch.nn.functional.normalize(normals, dim=-1)


def look_through(splats: SplatTensors, camera: Camera) -> Layers:
    view = render(splats, camera)
    pose = splats.positions.new_tensor(camera.world_to_camera)
    points = splats.positions @ pose[:3, :3].T + pose[:3, 3]
    rows = in_view(points, splats.sizes, camera)
    depth = points[rows, 2:]
    bins = bins_of(depth)
    layers = depth.new_zeros((len(rows), 2 * BINS))
    layers.scatter_(1, bins, 1.0)
    layers.scatter_(1, bins + BINS, depth)
    layers = render(splats.pick(rows), camera, features=layers).features
    weights, sums = layers.split(BINS, -1)
    depths = sums / weights.clamp(min=1e-6)
    summed = weights.cumsum(-1)

    def depth_at(share: float) -> torch.Tensor:
        before = (summed < share * summed[..., -1:]).sum(-1, keepdim=True)
        return depths.gather(-1, before.clamp(max=BINS - 1))[..., 0]

    first, median, expected = depth_at(FIRST), depth_at(HALF), view.depth
    solid = view.alpha > SOLID_FROM
    normals = view.normals @ pose[:3, :3].T
    return Layers(
        drawing=view.drawing,
        photo=view.colour.clamp(max=1),
        solid=solid,
        expected=expected,
        median=median,
        first=first,
        normals=normals,
        one_surface=solid
        & ((first - median).abs() < SAME_DEPTH * median)
        & ((expected - median).abs() < SAME_DEPTH * median),
        normals_agree=(normals * depth_normals(median, camera)).sum(-1)
        > SAME_DIRECTION,
    )
