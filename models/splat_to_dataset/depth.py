import math
from dataclasses import dataclass

import torch

from shared.camera_picker.space import sorted_axes
from shared.drawing import CardSplats, draw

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

    photo: torch.Tensor
    solid: torch.Tensor
    expected: torch.Tensor
    median: torch.Tensor
    first: torch.Tensor
    normals: torch.Tensor
    one_surface: torch.Tensor
    normals_agree: torch.Tensor


def in_view(
    points: torch.Tensor, sizes: torch.Tensor, lens: torch.Tensor, size: tuple[int, int]
) -> torch.Tensor:
    slopes = torch.tensor(size, device=lens.device) / 2 / lens.diagonal()[:2]
    reach = 3 * sizes.amax(1, keepdim=True) * (1 + slopes**2).sqrt()
    inside = (points[:, :2].abs() < slopes * points[:, 2:] + reach).all(1)
    return (inside & (points[:, 2] > NEAR)).nonzero()[:, 0]


def bins_of(depths: torch.Tensor) -> torch.Tensor:
    """Bins that all have the same ratio of far to near."""
    logs = depths.log()
    sample = logs[:: len(logs) // 2**20 + 1]
    near, far = sample.quantile(torch.tensor([0.001, 0.999], device=logs.device))
    return ((logs - near) / (far - near) * BINS).long().clamp(0, BINS - 1)


def depth_normals(depth: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
    height, width = depth.shape
    down, across = torch.meshgrid(
        (torch.arange(height, device=depth.device) + 0.5 - lens[1, 2]) / lens[1, 1],
        (torch.arange(width, device=depth.device) + 0.5 - lens[0, 2]) / lens[0, 0],
        indexing="ij",
    )
    points = torch.stack([across, down, torch.ones_like(down)], -1) * depth[..., None]
    down_step, across_step = torch.gradient(points, dim=(0, 1))
    normals = torch.linalg.cross(down_step, across_step)
    return torch.nn.functional.normalize(normals, dim=-1)


def look_through(
    splats: CardSplats, pose: torch.Tensor, lens: torch.Tensor, size: tuple[int, int]
) -> Layers:
    photo = draw(splats, pose[None], lens[None], *size)
    points = splats.positions @ pose[:3, :3].T + pose[:3, 3]
    rows = in_view(points, splats.sizes, lens, size)
    seen, points = splats[rows], points[rows]
    bins = bins_of(points[:, 2])[:, None]
    values = torch.zeros((len(rows), 2 * BINS + 3), device=pose.device)
    values.scatter_(1, bins, 1.0)
    values.scatter_(1, bins + BINS, points[:, 2:])
    normals = sorted_axes(seen)[0][:, 2] @ pose[:3, :3].T
    facing = -(normals * points).sum(1, keepdim=True).sign()
    values[:, 2 * BINS :] = normals * facing
    drawn = draw(seen, pose[None], lens[None], *size, values).colours[0]
    weights, sums, normals = drawn.split([BINS, BINS, 3], -1)
    depths = sums / weights.clamp(min=1e-6)
    summed = weights.cumsum(-1)

    def depth_at(share: float) -> torch.Tensor:
        before = (summed < share * summed[..., -1:]).sum(-1, keepdim=True)
        return depths.gather(-1, before.clamp(max=BINS - 1))[..., 0]

    first, median, expected = depth_at(FIRST), depth_at(HALF), photo.depth[0]
    solid = photo.opacity[0] > SOLID_FROM
    normals = torch.nn.functional.normalize(normals, dim=-1)
    return Layers(
        photo=photo.colours[0].clamp(0, 1),
        solid=solid,
        expected=expected,
        median=median,
        first=first,
        normals=normals,
        one_surface=solid
        & ((first - median).abs() < SAME_DEPTH * median)
        & ((expected - median).abs() < SAME_DEPTH * median),
        normals_agree=(normals * depth_normals(median, lens)).sum(-1) > SAME_DIRECTION,
    )
