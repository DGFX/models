import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy import ndimage

from shared.drawing import CardSplats

GRID_CELLS = 2**24
SURFACE_CELL = 2
EMPTY_BELOW = 0.15
SOLID_FROM = 0.7
LOOSE_SHARE = 0.001
SAMPLES_PER_CELL = 4
MOST_SAMPLES = 4096
SAMPLES_AT_ONCE = 2**22
FIXED_POINT = 2**16
GOLDEN_ANGLE = math.pi * (3 - math.sqrt(5))


@dataclass(frozen=True)
class Space:
    corner: torch.Tensor
    cell: float
    fullness: torch.Tensor
    surface: torch.Tensor

    @property
    def surface_cell(self) -> float:
        return self.cell * SURFACE_CELL

    def surface_cells(self, points: torch.Tensor) -> torch.Tensor:
        """The number of the surface cell of each point, or -1 where there is none."""
        shape = torch.tensor(self.surface.shape, device=points.device)
        cells = ((points - self.corner) / self.surface_cell).floor().long()
        inside = ((cells >= 0) & (cells < shape)).all(-1)
        cells = cells.clamp(min=0).minimum(shape - 1)
        flat = (cells[..., 0] * shape[1] + cells[..., 1]) * shape[2] + cells[..., 2]
        return torch.where(inside & self.surface.flatten()[flat], flat, -1)

    def surface_points(self) -> torch.Tensor:
        return self.corner + (self.surface.nonzero() + 0.5) * self.surface_cell


def turn_matrices(rotations: torch.Tensor) -> torch.Tensor:
    w, x, y, z = rotations.unbind(-1)
    rows = [
        1 - 2 * (y * y + z * z),
        2 * (x * y - w * z),
        2 * (x * z + w * y),
        2 * (x * y + w * z),
        1 - 2 * (x * x + z * z),
        2 * (y * z - w * x),
        2 * (x * z - w * y),
        2 * (y * z + w * x),
        1 - 2 * (x * x + y * y),
    ]
    return torch.stack(rows, -1).unflatten(-1, (3, 3))


def sorted_axes(splats: CardSplats) -> tuple[torch.Tensor, torch.Tensor]:
    """The three axes of each splat as rows and their sizes, the longest first."""
    sizes, order = splats.sizes.sort(dim=-1, descending=True)
    axes = turn_matrices(splats.rotations).transpose(1, 2)
    return axes.gather(1, order[..., None].expand(-1, -1, 3)), sizes


def drop_broken(splats: CardSplats) -> CardSplats:
    values = torch.cat(
        [splats.positions, splats.rotations, splats.sizes, splats.opacities[:, None]], 1
    )
    return splats[
        (values.isfinite().all(1) & (splats.opacities > 1 / 255)).nonzero()[:, 0]
    ]


def fill(
    splats: CardSplats, corner: torch.Tensor, cell: float, shape: tuple[int, int, int]
) -> torch.Tensor:
    """How often a ray through a cell is stopped, summed over the splats in it."""
    axes, sizes = sorted_axes(splats)
    areas = 2 * math.pi * sizes[:, 0] * sizes[:, 1]
    counts = (areas / cell**2 * SAMPLES_PER_CELL).ceil().clamp(1, MOST_SAMPLES).long()
    masses = splats.opacities * areas / cell**2 / counts
    limits = torch.tensor(shape, device=corner.device)
    grid = torch.zeros(math.prod(shape), dtype=torch.long, device=corner.device)
    ends = counts.cumsum(0)
    parts = torch.arange(0, int(ends[-1]) + SAMPLES_AT_ONCE, SAMPLES_AT_ONCE)
    borders = torch.searchsorted(ends, parts.to(ends.device), right=True).tolist()
    for first, last in zip(borders, [*borders[1:], len(splats)], strict=True):
        if first == last:
            continue
        rows = torch.arange(first, last, device=corner.device)
        rows = rows.repeat_interleave(counts[first:last])
        before = ends[first] - counts[first]
        places = torch.arange(len(rows), device=corner.device)
        places = places - (ends[rows] - counts[rows] - before)
        radius = (-2 * torch.log1p(-(places + 0.5) / counts[rows])).sqrt()
        angle = places * GOLDEN_ANGLE
        points = (
            splats.positions[rows]
            + axes[rows, 0] * (sizes[rows, 0] * radius * angle.cos())[:, None]
            + axes[rows, 1] * (sizes[rows, 1] * radius * angle.sin())[:, None]
        )
        cells = ((points - corner) / cell).floor().long()
        inside = ((cells >= 0) & (cells < limits)).all(1)
        cells, rows = cells[inside], rows[inside]
        flat = (cells[:, 0] * shape[1] + cells[:, 1]) * shape[2] + cells[:, 2]
        grid.index_add_(0, flat, (masses[rows] * FIXED_POINT).round().long())
    return (grid / FIXED_POINT).reshape(shape)


def without_loose_groups(solid: torch.Tensor) -> torch.Tensor:
    groups, count = ndimage.label(solid.cpu().numpy(), np.ones((3, 3, 3)))
    sizes = np.bincount(groups.ravel(), minlength=count + 1)
    sizes[0] = 0
    kept = sizes >= max(LOOSE_SHARE * sizes.sum(), 1)
    return torch.from_numpy(kept[groups]).to(solid.device)
