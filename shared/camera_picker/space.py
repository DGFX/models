"""The place as a grid of cells: where it is empty and where there is a surface."""

import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy import ndimage

from shared.drawing import CardSplats

SPACE_CELLS = 2**24
BLOCKED_FROM = 0.15
SOLID_FROM = 0.7
LOOSE_SHARE = 0.001
SAMPLES_PER_CELL = 4
MOST_SAMPLES = 4096
SAMPLES_AT_ONCE = 2**22
FIXED_POINT = 2**16
GOLDEN_ANGLE = math.pi * (3 - math.sqrt(5))


@dataclass(frozen=True)
class Grid:
    corner: torch.Tensor
    cell: float
    shape: tuple[int, int, int]

    def cells_of(self, points: torch.Tensor) -> torch.Tensor:
        """The number of the cell of each point, or -1 outside of the grid."""
        limits = torch.tensor(self.shape, device=points.device)
        cells = ((points - self.corner) / self.cell).floor().long()
        inside = ((cells >= 0) & (cells < limits)).all(-1)
        numbers = (cells[..., 0] * limits[1] + cells[..., 1]) * limits[2]
        return torch.where(inside, numbers + cells[..., 2], -1)

    def centres_of(self, cells: torch.Tensor) -> torch.Tensor:
        steps = torch.stack(torch.unravel_index(cells, self.shape), -1)
        return self.corner + (steps + 0.5) * self.cell


@dataclass(frozen=True)
class Space:
    """`open` marks the free cells that have a surface within reach."""

    grid: Grid
    blocked: torch.Tensor
    open: torch.Tensor

    def is_free(self, points: torch.Tensor) -> torch.Tensor:
        """Outside of the grid nothing stands in the way."""
        cells = self.grid.cells_of(points)
        return (cells < 0) | ~self.blocked.flatten()[cells]

    def can_see(
        self, eyes: torch.Tensor, target: torch.Tensor, reach: float
    ) -> torch.Tensor:
        """Whether nothing stands between each eye and the ball around the target."""
        steps = torch.linspace(0, 1, 2 * max(self.grid.shape), device=eyes.device)
        towards = target - eyes
        share = (1 - reach / towards.norm(dim=1, keepdim=True)).clamp(min=0)
        points = eyes[:, None] + towards[:, None] * (share * steps)[..., None]
        return self.is_free(points).all(1)


@dataclass(frozen=True)
class Surface:
    grid: Grid
    solid: torch.Tensor
    worth: torch.Tensor

    def cells_at(self, points: torch.Tensor) -> torch.Tensor:
        """The number of the surface cell of each point, or -1 where there is none."""
        cells = self.grid.cells_of(points)
        return torch.where((cells >= 0) & self.solid.flatten()[cells], cells, -1)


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


def usable_rows(splats: CardSplats) -> torch.Tensor:
    """The splats without broken numbers that are not fully see-through."""
    values = torch.cat(
        [splats.positions, splats.rotations, splats.sizes, splats.opacities[:, None]], 1
    )
    usable = values.isfinite().all(1) & (splats.opacities > 1 / 255)
    return usable.nonzero()[:, 0]


def grid_of(low: torch.Tensor, high: torch.Tensor, cell: float, most: int) -> Grid:
    """Covers the box with cells of one size, larger ones when it would be too many."""
    cell = max(cell, ((high - low).prod().item() / most) ** (1 / 3))
    x, y, z = ((high - low) / cell).ceil().long().clamp(min=1).tolist()
    return Grid(low, cell, (x, y, z))


def fill(
    splats: CardSplats, grid: Grid, worth: torch.Tensor | None = None
) -> torch.Tensor:
    """How often a ray through a cell is stopped, summed over the splats in it."""
    axes, sizes = sorted_axes(splats)
    areas = 2 * math.pi * sizes[:, 0] * sizes[:, 1] / grid.cell**2
    counts = (areas * SAMPLES_PER_CELL).ceil().clamp(1, MOST_SAMPLES).long()
    masses = splats.opacities * areas / counts
    if worth is not None:
        masses = masses * worth
    masses = (masses * FIXED_POINT).round().long()
    filled = torch.zeros(math.prod(grid.shape), dtype=torch.long, device="cuda")
    ends = counts.cumsum(0)
    parts = torch.arange(0, int(ends[-1]) + SAMPLES_AT_ONCE, SAMPLES_AT_ONCE)
    borders = torch.searchsorted(ends, parts.to(ends.device), right=True).tolist()
    for first, last in zip(borders, [*borders[1:], len(splats)], strict=True):
        if first == last:
            continue
        rows = torch.arange(first, last, device="cuda")
        rows = rows.repeat_interleave(counts[first:last])
        before = ends[first] - counts[first]
        places = torch.arange(len(rows), device="cuda")
        places = places - (ends[rows] - counts[rows] - before)
        radius = (-2 * torch.log1p(-(places + 0.5) / counts[rows])).sqrt()
        angle = places * GOLDEN_ANGLE
        points = (
            splats.positions[rows]
            + axes[rows, 0] * (sizes[rows, 0] * radius * angle.cos())[:, None]
            + axes[rows, 1] * (sizes[rows, 1] * radius * angle.sin())[:, None]
        )
        cells = grid.cells_of(points)
        inside = cells >= 0
        filled.index_add_(0, cells[inside], masses[rows[inside]])
    return (filled / FIXED_POINT).reshape(grid.shape)


def without_loose_groups(solid: torch.Tensor) -> torch.Tensor:
    groups, count = ndimage.label(solid.cpu().numpy(), np.ones((3, 3, 3)))
    sizes = np.bincount(groups.ravel(), minlength=count + 1)
    sizes[0] = 0
    kept = sizes >= max(LOOSE_SHARE * sizes.sum(), 1)
    return torch.from_numpy(kept[groups]).to(solid.device)


def grown(cells: torch.Tensor, steps: int) -> torch.Tensor:
    """The marked cells and all that lie at most this many steps next to them."""
    marks = cells[None, None].float()
    for axis in range(3):
        window = [2 * steps + 1 if axis == other else 1 for other in range(3)]
        margin = [steps if axis == other else 0 for other in range(3)]
        marks = torch.nn.functional.max_pool3d(marks, window, 1, margin)
    return marks[0, 0] > 0


def space_of(
    splats: CardSplats, low: torch.Tensor, high: torch.Tensor, reach: float
) -> Space:
    grid = grid_of(low, high, 0, SPACE_CELLS)
    filled = fill(splats, grid)
    blocked = filled >= BLOCKED_FROM
    solid = without_loose_groups(filled >= SOLID_FROM)
    return Space(grid, blocked, grown(solid, math.ceil(reach / grid.cell)) & ~blocked)


def surface_of(
    splats: CardSplats, grid: Grid, worth: torch.Tensor | None = None
) -> Surface:
    filled = fill(splats, grid)
    solid = without_loose_groups(filled >= SOLID_FROM)
    if worth is None:
        return Surface(grid, solid, torch.ones_like(filled))
    return Surface(grid, solid, fill(splats, grid, worth) / filled.clamp(min=1e-6))
