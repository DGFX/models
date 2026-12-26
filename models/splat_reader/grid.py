from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from spconv.pytorch import SparseConvTensor

type Neighbours = Tensor | SparseConvTensor

LARGEST_CELL = 2**19 - 1


@dataclass(frozen=True)
class Curve:
    window_rows: Tensor
    answer_slots: Tensor


@dataclass(frozen=True)
class Stage:
    cells: Tensor
    crops: Tensor
    parents: Tensor
    neighbours: Neighbours | None
    curves: tuple[Curve, ...]
    filled: Tensor | None


def pack(cells: Tensor, crops: Tensor, reach: int = 1) -> tuple[Tensor, Tensor]:
    sizes = cells.amax(0) + 1 + 2 * reach
    x, y, z = (cells + reach).unbind(1)
    return ((crops * sizes[0] + x) * sizes[1] + y) * sizes[2] + z, sizes


def unpack(keys: Tensor, sizes: Tensor, reach: int = 1) -> tuple[Tensor, Tensor]:
    keys, z = keys // sizes[2], keys % sizes[2]
    keys, y = keys // sizes[1], keys % sizes[1]
    crops, x = keys // sizes[0], keys % sizes[0]
    return torch.stack([x, y, z], 1) - reach, crops


def neighbour_table(cells: Tensor, crops: Tensor, reach: int = 1) -> Tensor:
    keys, sizes = pack(cells, crops, reach)
    count, width = len(keys), 2 * reach + 1
    rows = torch.arange(count, device=keys.device)
    padded = torch.cat([keys, keys.new_full((1,), -1)])
    table = rows.new_full((width**3, count + 1), count, dtype=torch.int32)
    for line in range(width**2 // 2, width**2):
        x, y = line // width - reach, line % width - reach
        wanted = keys + (x * sizes[1] + y) * sizes[2] - reach
        row = torch.searchsorted(keys, wanted)
        for column in range(line * width, (line + 1) * width):
            found = padded[row] == wanted
            neighbour = torch.where(found, row, count)
            table[column, :count] = neighbour
            table[-1 - column, neighbour] = rows.int()
            row, wanted = row + found, wanted + 1
    return table[:, :count].T.contiguous()


def z_code(cells: Tensor) -> Tensor:
    low = torch.arange(1024, device=cells.device)
    spread = torch.zeros_like(low)
    for bit in range(10):
        spread |= (low >> bit & 1) << 3 * bit
    x, y, z = (spread[cells & 1023] | spread[cells >> 10] << 30).unbind(1)
    return x << 2 | y << 1 | z


def hilbert_code(cells: Tensor, bits: int) -> Tensor:
    axes = list(cells.unbind(1))
    for bit in reversed(range(1, bits)):
        lower = (1 << bit) - 1
        for axis in range(3):
            is_set = -(axes[axis] >> bit & 1)
            swapped = (axes[0] ^ axes[axis]) & lower & ~is_set
            axes[axis] = axes[axis] ^ swapped
            axes[0] = axes[0] ^ swapped ^ (is_set & lower)
    code = z_code(torch.stack(axes, 1))
    for shift in (32, 16, 8, 4, 2, 1):
        code = code ^ code >> shift
    return code


def arrange_windows(crops: Tensor, window: int) -> tuple[Tensor, Tensor, Tensor | None]:
    counts = torch.bincount(crops)
    ends = counts.cumsum(0)
    starts = ends - counts
    windows = (counts + window - 1) // window
    first_window = windows.cumsum(0) - windows
    owner = torch.arange(len(counts), device=crops.device).repeat_interleave(windows)
    number = torch.arange(len(owner), device=crops.device) - first_window[owner]
    begin = torch.minimum(number * window, (counts - window).clamp(min=0)[owner])
    ranks = (starts[owner] + begin)[:, None] + torch.arange(window, device=crops.device)
    filled = ranks < ends[owner][:, None]
    place = torch.arange(len(crops), device=crops.device) - starts[crops]
    own = first_window[crops] + place // window
    slots = own * window + place - begin[own]
    ranks = ranks.clamp(max=len(crops) - 1)
    return ranks, slots, None if bool(filled.all()) else filled[:, None, None]


def curves_through(
    cells: Tensor, crops: Tensor, bits: int, window: int
) -> tuple[tuple[Curve, ...], Tensor | None]:
    ranks, slots, filled = arrange_windows(crops, window)
    swapped = cells[:, [1, 0, 2]]
    curves = []
    for code in (
        z_code(cells),
        z_code(swapped),
        hilbert_code(cells, bits),
        hilbert_code(swapped, bits),
    ):
        order = torch.argsort(crops << 3 * bits | code)
        answer_slots = torch.empty_like(slots)
        answer_slots[order] = slots
        curves.append(Curve(order[ranks], answer_slots))
    return tuple(curves), filled


def build_stages(
    cells: Tensor,
    crops: Tensor,
    attends: Sequence[bool],
    window: int,
    find_neighbours: Callable[[Tensor, Tensor], Neighbours] = neighbour_table,
) -> tuple[Stage, ...]:
    cells = cells.clamp(0, LARGEST_CELL)
    largest = int(cells.max())
    stages = []
    for depth, attention in enumerate(attends):
        keys, sizes = pack(cells >> 1 if depth else cells, crops)
        keys, parents = torch.unique(keys, return_inverse=True)
        cells, crops = unpack(keys, sizes)
        neighbours, curves, filled = None, (), None
        if attention:
            bits = ((largest >> depth) + 1).bit_length()
            curves, filled = curves_through(cells, crops, bits, window)
        else:
            neighbours = find_neighbours(cells, crops)
        stages.append(Stage(cells, crops, parents, neighbours, curves, filled))
    return tuple(stages)
