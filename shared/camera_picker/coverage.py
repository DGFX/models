import math
from dataclasses import dataclass

import torch

DIRECTIONS = 64
LOOKS = 64
ROWS_AT_ONCE = 2**19

Choice = tuple[int, int]


@dataclass(frozen=True)
class Sightings:
    """One row for each surface cell that is seen from a place.

    Bit `i` of `looks` is set when look `i` of that place has the cell in its picture.
    """

    place: torch.Tensor
    cell: torch.Tensor
    direction: torch.Tensor
    looks: torch.Tensor


def sphere_directions() -> torch.Tensor:
    steps = torch.arange(DIRECTIONS, device="cuda")
    heights = 1 - 2 * (steps + 0.5) / DIRECTIONS
    radius = (1 - heights**2).sqrt()
    angles = 2 * math.pi * steps * (math.sqrt(5) - 1) / 2
    return torch.stack([radius * angles.cos(), radius * angles.sin(), heights], -1)


def split_looks(looks: torch.Tensor) -> torch.Tensor:
    return (looks[:, None] >> torch.arange(LOOKS, device=looks.device)) & 1


class Coverage:
    """Counts how often each pair of surface cell and direction is seen.

    `gain` holds what every look of every place would add. All sums are whole numbers,
    so the order in which the graphics card adds them does not matter.
    """

    def __init__(
        self, sightings: Sightings, worth_of_cell: torch.Tensor, places: int
    ) -> None:
        rows = sightings.place.argsort(stable=True)
        self.place = sightings.place[rows]
        self.looks = sightings.looks[rows]
        keys = sightings.cell[rows] * DIRECTIONS + sightings.direction[rows]
        pairs, self.pair = keys.unique(return_inverse=True)
        self.cell_of_pair = (pairs // DIRECTIONS).unique(return_inverse=True)[1]
        self.worth = worth_of_cell[pairs // DIRECTIONS].long()
        self.rows_by_pair = self.pair.argsort(stable=True)
        self.pair_ends = self.pair.bincount(minlength=len(pairs)).cumsum(0)
        self.place_ends = [0, *self.place.bincount(minlength=places).cumsum(0).tolist()]
        self.seen = torch.zeros(len(pairs), dtype=torch.long, device=pairs.device)
        self.gain = torch.zeros((places, LOOKS), dtype=torch.long, device=pairs.device)
        self.wanted = 1
        self.count_gain(torch.arange(len(self.pair), device=pairs.device), 1)

    def count_gain(self, rows: torch.Tensor, sign: int) -> None:
        for part in rows.split(ROWS_AT_ONCE):
            worth = self.worth[self.pair[part]] * sign
            self.gain.index_add_(
                0, self.place[part], split_looks(self.looks[part]) * worth[:, None]
            )

    def count_gain_of_pairs(self, pairs: torch.Tensor, sign: int) -> None:
        ends = self.pair_ends[pairs]
        counts = ends - torch.where(pairs > 0, self.pair_ends[pairs - 1], 0)
        shift = (ends - counts.cumsum(0)).repeat_interleave(counts)
        rows = shift + torch.arange(len(shift), device=pairs.device)
        self.count_gain(self.rows_by_pair[rows], sign)

    def pairs_of(self, choice: Choice) -> torch.Tensor:
        place, look = choice
        rows = slice(self.place_ends[place], self.place_ends[place + 1])
        return self.pair[rows][(self.looks[rows] >> look) & 1 == 1]

    def add(self, choice: Choice) -> None:
        pairs = self.pairs_of(choice)
        self.seen[pairs] += 1
        self.count_gain_of_pairs(pairs[self.seen[pairs] == self.wanted], -1)

    def remove(self, choice: Choice) -> None:
        pairs = self.pairs_of(choice)
        self.seen[pairs] -= 1
        self.count_gain_of_pairs(pairs[self.seen[pairs] == self.wanted - 1], 1)

    def want_more(self) -> None:
        """Every pair shall be seen once more than before."""
        self.wanted += 1
        self.gain.zero_()
        missing = self.seen[self.pair] < self.wanted
        self.count_gain(missing.nonzero()[:, 0], 1)
