import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from models.compressor.palette import cluster

ROW = 64
PROBES = 6
FIRST_SLOPE = -0.15


def colour_error(
    points: Tensor, weights: Tensor, entries: Tensor, labels: Tensor
) -> float:
    squares = (points - entries[labels]).square().sum(1)
    mean = float((weights * squares).sum() / weights.sum())
    return 255 * math.sqrt(mean / 3 / (4 * math.pi))


def smallest_palette(
    points: Tensor, weights: Tensor, target: float, most: int, random: torch.Generator
) -> tuple[Tensor, Tensor]:
    most = min(most, (len(points) - 1) // ROW * ROW)
    count, slope = min(4096, most), FIRST_SLOPE
    failing, passing = (0, 0.0), (0, 0.0)
    tried: list[tuple[int, float]] = []
    found: dict[int, tuple[Tensor, Tensor]] = {}
    while len(tried) < PROBES:
        found[count] = cluster(points, weights, count, random)
        error = colour_error(points, weights, *found[count])
        tried.append((count, error))
        if error <= target:
            passing = tried[-1]
        else:
            failing = tried[-1]
        if failing[0] == most or 0.98 * target <= error <= target:
            break
        if failing[0] and passing[0] and passing[0] <= 1.1 * failing[0]:
            break
        if len(tried) > 1:
            (k, e), (other_k, other_e) = tried[-1], tried[-2]
            slope = min(-0.05, math.log(e / other_e) / math.log(k / other_k))
        guess = count * (0.99 * target / error) ** (1 / slope)
        low = max(1.05 * failing[0], count / 8, ROW)
        high = min(passing[0] / 1.05 or most, count * 32, most)
        count = ROW * math.ceil(min(max(guess, low), high) / ROW)
        if count in (failing[0], passing[0]):
            break
    print(tried)
    return found[passing[0] or tried[-1][0]]


def main() -> None:
    folder, search = Path(sys.argv[1]), json.loads(sys.argv[2])
    points = torch.from_numpy(np.fromfile(folder / "points", "<f4")).cuda()
    points = points.reshape(-1, search["columns"])
    weights = torch.from_numpy(np.fromfile(folder / "weights", "<f4")).cuda()
    random = torch.Generator("cuda").manual_seed(0)
    if search["count"] is None:
        entries, labels = smallest_palette(
            points, weights, search["target"], search["most"], random
        )
    else:
        entries, labels = cluster(
            points, torch.ones_like(weights), search["count"], random
        )
    entries.cpu().numpy().tofile(folder / "entries")
    labels.cpu().numpy().astype("<u4").tofile(folder / "labels")


if __name__ == "__main__":
    main()
