"""The greedy choice, the exchange that refines all cameras together, the stop rule."""

import torch

from shared.camera_picker.coverage import Choice, Coverage

MOST_CAMERAS = 600
STOP_STEP = 50
STOP_SHARE = 0.01
MOST_ROUNDS = 4


def greedy(
    coverage: Coverage, allowed: torch.Tensor, count: int | None
) -> list[Choice]:
    """Takes the look that adds the most, again and again, and each look only once.

    Without a count it stops as soon as 50 more cameras would add less than 1%.
    """
    chosen: list[Choice] = []
    covered = [0]
    enough = STOP_SHARE * int(coverage.worth.sum())
    free = allowed.clone()
    while len(chosen) < (count or MOST_CAMERAS):
        choice, gain = coverage.best(free)
        if gain <= 0:
            if count is None or coverage.wanted > int(coverage.seen.max()):
                break
            coverage.want(coverage.wanted + 1)
            continue
        coverage.add(choice)
        free[choice] = False
        chosen.append(choice)
        covered.append(covered[-1] + gain)
        step = covered[-1] - covered[max(len(covered) - 1 - STOP_STEP, 0)]
        if count is None and len(chosen) >= STOP_STEP and step < enough:
            for last in chosen[-STOP_STEP:]:
                coverage.remove(last)
            return chosen[:-STOP_STEP]
    return chosen


def exchange(
    coverage: Coverage, allowed: torch.Tensor, chosen: list[Choice]
) -> list[Choice]:
    """Takes out one camera after the other and puts in the best one for the gap."""
    chosen = list(chosen)
    free = allowed.clone()
    for choice in chosen:
        free[choice] = False
    for _ in range(MOST_ROUNDS):
        moved = False
        for index, old in enumerate(chosen):
            coverage.remove(old)
            new, gain = coverage.best(free)
            if gain > coverage.gain[old]:
                free[old], free[new] = True, False
                chosen[index], moved = new, True
            coverage.add(chosen[index])
        if not moved:
            break
    return chosen
