import torch


def between(low: float, high: float) -> float:
    return low + (high - low) * float(torch.rand(()))


def chance(share: float) -> bool:
    return between(0, 1) < share
