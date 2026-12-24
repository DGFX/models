from dataclasses import replace

import torch
from torch import Tensor

from models.compressor.tensors import coverage, pick
from shared.cameras import Camera
from shared.renderer import SplatTensors


def needed_floaters(
    splats: SplatTensors, is_flagged: Tensor, cameras: list[Camera]
) -> Tensor:
    others = pick(splats, ~is_flagged)
    is_needed = torch.zeros_like(is_flagged)
    for camera in cameras:
        with torch.no_grad():
            is_closed = coverage(splats, camera) >= 0.95
            is_hole = is_closed & (coverage(others, camera) < 0.9)
        if not is_hole.any():
            continue
        opacities = splats.opacities.clone().requires_grad_()
        covered = coverage(replace(splats, opacities=opacities), camera)
        (slope,) = torch.autograd.grad(covered[is_hole].sum(), opacities)
        is_needed |= is_flagged & (slope * splats.opacities > 0.5)
    return is_needed
