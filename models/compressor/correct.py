from dataclasses import dataclass, replace

import torch
from torch import Tensor
from torch.nn.functional import conv2d

from models.compressor.sog import Packed, Rounding, fit_levels
from models.compressor.tensors import colour_and_cover
from shared.cameras import Camera
from shared.renderer import SplatTensors

RATES = {
    "positions": 0.015,
    "log_sizes": 5e-3,
    "rotations": 1.5e-3,
    "logits": 0.03,
    "base": 2.5e-3,
    "palette": 5e-4,
}


@dataclass(frozen=True)
class Targets:
    cameras: list[Camera]
    pictures: Tensor


@torch.no_grad()
def draw_targets(splats: SplatTensors, cameras: list[Camera]) -> Targets:
    pictures = [
        (colour_and_cover(splats, camera).clamp(0, 1) * 255).round().byte()
        for camera in cameras
    ]
    return Targets(cameras, torch.stack(pictures))


def over(picture: Tensor, background: Tensor) -> Tensor:
    colour, cover = picture.split([3, 1], dim=-1)
    return colour + (1 - cover) * background


def similarity(ours: Tensor, theirs: Tensor) -> Tensor:
    offsets = torch.arange(-5, 6, dtype=ours.dtype, device=ours.device)
    window = torch.exp(-(offsets**2) / (2 * 1.5**2))
    window = (window / window.sum()).expand(15, 1, 1, -1)
    ours, theirs = ours.permute(2, 0, 1), theirs.permute(2, 0, 1)
    layers = torch.cat([ours, theirs, ours**2, theirs**2, ours * theirs])[None]
    across = conv2d(layers, window, padding=(0, 5), groups=15)
    blurred = conv2d(across, window.transpose(2, 3), padding=(5, 0), groups=15)
    our_mean, their_mean, our_square, their_square, product = blurred[0].split(3)
    our_spread = our_square - our_mean**2
    their_spread = their_square - their_mean**2
    shared_spread = product - our_mean * their_mean
    return (
        (2 * our_mean * their_mean + 0.01**2)
        * (2 * shared_spread + 0.03**2)
        / (
            (our_mean**2 + their_mean**2 + 0.01**2)
            * (our_spread + their_spread + 0.03**2)
        )
    ).mean()


def correct(
    packed: Packed,
    targets: Targets,
    steps: int,
    *,
    is_rounding: bool = True,
    is_palette_tuned: bool = True,
) -> tuple[Packed, Rounding]:
    device = packed.positions.device
    random = torch.Generator(device).manual_seed(0)
    unit = packed.log_sizes.mean(1, keepdim=True).exp()
    start = {
        "positions": packed.positions,
        "log_sizes": packed.log_sizes,
        "rotations": packed.rotations,
        "logits": packed.opacities.clamp(0.002, 0.998).logit()[:, None],
        "base": packed.base,
        "palette": packed.palette,
    }
    moves = {
        name: torch.zeros_like(values, requires_grad=True)
        for name, values in start.items()
        if is_palette_tuned or name != "palette"
    }

    def current() -> Packed:
        now = {
            name: start[name] + (unit * move if name == "positions" else move)
            for name, move in moves.items()
        }
        opacities = now.pop("logits").sigmoid()[:, 0]
        return replace(packed, opacities=opacities, **now)

    optimiser = torch.optim.Adam(
        [{"params": [move], "lr": RATES[name]} for name, move in moves.items()],
        eps=1e-15,
        fused=True,
    )
    schedule = torch.optim.lr_scheduler.ExponentialLR(optimiser, 0.1 ** (1 / steps))
    count = len(targets.cameras)
    order = [
        torch.randperm(count, generator=random, device=device)
        for _ in range(0, steps, count)
    ]
    views = torch.cat(order)[:steps].tolist()
    rounding = Rounding.fitted_to(packed)
    for step, view in enumerate(views):
        if step % 100 == 0:
            levels = fit_levels(current().palette.detach())
            rounding = replace(rounding, palette_levels=levels)
        background = torch.rand(3, generator=random, device=device)
        target = over(targets.pictures[view] / 255, background)
        ours = current()
        if is_rounding:
            ours = rounding.straight_through(ours)
        drawn = colour_and_cover(ours.splats(), targets.cameras[view])
        picture = over(drawn, background)
        loss = 0.8 * (picture - target).abs().mean()
        loss = loss + 0.2 * (1 - similarity(picture, target))
        loss.backward()
        optimiser.step()
        optimiser.zero_grad(set_to_none=True)
        schedule.step()
    with torch.no_grad():
        return current(), rounding
