import torch
from torch import Tensor

from models.compressor.drawings import DRAWING
from shared.cameras import Camera
from shared.renderer import (
    SplatTensors,
    render_features,
    seen_colours,
    world_to_camera,
)


def colour_and_cover(splats: SplatTensors, camera: Camera) -> Tensor:
    colours = seen_colours(splats, world_to_camera(splats, camera)).clamp(min=0)
    [colour], [cover] = render_features(splats, [camera], colours, DRAWING)
    return torch.cat([colour, cover[..., None]], dim=-1)


def coverage(splats: SplatTensors, camera: Camera) -> Tensor:
    _, [cover] = render_features(splats, [camera], splats.positions, DRAWING)
    return cover
