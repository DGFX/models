from dataclasses import replace

from torch import Tensor

from models.compressor.drawings import DRAWING
from shared.cameras import Camera
from shared.renderer import SplatTensors, blend, seen_colours, world_to_camera


def pick(splats: SplatTensors, rows: slice | Tensor) -> SplatTensors:
    return replace(
        splats,
        positions=splats.positions[rows],
        sizes=splats.sizes[rows],
        rotations=splats.rotations[rows],
        opacities=splats.opacities[rows],
        harmonics=splats.harmonics[rows],
    )


def colour_and_cover(splats: SplatTensors, camera: Camera) -> Tensor:
    colours = seen_colours(splats, world_to_camera(splats, camera))
    return blend(splats, camera, colours, DRAWING)


def coverage(splats: SplatTensors, camera: Camera) -> Tensor:
    return blend(splats, camera, splats.positions, DRAWING)[..., -1]
