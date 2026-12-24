from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from gsplat import rasterization

from shared.cameras import Camera
from shared.splats import POSITION, ROTATION, SIZE, Splat

COMPILED_CHANNELS = (0, 3, 4, 8, 16, 24, 32)


@dataclass(frozen=True)
class CardSplats:
    positions: torch.Tensor
    rotations: torch.Tensor
    sizes: torch.Tensor
    opacities: torch.Tensor
    harmonics: torch.Tensor

    def __len__(self) -> int:
        return len(self.positions)

    def __getitem__(self, rows: torch.Tensor) -> "CardSplats":
        return CardSplats(
            self.positions[rows],
            self.rotations[rows],
            self.sizes[rows],
            self.opacities[rows],
            self.harmonics[rows],
        )


@dataclass(frozen=True)
class Drawing:
    colours: torch.Tensor
    depth: torch.Tensor
    opacity: torch.Tensor


def to_card(splat: Splat) -> CardSplats:
    def tensor(values: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(values)).float().cuda()

    return CardSplats(
        tensor(splat.columns(POSITION)),
        torch.nn.functional.normalize(tensor(splat.columns(ROTATION)), dim=-1),
        tensor(splat.columns(SIZE)).exp(),
        tensor(splat.opacities()),
        tensor(splat.harmonics()),
    )


def camera_tensors(cameras: Sequence[Camera]) -> tuple[torch.Tensor, torch.Tensor]:
    poses = np.stack([camera.world_to_camera for camera in cameras])
    lenses = np.zeros((len(cameras), 3, 3))
    for lens, camera in zip(lenses, cameras, strict=True):
        lens[0, 0], lens[1, 1] = camera.focal
        lens[0, 2], lens[1, 2] = camera.centre
        lens[2, 2] = 1
    return (
        torch.from_numpy(poses).float().cuda(),
        torch.from_numpy(lenses).float().cuda(),
    )


def padded(values: torch.Tensor) -> torch.Tensor:
    """gsplat is compiled for these numbers of channels only, the depth is one more."""
    rest = (values.shape[1] + 1) % COMPILED_CHANNELS[-1]
    spare = next(count for count in COMPILED_CHANNELS if count >= rest) - rest
    return torch.nn.functional.pad(values, (0, spare))


@torch.no_grad()
def draw(
    splats: CardSplats,
    poses: torch.Tensor,
    lenses: torch.Tensor,
    width: int,
    height: int,
    values: torch.Tensor | None = None,
) -> Drawing:
    bands = round(splats.harmonics.shape[1] ** 0.5) - 1
    picture, opacity, _ = rasterization(
        splats.positions,
        splats.rotations,
        splats.sizes,
        splats.opacities,
        splats.harmonics if values is None else padded(values),
        poses,
        lenses,
        width,
        height,
        sh_degree=bands if values is None else None,
        render_mode="RGB+ED",
        rasterize_mode="classic",
    )
    count = 3 if values is None else values.shape[1]
    return Drawing(picture[..., :count], picture[..., -1], opacity[..., 0])
