from dataclasses import dataclass

import torch

FACE_PIXELS = 128
FACE_TURNS = (
    ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
    ((0, 0, 1), (0, 1, 0), (-1, 0, 0)),
    ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
    ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
    ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    ((0, 1, 0), (1, 0, 0), (0, 0, -1)),
)


@dataclass(frozen=True)
class Rays:
    towards: torch.Tensor
    stretch: torch.Tensor
    solid_angle: torch.Tensor


@dataclass(frozen=True)
class Panoramas:
    distance: torch.Tensor
    opacity: torch.Tensor
    signs: torch.Tensor


def face_turns() -> torch.Tensor:
    return torch.tensor(FACE_TURNS, dtype=torch.float32, device="cuda")


def panorama_rays() -> Rays:
    steps = (torch.arange(FACE_PIXELS, device="cuda") + 0.5) / FACE_PIXELS * 2 - 1
    down, across = torch.meshgrid(steps, steps, indexing="ij")
    in_face = torch.stack([across, down, torch.ones_like(down)], -1).reshape(-1, 3)
    stretch = in_face.norm(dim=-1)
    towards = torch.einsum("fji,pj->fpi", face_turns(), in_face / stretch[:, None])
    return Rays(
        towards.reshape(-1, 3),
        stretch.repeat(6),
        ((2 / FACE_PIXELS) ** 2 / stretch**3).repeat(6),
    )


def face_cameras(places: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    turns = face_turns()
    poses = torch.eye(4, device="cuda").repeat(len(places), 6, 1, 1)
    poses[..., :3, :3] = turns
    poses[..., :3, 3] = -torch.einsum("fij,pj->pfi", turns, places)
    half = FACE_PIXELS / 2
    lens = torch.tensor([[half, 0, half], [0, half, half], [0, 0, 1.0]], device="cuda")
    return poses.reshape(-1, 4, 4), lens.repeat(len(places) * 6, 1, 1)
