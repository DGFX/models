import math

import torch
from scipy.spatial import cKDTree
from torch import Tensor
from torch.nn import functional as F

from models.splat_reader.inputs import Splats
from models.splat_reader.labels import (
    DIRECTIONS,
    KINDS,
    KNOWN,
    NORMAL,
    Truth,
    direction_bin,
    surely_good,
)

RING = 60
PLANE_NEIGHBOURS = 64
EDGE_ON = 0.2
ROWS_AT_ONCE = 200_000


def ring_of_cameras(splats: Splats) -> tuple[Tensor, Tensor]:
    solid = splats.position[splats.opacity > 0.5]
    middle = solid.median(0).values
    around = solid - middle
    first, second, up = torch.linalg.eigh(around.T @ around).eigenvectors.flip(1).T
    radius = (around - (around @ up)[:, None] * up).norm(dim=1).median()
    angle = torch.arange(RING, device=up.device) * 2 * math.pi / RING
    ring = angle.cos()[:, None] * first + angle.sin()[:, None] * second
    return middle + radius * ring, up


def plane_normals(position: Tensor) -> Tensor:
    points = position.cpu().numpy()
    _, rows = cKDTree(points).query(points, PLANE_NEIGHBOURS + 1, workers=-1)
    normals = []
    for part in torch.from_numpy(rows).to(position.device).split(ROWS_AT_ONCE):
        around = position[part]
        around = around - around.mean(1, keepdim=True)
        normals.append(torch.linalg.eigh(around.mT @ around).eigenvectors[:, :, 0])
    return torch.cat(normals)


def standard(values: Tensor) -> Tensor:
    return (values - values.mean()) / values.std()


def stand_in_truth(splats: Splats, cameras: Tensor) -> Truth:
    position, count = splats.position, len(splats)
    size = splats.log_size.exp()
    faces = (size.prod(1, keepdim=True) / size).square()
    weights = position.new_zeros(count, DIRECTIONS)
    nearest = position.new_full((count,), torch.inf)
    towards_nearest = torch.zeros_like(position)
    for camera in cameras:
        towards = camera - position
        distance = towards.norm(dim=1).clamp(min=1)
        towards = F.normalize(towards)
        along = (towards * splats.long_axis).sum(1).square()
        across = (towards * splats.short_axis).sum(1).square()
        view = torch.stack([along, (1 - along - across).clamp(min=0), across], 1)
        shadow = (faces * view).sum(1).sqrt()
        weight = splats.opacity * shadow / distance.square()
        weights.scatter_add_(1, direction_bin(towards)[:, None], weight[:, None])
        closer = distance < nearest
        nearest = torch.where(closer, distance, nearest)
        towards_nearest = torch.where(closer[:, None], towards, towards_nearest)
    amount = weights.sum(1)
    normal = plane_normals(position)
    side = (normal * towards_nearest).sum(1)
    volume = splats.log_size.sum(1).exp()
    score = 0.3 * standard(splats.opacity) + 0.7 * standard(volume)
    rank = score.argsort().argsort() / (count - 1)
    amount_seen = (amount / amount.median()).log1p()
    known = torch.ones(count, KNOWN, dtype=torch.bool, device=position.device)
    known[:, : len(KINDS)] = surely_good(splats, amount_seen)[:, None]
    known[:, NORMAL] = side.abs() > EDGE_ON
    return Truth(
        amount_seen,
        nearest.log(),
        weights / amount.clamp(min=1e-30)[:, None],
        rank[:, None].expand(-1, 3).float(),
        torch.where(side[:, None] < 0, -normal, normal),
        torch.zeros(count, len(KINDS), dtype=torch.bool, device=position.device),
        known,
    )
