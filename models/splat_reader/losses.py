import torch
from torch import Tensor
from torch.nn import functional as F

from models.splat_reader.chance import between
from models.splat_reader.labels import (
    DIRECTIONS,
    IMPORTANCE,
    KINDS,
    NORMAL,
    SEEN,
    Truth,
    sphere_points,
)

HEADS = ("seen", "importance", "broken", "normal")
BLUR = 0.1
SINKHORN_ROUNDS = 20
DIRECTION_ROWS = 50_000
BINS_WEIGHT = 0.1
DISTANCE_WEIGHT = 0.3


def mean_over_crops(
    values: Tensor, usable: Tensor, crops: Tensor, count: int
) -> Tensor:
    rows = torch.bincount(crops, usable.sum(1), count)
    share = 1 / (rows.clamp(min=1) * (rows > 0).sum().clamp(min=1))
    return (values * usable * share.to(values.dtype)[crops, None]).sum()


def direction_angles(device: torch.device) -> Tensor:
    points = sphere_points(DIRECTIONS, device)
    return (points @ points.T).clamp(-1, 1).acos().fill_diagonal_(0)


def transport(
    found: Tensor, wanted: Tensor, blur: float = BLUR, rounds: int = SINKHORN_ROUNDS
) -> Tensor:
    kernel = (-direction_angles(found.device).to(found.dtype) / blur).exp()
    with torch.no_grad():
        across = torch.ones_like(wanted)
        own_found, own_wanted = torch.ones_like(found), torch.ones_like(wanted)
        for _ in range(rounds):
            back = found / (across @ kernel)
            across = wanted / (back @ kernel)
            own_found = (own_found * found / (own_found @ kernel)).sqrt()
            own_wanted = (own_wanted * wanted / (own_wanted @ kernel)).sqrt()
        found_price = (own_found @ kernel).log() - (across @ kernel).log()
        wanted_price = (own_wanted @ kernel).log() - (back @ kernel).log()
    return blur * (found * found_price + wanted * wanted_price).sum(1)


def seen_loss(
    answer: Tensor, truth: Truth, usable: Tensor, crops: Tensor, count: int
) -> Tensor:
    amount = (answer[:, 0] - truth.amount).abs()
    distance = (answer[:, -1] - truth.distance).abs()
    looked_at = usable & (truth.amount > 0)
    rows = looked_at.nonzero()[:, 0]
    rows = rows[torch.randperm(len(rows), device=rows.device)[:DIRECTION_ROWS]]
    shares, wanted = answer[rows, 1:-1].softmax(1), truth.directions[rows]
    mass = answer[rows, :1] * shares - truth.amount[rows, None] * wanted
    turned = transport(shares, wanted) + BINS_WEIGHT * mass.abs().sum(1)
    return (
        mean_over_crops(amount[:, None], usable[:, None], crops, count)
        + mean_over_crops(turned[:, None], looked_at[rows][:, None], crops[rows], count)
        + DISTANCE_WEIGHT
        * mean_over_crops(distance[:, None], looked_at[:, None], crops, count)
    )


def importance_loss(
    answer: Tensor, truth: Truth, usable: Tensor, crops: Tensor, count: int
) -> Tensor:
    apart = (answer - truth.importance).abs()
    lag = 1 + int(between(0, 0.5) * len(answer) / count)
    wanted = truth.importance[lag:] - truth.importance[:-lag]
    found = answer[lag:] - answer[:-lag]
    pairs = usable[lag:] & usable[:-lag] & (crops[lag:] == crops[:-lag])
    order = F.relu(wanted.abs() - wanted.sign() * found)
    return mean_over_crops(
        apart, usable[:, None].expand_as(apart), crops, count
    ) + mean_over_crops(order, pairs[:, None].expand_as(order), crops[lag:], count)


def broken_loss(
    answer: Tensor, truth: Truth, usable: Tensor, crops: Tensor, count: int
) -> Tensor:
    surprise = F.binary_cross_entropy_with_logits(
        answer, truth.broken.to(answer.dtype), reduction="none"
    )
    focal = (1 - (-surprise).exp()).square() * surprise
    return mean_over_crops(focal, usable, crops, count)


def normal_loss(
    answer: Tensor, truth: Truth, usable: Tensor, crops: Tensor, count: int
) -> Tensor:
    length = answer.norm(dim=1).clamp(min=1)
    turned = 1 - (answer * truth.normal).sum(1) / length
    return mean_over_crops(turned[:, None], usable[:, None], crops, count)


def head_losses(
    answers: dict[str, Tensor], truth: Truth, crops: Tensor, core: Tensor
) -> Tensor:
    count = int(crops[-1]) + 1
    known = truth.known & core[:, None]
    seen, importance, broken, normal = (answers[head].float() for head in HEADS)
    return torch.stack(
        [
            seen_loss(seen, truth, known[:, SEEN], crops, count),
            importance_loss(importance, truth, known[:, IMPORTANCE], crops, count),
            broken_loss(broken, truth, known[:, : len(KINDS)], crops, count),
            normal_loss(normal, truth, known[:, NORMAL], crops, count),
        ]
    )
