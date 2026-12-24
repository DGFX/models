import math
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from models.compressor.drawings import DRAWING
from models.compressor.sog import FLAT_COLOUR, morton_order, rotation_matrices
from models.compressor.tensors import pick
from shared.cameras import Camera
from shared.renderer import SplatTensors, blend, world_to_camera

PIXEL_BLUR = 0.3
COVERAGE = 0.5
PLANES = [[3, 4, 5], [0, 2, 5], [0, 1, 3]]
ACROSS = [[1, 2], [0, 2], [0, 1]]
UPPER = [[0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]]
PRIOR = 0.1
PORTION = 0.25
SHIFTS = 2
REACH = 4


@dataclass(frozen=True)
class Sight:
    evidence: Tensor
    strength: Tensor
    pixel: Tensor


def measure_sight(splats: SplatTensors, cameras: list[Camera]) -> Sight:
    device = splats.positions.device
    axes = rotation_matrices(splats.rotations) * splats.sizes[:, None]
    clear = torch.zeros_like(splats.opacities)
    scaled = torch.zeros_like(clear)
    for camera in cameras:
        marks = torch.zeros(len(clear), 1, device=device, requires_grad=True)
        marked = blend(splats, camera, marks, DRAWING)[..., 0]
        (filled,) = torch.autograd.grad(marked.sum(), marks)
        rows = filled.nonzero()[:, 0]
        to_camera = world_to_camera(splats, camera)
        turn, move = to_camera[:3, :3], to_camera[:3, 3]
        x, y, z = (splats.positions[rows] @ turn.T + move).unbind(1)
        zoom = camera.focal[0] / z
        across = turn @ axes[rows]
        flat = zoom[:, None, None] * torch.stack(
            [
                across[:, 0] - (x / z)[:, None] * across[:, 2],
                across[:, 1] - (y / z)[:, None] * across[:, 2],
            ],
            dim=1,
        )
        spread = torch.linalg.det(flat @ flat.mT).clamp_min(0)
        area = 2 * math.pi * spread.sqrt()
        share = filled[rows, 0] / (splats.opacities[rows] * area).clamp_min(1e-9)
        share = share.clamp(0, 1).square()
        clear[rows] += share
        scaled[rows] += share * zoom.square()
    is_seen = clear > 0
    typical = scaled[is_seen].median()
    evidence = scaled / typical
    pixels = cameras[0].width * cameras[0].height * len(cameras)
    return Sight(
        evidence,
        ((evidence + PRIOR) * typical / pixels).sqrt(),
        torch.where(
            is_seen,
            clear / scaled.clamp_min(1e-30),
            (clear[is_seen] / scaled[is_seen]).median(),
        ).sqrt(),
    )


def blind_sight(splats: SplatTensors) -> Sight:
    same = torch.ones_like(splats.opacities)
    return Sight(same, same, torch.zeros_like(same))


@dataclass(frozen=True)
class Blobs:
    positions: Tensor
    spread: Tensor
    amount: Tensor
    sight: Tensor
    traits: Tensor
    areas: Tensor
    strength: Tensor

    def __len__(self) -> int:
        return len(self.positions)

    def __getitem__(self, rows: slice | Tensor) -> "Blobs":
        return Blobs(*(values[rows] for values in vars(self).values()))


def areas_of(spread: Tensor) -> Tensor:
    p, q, r = spread[:, PLANES].unbind(-1)
    return (p * r - q * q).clamp_min(1e-6 * p * r).sqrt()


def joined(a: Blobs, b: Blobs) -> Blobs:
    amount = a.amount + b.amount
    part = (b.amount / amount)[:, None]
    away = b.positions - a.positions
    spread = torch.lerp(a.spread, b.spread, part)
    spread = spread + part * (1 - part) * away[:, UPPER[0]] * away[:, UPPER[1]]
    sight = torch.lerp(a.sight, b.sight, part[:, 0])
    areas = areas_of(spread)
    size = areas.norm(dim=1)
    strength = torch.minimum(sight, amount / size)
    return Blobs(
        a.positions + part * away,
        spread,
        strength * size,
        sight,
        torch.lerp(a.traits, b.traits, part),
        areas,
        strength,
    )


def likeness(a: Blobs, b: Blobs) -> Tensor:
    p, q, r = (a.spread + b.spread)[:, PLANES].unbind(-1)
    area = (p * r - q * q).clamp_min(1e-6 * p * r)
    x, y = (b.positions - a.positions)[:, ACROSS].unbind(-1)
    distance = (r * x * x - 2 * q * x * y + p * y * y) / area
    shared = a.areas * b.areas / area.sqrt() * (-0.5 * distance).exp()
    colours = (a.traits * b.traits).sum(1)
    return a.strength * b.strength * colours * shared.sum(1)


def weight(blob: Blobs) -> Tensor:
    return blob.strength.square() * blob.areas.sum(1) / 2


def presence(blob: Blobs) -> Tensor:
    return weight(blob) * blob.traits.square().sum(1)


def merge_costs(a: Blobs, b: Blobs) -> Tensor:
    both = joined(a, b)
    crossed = likeness(a, b) - likeness(a, both) - likeness(b, both)
    return presence(a) + presence(b) + presence(both) + 2 * crossed


def find_partners(
    crowd: Blobs, known: Tensor, random: torch.Generator
) -> tuple[Tensor, Tensor]:
    rows = torch.arange(len(crowd), device=known.device)
    costs, partners = presence(crowd), rows.clone()

    def offer(mine: Tensor, others: Tensor, prices: Tensor) -> None:
        is_better = prices < costs[mine]
        costs[mine] = torch.where(is_better, prices, costs[mine])
        partners[mine] = torch.where(is_better, others, partners[mine])

    paired = (known != rows).nonzero()[:, 0]
    offer(paired, known[paired], merge_costs(crowd[paired], crowd[known[paired]]))
    for _ in range(SHIFTS):
        order = morton_order(
            crowd.positions, torch.rand(3, generator=random, device=known.device)
        )
        line = crowd[order]
        for step in range(1, REACH + 1):
            prices = merge_costs(line[:-step], line[step:])
            offer(order[:-step], order[step:], prices)
            offer(order[step:], order[:-step], prices)
    return costs, partners


def bare_size(variances: Tensor) -> Tensor:
    a, b, c = variances.unbind(1)
    return (a * b + b * c + c * a).sqrt()


def crowd_of(splats: SplatTensors, sight: Sight) -> Blobs:
    turns = rotation_matrices(splats.rotations)
    variances = splats.sizes.square()
    blur = PIXEL_BLUR * sight.pixel.square()
    spread = (turns * variances[:, None]) @ turns.mT
    spread = spread + blur[:, None, None] * torch.eye(3, device=blur.device)
    colours = FLAT_COLOUR * splats.harmonics[:, 0]
    traits = torch.cat(
        [
            colours,
            torch.full_like(colours[:, :1], COVERAGE),
            blur[:, None],
            splats.harmonics.flatten(1),
        ],
        dim=1,
    )
    spread = spread[:, UPPER[0], UPPER[1]]
    areas = areas_of(spread)
    amount = sight.strength * splats.opacities * bare_size(variances)
    return Blobs(
        splats.positions.clone(),
        spread,
        amount,
        sight.strength.clone(),
        traits,
        areas,
        amount / areas.norm(dim=1),
    )


def splats_of(crowd: Blobs, given: SplatTensors, is_joined: Tensor) -> SplatTensors:
    blur = crowd.traits[is_joined, 4]
    spread = torch.zeros(len(blur), 3, 3, device=blur.device)
    spread[:, UPPER[0], UPPER[1]] = crowd.spread[is_joined]
    spread[:, UPPER[1], UPPER[0]] = crowd.spread[is_joined]
    spread -= blur[:, None, None] * torch.eye(3, device=blur.device)
    variances, axes = torch.linalg.eigh(spread.cpu())
    axes[:, :, 2] *= torch.linalg.det(axes)[:, None].sign()
    variances = variances.clamp_min(1e-14).to(blur.device)
    sizes, rotations = given.sizes.clone(), given.rotations.clone()
    opacities = given.opacities.clone()
    sizes[is_joined] = variances.sqrt()
    rotations[is_joined] = rotations_of(axes.to(blur.device))
    opacities[is_joined] = (
        crowd.amount[is_joined] / (crowd.sight[is_joined] * bare_size(variances))
    ).clamp(max=1)
    return replace(
        given,
        positions=crowd.positions,
        sizes=sizes,
        rotations=rotations,
        opacities=opacities,
        harmonics=crowd.traits[:, 5:].unflatten(1, (-1, 3)),
    )


def rotations_of(m: Tensor) -> Tensor:
    x, y, z = m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]
    squares = torch.stack([1 + x + y + z, 1 + x - y - z, 1 - x + y - z, 1 - x - y + z])
    products = torch.stack(
        [
            m[:, 2, 1] - m[:, 1, 2],
            m[:, 0, 2] - m[:, 2, 0],
            m[:, 1, 0] - m[:, 0, 1],
            m[:, 1, 0] + m[:, 0, 1],
            m[:, 0, 2] + m[:, 2, 0],
            m[:, 2, 1] + m[:, 1, 2],
        ]
    )
    table = torch.cat([squares, products])
    forms = table[
        torch.tensor([[0, 4, 5, 6], [4, 1, 7, 8], [5, 7, 2, 9], [6, 8, 9, 3]])
    ]
    best = squares.argmax(0)
    chosen = forms[best, :, torch.arange(len(m), device=m.device)]
    return torch.nn.functional.normalize(chosen, dim=1)


@torch.no_grad()
def merge_pairs(
    splats: SplatTensors, sight: Sight, count: int, random: torch.Generator
) -> tuple[SplatTensors, Tensor]:
    crowd = crowd_of(splats, sight)
    device = crowd.positions.device
    known = torch.arange(len(crowd), device=device)
    is_joined = torch.zeros(len(crowd), dtype=torch.bool, device=device)
    given = replace(splats, harmonics=splats.harmonics[:, :0])
    while len(crowd) > count:
        look = replace(crowd, traits=crowd.traits[:, :4])
        costs, partners = find_partners(look, known, random)
        rows = torch.arange(len(crowd), device=device)
        leads = ((partners[partners] == rows) & (partners >= rows)).nonzero()[:, 0]
        most = min(len(crowd) - count, math.ceil(PORTION * len(leads)))
        leads = leads[costs[leads].topk(most, largest=False).indices]
        others = partners[leads]
        parent = rows.clone()
        parent[others] = leads
        is_left = torch.ones_like(is_joined)
        is_left[others] = False
        leads, others = leads[others != leads], others[others != leads]
        changed = joined(crowd[leads], crowd[others])
        for values, new in zip(
            vars(crowd).values(), vars(changed).values(), strict=True
        ):
            values[leads] = new
        is_joined[leads] = True
        place = is_left.cumsum(0) - 1
        known = parent[partners]
        known = torch.where(is_left[known], place[known], place)[is_left]
        crowd, given = crowd[is_left], pick(given, is_left)
        is_joined = is_joined[is_left]
    return splats_of(crowd, given, is_joined), weight(crowd)
