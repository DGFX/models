import math
from dataclasses import replace

import torch
from scipy.optimize import linprog
from torch import Tensor
from torch.nn import functional as F

from models.splat_reader.damage import (
    BLOB_SPLATS,
    HOLE_EDGE,
    add_blob,
    add_damage,
    add_hole,
    add_spikes,
    make_floaters,
    random_ball,
)
from models.splat_reader.inputs import Splats, turned_axes
from models.splat_reader.labels import (
    BLOB,
    FLOATER,
    HOLE,
    IMPORTANCE,
    KINDS,
    KNOWN,
    NORMAL,
    SEEN,
    SPIKE,
    Crop,
    Truth,
    turn_crop,
)
from models.splat_reader.losses import (
    BINS_WEIGHT,
    DISTANCE_WEIGHT,
    HEADS,
    direction_angles,
    head_losses,
    transport,
)
from models.splat_reader.stand_ins import stand_in_truth
from shared.checks import Checks

GRAINS = 1e6


def degrees_apart(found: Tensor, wanted: Tensor) -> float:
    return math.degrees(float(transport(found, wanted).mean()))


def check_turning(crop: Crop, cameras: Tensor, checks: Checks) -> None:
    mirror = torch.diag(torch.tensor([-1.0, 1, 1]))
    turns = {
        "turned": turned_axes(torch.randn(4)).mT,
        "turned and mirrored": turned_axes(torch.randn(4)).mT @ mirror,
    }
    for name, turn in turns.items():
        found = turn_crop(crop, turn)
        direct = stand_in_truth(found.splats, cameras @ turn.T)
        before = degrees_apart(crop.truth.directions, direct.directions)
        after = degrees_apart(found.truth.directions, direct.directions)
        checks.expect(
            after < 8 < before,
            f"{name}: directions are {after:.1f} degrees from those computed anew "
            f"from the {name} cameras, without turning them {before:.1f}",
        )
        cosine = (found.truth.normal * direct.normal).sum(1).clamp(-1, 1)
        angle = torch.rad2deg(cosine.acos())
        checks.expect(
            float(angle.median()) < 0.1 and float((angle > 1).double().mean()) < 0.01,
            f"{name}: surface directions are {float(angle.median()):.3f} degrees from "
            f"those computed anew, {float((angle > 1).double().mean()):.2%} of the "
            "rows are more than 1 degree off",
        )
        checks.expect(
            float((found.truth.amount - direct.amount).abs().max()) < 1e-3
            and float((found.truth.distance - direct.distance).abs().max()) < 1e-3,
            f"{name}: amount and distance stay the same",
        )


def check_spikes(crop: Crop, good: Tensor, checks: Checks) -> None:
    damaged = add_spikes(crop, good)
    changed = damaged.truth.broken[:, SPIKE]
    growth = (damaged.splats.log_size - crop.splats.log_size).exp()[changed, 0]
    checks.expect(
        bool((changed <= good).all())
        and 5 <= float(growth.min()) <= float(growth.max()) <= 30
        and torch.equal(
            damaged.splats.log_size[~changed], crop.splats.log_size[~changed]
        ),
        f"{int(changed.sum())} spikes, {float(growth.min()):.1f} to "
        f"{float(growth.max()):.1f} times longer, all others stay as they were",
    )


def check_floaters(crop: Crop, good: Tensor, cameras: Tensor, checks: Checks) -> None:
    floaters = make_floaters(crop, good, cameras, math.inf, math.inf)
    opacity, share = floaters.splats.opacity, len(floaters) / len(crop)
    apart = torch.cdist(floaters.splats.position[::20], crop.splats.position).amin(1)
    only_kind = floaters.truth.known.sum(1) == 1
    checks.expect(
        0.005 < share < 0.04
        and 0.049 < float(opacity.min()) <= float(opacity.max()) < 0.801
        and bool((only_kind & floaters.truth.broken[:, FLOATER]).all()),
        f"{len(floaters)} floaters ({share:.1%}), opacity {float(opacity.min()):.2f} to "
        f"{float(opacity.max()):.2f}, typically {float(apart.median()):.1f} u away from "
        "the nearest real splat, no other label is kept",
    )


def check_blob(crop: Crop, good: Tensor, checks: Checks) -> None:
    torch.manual_seed(5)
    _, radius, gap = random_ball(crop, good)
    torch.manual_seed(5)
    damaged, _ = add_blob(crop, good)
    large = damaged.truth.broken[:, BLOB]
    inside = gap < radius
    colour = crop.splats.colour[inside].double().mean(0)
    checks.expect(
        int(large.sum()) == BLOB_SPLATS
        and len(damaged) == len(crop) - int(inside.sum()) + BLOB_SPLATS
        and float((damaged.splats.colour[large] - colour).abs().max()) < 1e-4
        and float((damaged.splats.log_size[large, :2].exp() - radius / 2).abs().max())
        < 1e-3,
        f"{BLOB_SPLATS} large splats with the mean colour replace the "
        f"{int(inside.sum())} splats of a ball of {radius:.1f} u",
    )


def check_hole(crop: Crop, good: Tensor, checks: Checks) -> None:
    torch.manual_seed(6)
    middle, radius, _ = random_ball(crop, good)
    torch.manual_seed(6)
    damaged, _ = add_hole(crop, good)
    gap = (damaged.splats.position - crop.splats.position[middle]).norm(dim=1)
    edge = damaged.truth.broken[:, HOLE]
    checks.expect(
        float(gap.min()) >= radius and torch.equal(edge, gap < radius + HOLE_EDGE),
        f"a hole of {radius:.1f} u is empty and exactly its {int(edge.sum())} "
        f"neighbours within {HOLE_EDGE:g} u are marked",
    )


def check_damage(crop: Crop, cameras: Tensor, checks: Checks) -> None:
    good = crop.truth.known[:, : len(KINDS)].all(1)
    check_spikes(crop, good, checks)
    check_floaters(crop, good, cameras, checks)
    check_blob(crop, good, checks)
    check_hole(crop, good, checks)
    counts = torch.zeros(len(KINDS))
    for seed in range(8):
        torch.manual_seed(seed)
        broken = add_damage(crop, cameras, math.inf, math.inf).truth.broken
        counts += broken.sum(0) / 8
    found = ", ".join(
        f"{kind} {int(count)}" for kind, count in zip(KINDS, counts, strict=True)
    )
    checks.expect(
        bool((counts > 0).all()),
        f"broken splats per crop of {len(crop):,}, mean of 8: {found}",
    )


def whole_grains(shares: Tensor) -> Tensor:
    grains = (GRAINS * shares).round()
    grains[grains.argmax()] += GRAINS - grains.sum()
    return grains


def exact_transport(found: Tensor, wanted: Tensor) -> Tensor:
    size, costs = found.shape[1], []
    leaves = torch.eye(size).repeat_interleave(size, 1)
    arrives = torch.eye(size).repeat(1, size)
    masses = torch.cat([leaves, arrives]).double().numpy()
    angles = direction_angles(torch.device("cpu")).flatten().double().numpy()
    for pair in zip(found.double().cpu(), wanted.double().cpu(), strict=True):
        ends = torch.cat([whole_grains(part) for part in pair]).numpy()
        answer = linprog(angles, A_eq=masses, b_eq=ends, method="highs")
        costs.append(answer.fun / GRAINS)
    return torch.tensor(costs)


def check_transport(directions: Tensor, checks: Checks) -> None:
    wanted = directions[:30].double()
    wanted = wanted / wanted.sum(1, keepdim=True)
    for name, sharpness in (("wide", 1.0), ("narrow", 6.0)):
        guess = (sharpness * torch.randn_like(wanted)).softmax(1)
        exact = exact_transport(guess, wanted)
        sharp, blurred = (
            float((found / exact - 1).mean())
            for found in (
                transport(guess, wanted, blur=0.02, rounds=400),
                transport(guess, wanted),
            )
        )
        checks.expect(
            abs(sharp) < 0.05,
            f"optimal transport, {name} guesses: {math.degrees(float(exact.mean())):.1f} "
            f"degrees by linear programming, ours differs by {sharp:+.1%} with a "
            f"blur of 0.02 and by {blurred:+.1%} with the blur of the loss",
        )
    same = float(transport(wanted.float(), wanted.float()).abs().max())
    checks.expect(same < 1e-4, f"equal directions cost nothing ({same:.0e})")


def slow_losses(
    answers: dict[str, Tensor], truth: Truth, crops: Tensor, core: Tensor
) -> dict[str, float]:
    kinds = len(KINDS)
    totals: dict[str, list[float]] = {"broken": [], "normal": [], "seen": []}
    for crop in range(int(crops.max()) + 1):
        sums = {name: [] for name in totals}
        parts: list[list[float]] = [[], [], []]
        for row in ((crops == crop) & core).nonzero()[:, 0].tolist():
            for kind in range(kinds):
                if truth.known[row, kind]:
                    chance = 1 / (1 + math.exp(-float(answers["broken"][row, kind])))
                    right = chance if truth.broken[row, kind] else 1 - chance
                    sums["broken"].append(-((1 - right) ** 2) * math.log(right))
            if truth.known[row, NORMAL]:
                answer, normal = answers["normal"][row], truth.normal[row]
                length = max(1.0, float(answer.norm()))
                sums["normal"].append(1 - float(answer @ normal) / length)
            if truth.known[row, SEEN]:
                answer = answers["seen"][row]
                parts[0].append(abs(float(answer[0] - truth.amount[row])))
                if truth.amount[row] > 0:
                    shares, wanted = answer[1:-1].softmax(0), truth.directions[row]
                    mass = answer[0] * shares - truth.amount[row] * wanted
                    turned = float(transport(shares[None], wanted[None])[0])
                    parts[1].append(turned + BINS_WEIGHT * float(mass.abs().sum()))
                    parts[2].append(abs(float(answer[-1] - truth.distance[row])))
        for name in ("broken", "normal"):
            if sums[name]:
                totals[name].append(sum(sums[name]) / len(sums[name]))
        if parts[0]:
            means = [sum(part) / len(part) for part in parts]
            totals["seen"].append(means[0] + means[1] + DISTANCE_WEIGHT * means[2])
    return {name: sum(means) / len(means) for name, means in totals.items()}


def check_losses(crop: Crop, checks: Checks) -> None:
    rows = torch.randperm(len(crop))[:900]
    small = crop[rows]
    crops = torch.arange(3).repeat_interleave(300)
    truth = replace(
        small.truth,
        known=small.truth.known & (torch.rand(900, KNOWN) < 0.7),
        broken=torch.rand(900, len(KINDS)) < 0.2,
    )
    truth.known[crops == 1, NORMAL] = False
    core = torch.rand(900) < 0.9
    answers = {
        "seen": torch.randn(900, 66),
        "importance": torch.rand(900, 3),
        "broken": torch.randn(900, len(KINDS)),
        "normal": torch.randn(900, 3),
    }
    for answer in answers.values():
        answer.requires_grad_()
    losses = head_losses(answers, truth, crops, core)
    values = losses.tolist()
    fixed = {name: answer.detach() for name, answer in answers.items()}
    slow = slow_losses(fixed, truth, crops, core)
    for name, expected in slow.items():
        found = values[HEADS.index(name)]
        checks.expect(
            abs(found / expected - 1) < 1e-4,
            f"loss of {name}: {found:.5f}, slow calculation {expected:.5f}",
        )
    losses.sum().backward()
    columns = {"seen": SEEN, "importance": IMPORTANCE, "normal": NORMAL}
    quiet = [
        answers[name].grad[~(truth.known[:, column] & core)]
        for name, column in columns.items()
    ]
    quiet.append(
        answers["broken"].grad[~(truth.known[:, : len(KINDS)] & core[:, None])]
    )
    checks.expect(
        all(bool((part == 0).all()) for part in quiet)
        and all(bool((answer.grad != 0).any()) for answer in answers.values()),
        "missing labels and the outer splats of a crop give no gradient",
    )
    right = {
        "seen": torch.cat(
            [
                truth.amount[:, None],
                truth.directions.clamp(min=1e-12).log(),
                truth.distance[:, None],
            ],
            1,
        ),
        "importance": truth.importance,
        "broken": 40 * truth.broken.float() - 20,
        "normal": truth.normal,
    }
    rest = float(head_losses(right, truth, crops, core).abs().max())
    checks.expect(rest < 1e-3, f"right answers cost nothing ({rest:.0e})")


def check_labels(splats: Splats, cameras: Tensor, checks: Checks) -> None:
    torch.manual_seed(7)
    truth = stand_in_truth(splats, cameras)
    crop = Crop(splats, truth, torch.ones(len(splats), dtype=torch.bool))
    check_turning(crop, cameras, checks)
    check_damage(crop, cameras, checks)
    check_transport(truth.directions, checks)
    check_losses(crop, checks)
    lengths = F.normalize(truth.normal).norm(dim=1)
    checks.expect(bool((lengths > 0.99).all()), "every splat has a surface direction")
