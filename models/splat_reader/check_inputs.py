import math
from dataclasses import dataclass, replace

import torch
from scipy.spatial import cKDTree
from torch import Tensor
from torch.nn import functional as F

from models.splat_reader.inputs import (
    ANSWERED,
    BROKEN_NUMBERS,
    NEIGHBOUR,
    Rows,
    Scene,
    neighbour_distance,
    prepare,
    read_scene,
    scene_unit,
    turned_axes,
)
from models.splat_reader.network import INPUT_NUMBERS, READER
from shared.checks import Checks

FACTOR = 250.0
SHIFT = (4_100_000.0, -2_300_000.0, 370_000.0)
GROUPS = {
    "offset in the voxel": slice(0, 3),
    "sizes": slice(3, 6),
    "long axis": slice(6, 12),
    "short axis": slice(12, 18),
    "opacity": slice(18, 20),
    "base colour": slice(20, 23),
    "view-dependent colour": slice(23, 27),
    "distance to the 8th neighbour": slice(27, 28),
    "splats in the voxel": slice(28, 29),
    "ranks": slice(29, 32),
}
GRID_NUMBERS = ("offset in the voxel", "splats in the voxel")
KEPT_BY_TURNING = (
    "sizes",
    "opacity",
    "base colour",
    "view-dependent colour",
    "ranks",
)


@dataclass(frozen=True)
class SplatArrays(Rows):
    position: Tensor
    log_size: Tensor
    rotation: Tensor
    opacity: Tensor
    harmonics: Tensor

    def read(self) -> Scene:
        return read_scene(
            self.position, self.log_size, self.rotation, self.opacity, self.harmonics
        )


def harmonic_basis(directions: Tensor) -> Tensor:
    x, y, z = directions.unbind(1)
    first, second, third = 0.4886025119029199, 1.0925484305920792, 0.5900435899266435
    fourth, fifth, sixth = 2.890611442640554, 0.4570457994644658, 0.3731763325901154
    return torch.stack(
        [
            torch.full_like(x, 0.28209479177387814),
            -first * y,
            first * z,
            -first * x,
            second * x * y,
            -second * y * z,
            0.31539156525252005 * (2 * z * z - x * x - y * y),
            -second * x * z,
            second / 2 * (x * x - y * y),
            -third * y * (3 * x * x - y * y),
            fourth * x * y * z,
            -fifth * y * (4 * z * z - x * x - y * y),
            sixth * z * (2 * z * z - 3 * x * x - 3 * y * y),
            -fifth * x * (4 * z * z - x * x - y * y),
            fourth / 2 * z * (x * x - y * y),
            -third * x * (x * x - 3 * y * y),
        ],
        1,
    )


def harmonic_turn(turn: Tensor, checks: Checks) -> Tensor:
    directions = F.normalize(torch.randn(400, 3, dtype=torch.float64))
    here, there = harmonic_basis(directions), harmonic_basis(directions @ turn)
    change = torch.linalg.lstsq(here, there).solution
    error = float((here @ change - there).abs().max())
    checks.expect(
        error < 1e-12, f"the colour terms can be turned exactly ({error:.0e})"
    )
    return change


def multiply_quaternions(left: Tensor, right: Tensor) -> Tensor:
    a, b, c, d = left.unbind(-1)
    w, x, y, z = right.unbind(-1)
    return torch.stack(
        [
            a * w - b * x - c * y - d * z,
            a * x + b * w + c * z - d * y,
            a * y - b * z + c * w + d * x,
            a * z + b * y - c * x + d * w,
        ],
        -1,
    )


def moved_copy(splats: SplatArrays) -> SplatArrays:
    shift = torch.tensor(SHIFT, dtype=torch.float64)
    return replace(
        splats,
        position=splats.position.double() * FACTOR + shift,
        log_size=splats.log_size + math.log(FACTOR),
    )


def turned_copy(splats: SplatArrays, checks: Checks) -> tuple[SplatArrays, Tensor]:
    quaternion = F.normalize(torch.randn(4, dtype=torch.float64), dim=0)
    mirror = torch.diag(torch.tensor([-1.0, 1, 1], dtype=torch.float64))
    turn = turned_axes(quaternion).mT @ mirror
    mirrored = splats.rotation * torch.tensor([1, 1, -1, -1])
    change = harmonic_turn(turn, checks).float()
    copy = replace(
        splats,
        position=splats.position.double() @ turn.T,
        rotation=multiply_quaternions(quaternion.float(), mirrored),
        harmonics=change @ splats.harmonics,
    )
    return copy, turn


def numbers_per_row(scene: Scene, distance: Tensor | None = None) -> Tensor:
    alone = torch.zeros_like(scene.rows)
    distance = scene.distance if distance is None else distance
    numbers, _ = prepare(scene.splats, alone, distance, scene.knots[None], READER)
    table = torch.full((len(scene.states), INPUT_NUMBERS), torch.nan)
    table[scene.rows] = numbers
    return table


def exact_distance(position: Tensor) -> Tensor:
    points = position.numpy()
    distance, _ = cKDTree(points).query(points, [NEIGHBOUR + 1], workers=-1)
    return torch.from_numpy(distance[:, 0]).float()


def compare(
    name: str, left: Tensor, right: Tensor, limit: float, checks: Checks
) -> None:
    apart = (left - right).abs().flatten(1).amax(1)
    apart = apart[apart.isfinite()]
    usual = float(apart.kthvalue(round(0.999 * len(apart))).values)
    checks.expect(
        usual < limit,
        f"{name}: 99.9% of the rows differ by less than {usual:.1e}, "
        f"on average by {float(apart.mean()):.1e}",
    )


def check_moved(splats: SplatArrays, checks: Checks) -> None:
    scene, copy = splats.read(), moved_copy(splats).read()
    checks.expect(
        torch.equal(scene.states, copy.states),
        f"moved by millions and {FACTOR:g} times larger: the same "
        f"{len(scene.rows):,} of {len(scene.states):,} splats get an answer",
    )
    left, right = numbers_per_row(scene), numbers_per_row(copy)
    apart = (left - right)[scene.rows]
    offset = apart[:, GROUPS["offset in the voxel"]]
    hopped = float((offset.abs() > 0.5).any(1).double().mean())
    recounted = float(apart[:, GROUPS["splats in the voxel"]].abs().mean())
    checks.expect(
        hopped < 0.02 and recounted < 0.03,
        f"moved and larger: rounding moves {hopped:.2%} of the splats over the edge "
        f"of their voxel, which changes the count in a voxel by {recounted:.1%}",
    )
    compare(
        "moved and larger, place in the voxel apart from that",
        offset,
        offset.round(),
        0.05,
        checks,
    )
    for name, columns in GROUPS.items():
        if name not in GRID_NUMBERS:
            compare(
                f"moved and larger, {name}",
                left[:, columns],
                right[:, columns],
                2e-3,
                checks,
            )


def as_matrices(products: Tensor) -> Tensor:
    return products[:, [0, 3, 4, 3, 1, 5, 4, 5, 2]].view(-1, 3, 3)


def check_turned(splats: SplatArrays, checks: Checks) -> None:
    copy, turn = turned_copy(moved_copy(splats), checks)
    here, there = splats.read(), copy.read()
    same = float((here.states == there.states).double().mean())
    ratio = there.unit / here.unit / FACTOR
    checks.expect(
        same > 0.99 and abs(ratio - 1) < 0.01,
        f"turned, mirrored, moved and larger: the box cuts the same splats away in "
        f"{same:.2%} of the rows, the unit is {ratio:.5f} times the old one",
    )
    left, right = numbers_per_row(here), numbers_per_row(there)
    for name in KEPT_BY_TURNING:
        columns = GROUPS[name]
        compare(f"turned, {name}", left[:, columns], right[:, columns], 5e-3, checks)
    exact = [
        numbers_per_row(scene, exact_distance(scene.splats.position))
        for scene in (here, there)
    ]
    column = GROUPS["distance to the 8th neighbour"]
    apart = (left - right)[:, column].abs()
    usual = float(apart[apart.isfinite()].mean())
    checks.expect(
        usual < 0.05,
        f"turned, distance to the 8th neighbour: the fast search finds other "
        f"neighbours, the distance changes by {usual:.1%} on average",
    )
    compare(
        "turned, exact distance to the 8th neighbour",
        exact[0][:, column],
        exact[1][:, column],
        5e-3,
        checks,
    )
    matrix = turn.float()
    for name in ("long axis", "short axis"):
        columns = GROUPS[name]
        expected = matrix @ as_matrices(left[:, columns]) @ matrix.T
        compare(
            f"turned, {name} turns along",
            expected,
            as_matrices(right[:, columns]),
            5e-3,
            checks,
        )


def check_neighbour(scene: Scene, checks: Checks) -> None:
    print("| Splats kept | exact | mean error | 90% are below | error of the unit |")
    print("|---|---|---|---|---|")
    for share in (1.0, 0.3, 0.1):
        rows = torch.randperm(len(scene.rows))[: round(share * len(scene.rows))]
        position, opacity = scene.splats.position[rows], scene.splats.opacity[rows]
        found = neighbour_distance(position, torch.zeros_like(rows))
        exact = exact_distance(position)
        error = (found / exact.clamp(min=1e-9) - 1)[exact > 0]
        unit_error = scene_unit(found, opacity) / scene_unit(exact, opacity) - 1
        print(
            f"| {share:.0%} | {float((error < 1e-4).double().mean()):.1%} "
            f"| {float(error.mean()):.1%} "
            f"| {float(error.kthvalue(round(0.9 * len(error))).values):.1%} "
            f"| {unit_error:+.1%} |"
        )
        checks.expect(
            float(error.min()) > -1e-4 and float(error.mean()) < 0.05,
            f"{share:.0%} of the splats: never too near, on average less than 5% too far",
        )


def check_broken_rows(splats: SplatArrays, checks: Checks) -> None:
    count, bad = len(splats), 7
    places = torch.randperm(count)[:bad].sort().values
    spoiled = splats[torch.arange(count)]
    spoiled.position[places[0], 1] = torch.nan
    spoiled.position[places[1], 2] = torch.inf
    spoiled.log_size[places[2], 0] = torch.inf
    spoiled.log_size[places[3], 0] = torch.nan
    spoiled.rotation[places[4]] = 0
    spoiled.opacity[places[5]] = torch.nan
    spoiled.harmonics[places[6], 3, 1] = torch.nan
    scene = spoiled.read()
    found = (scene.states == BROKEN_NUMBERS).nonzero()[:, 0]
    checks.expect(
        torch.equal(found, places) and len(scene.states) == count,
        f"{bad} broken rows are found at their places, every row has a state",
    )
    good = torch.ones(count, dtype=torch.bool)
    good[places] = False
    left = numbers_per_row(splats[good.nonzero()[:, 0]].read())
    checks.expect(
        torch.equal(left.nan_to_num(9), numbers_per_row(scene)[good].nan_to_num(9)),
        "the other rows get the same numbers as in a file without the broken ones",
    )


def check_file_kinds(splats: SplatArrays, checks: Checks) -> None:
    usual = numbers_per_row(splats.read())
    columns = GROUPS["view-dependent colour"]
    for degree in range(5):
        terms = (degree + 1) ** 2
        padded = F.pad(splats.harmonics, (0, 0, 0, max(0, terms - 16)), value=0.3)
        numbers = numbers_per_row(replace(splats, harmonics=padded[:, :terms]).read())
        expected = usual[:, columns].clone()
        expected[:, degree:3] = 0
        expected[:, 3] = (expected[:, :3] > 0).any(1).float()
        same = numbers[:, columns].nan_to_num(9) - expected.nan_to_num(9)
        checks.expect(
            float(same[usual[:, 0].isfinite()].abs().max()) < 1e-6,
            f"colour terms up to degree {degree}: only the energies of the file count",
        )
    flat = replace(splats, log_size=splats.log_size[:, :2]).read()
    checks.expect(
        bool((flat.splats.log_size[:, 2] < -20).all())
        and int((flat.states == ANSWERED).sum()) > 0.9 * len(splats),
        "splats without a third size count as flat",
    )


def check_inputs(splats: SplatArrays, checks: Checks) -> None:
    torch.manual_seed(4)
    thin = splats[torch.randperm(len(splats))[:400_000]]
    check_moved(thin, checks)
    check_turned(thin, checks)
    check_neighbour(splats.read(), checks)
    check_broken_rows(thin, checks)
    check_file_kinds(thin, checks)
