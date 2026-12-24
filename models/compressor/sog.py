import json
import math
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from io import BytesIO
from itertools import product
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.nn.functional import normalize

from shared.renderer import SplatTensors

POSITION_CODES = 65535
OPAQUE = 204
LEVELS = 256
PALETTE_ROW = 64
FLAT_COLOUR = 0.28209479177387814

SIZE_STEP = 0.1
COLOUR_STEP = 1 / 64
OPACITY_STEP = 6
POSITION_STEP = 0.2
TURN_STEP = 4

ROUNDED = ("positions", "log_sizes", "rotations", "opacities", "base", "palette")


@dataclass(frozen=True)
class Packed:
    positions: Tensor
    log_sizes: Tensor
    rotations: Tensor
    opacities: Tensor
    base: Tensor
    palette: Tensor
    labels: Tensor
    trained_with: str

    def __len__(self) -> int:
        return len(self.positions)

    def rows(self, rows: Tensor) -> "Packed":
        return replace(
            self,
            positions=self.positions[rows],
            log_sizes=self.log_sizes[rows],
            rotations=self.rotations[rows],
            opacities=self.opacities[rows],
            base=self.base[rows],
            labels=self.labels[rows],
        )

    def is_visible(self) -> Tensor:
        return opacity_codes(self.opacities) > 0

    def splats(self) -> SplatTensors:
        return SplatTensors(
            self.positions,
            self.log_sizes.exp(),
            self.rotations,
            self.opacities,
            torch.cat([self.base[:, None], self.palette[self.labels]], dim=1),
            self.trained_with,
        )


def signed_log(values: Tensor) -> Tensor:
    return values.sign() * values.abs().log1p()


def signed_exp(values: Tensor) -> Tensor:
    return values.sign() * values.abs().expm1()


def fit_levels(values: Tensor, rounds: int = 30) -> Tensor:
    low, high = values.min(), values.max()
    spots = torch.linspace(0, 1, 1 << 16, device=values.device) * (high - low) + low
    near = ((values.flatten() - low) / (high - low).clamp_min(1e-12) * 65535).round()
    mass = torch.bincount(near.long(), minlength=1 << 16).float()
    share = mass.pow(1 / 3).cumsum(0)
    steps = (torch.arange(LEVELS, device=values.device) + 0.5) / LEVELS * share[-1]
    levels = spots[torch.searchsorted(share, steps).clamp(max=65535)]
    for _ in range(rounds):
        owner = torch.bucketize(spots, (levels[1:] + levels[:-1]) / 2)
        weight = torch.zeros_like(levels).index_add_(0, owner, mass)
        total = torch.zeros_like(levels).index_add_(0, owner, mass * spots)
        levels = torch.where(weight > 0, total / weight.clamp_min(1), levels)
    return levels.sort().values


def even_levels(values: Tensor, step: float) -> Tensor:
    sample = values.flatten()[:: values.numel() // (1 << 20) + 1]
    low, high = sample.aminmax()
    ends = sample.histc(1 << 16).cumsum(0) / len(sample)
    low, high = (
        torch.searchsorted(ends, torch.tensor([1e-4, 1 - 1e-4], device=ends.device))
        / (1 << 16)
        * (high - low)
        + low
    ).tolist()
    step = max(step, (high - low) / (LEVELS - 2))
    middle = round((low + high) / 2 / step)
    codes = torch.arange(LEVELS, device=values.device) - LEVELS // 2
    return step * (middle + codes)


def level_codes(values: Tensor, levels: Tensor) -> Tensor:
    return torch.bucketize(values, (levels[1:] + levels[:-1]) / 2)


def opacity_codes(opacities: Tensor) -> Tensor:
    return (opacities.sqrt() * OPAQUE / OPACITY_STEP).round() * OPACITY_STEP


def turn_steps(log_sizes: Tensor) -> Tensor:
    longest, middle, _ = log_sizes.sort(1, descending=True).values.unbind(1)
    allowed = TURN_STEP * (middle - longest).exp()
    return 2 ** allowed.log2().floor().clamp_min(0)[:, None]


def rotation_codes(rotations: Tensor, steps: Tensor) -> Tensor:
    unit = normalize(rotations, dim=1)
    unit = torch.where(unit[:, :1] < 0, -unit, unit)
    length = unit[:, 1:].norm(dim=1, keepdim=True)
    half_turn = torch.atan2(length, unit[:, :1]) / (math.pi / 2)
    scaled = unit[:, 1:] * half_turn / length.clamp_min(1e-12)
    return ((scaled * 127 / steps).round() * steps + 128).clamp(0, 255)


def rotations_from(codes: Tensor) -> Tensor:
    scaled = (codes - 128) / 127
    length = scaled.norm(dim=1, keepdim=True)
    angle = length * math.pi / 2
    along = torch.where(length > 0, angle.sin() / length.clamp_min(1e-12), math.pi / 2)
    return torch.cat([angle.cos(), scaled * along], dim=1)


def old_rotation_codes(rotations: Tensor) -> Tensor:
    unit = normalize(rotations, dim=1)
    largest = unit.abs().argmax(1, keepdim=True)
    unit = unit * unit.gather(1, largest).sign()
    others = torch.arange(4, device=unit.device).expand_as(unit) != largest
    codes = 255 * (unit[others].reshape(-1, 3) * math.sqrt(2) / 2 + 0.5)
    return torch.cat([codes.round().clamp(0, 255), 252 + largest], dim=1)


@dataclass(frozen=True)
class Rounding:
    low: Tensor
    high: Tensor
    size_levels: Tensor
    base_levels: Tensor
    palette_levels: Tensor

    @classmethod
    @torch.no_grad()
    def fitted_to(cls, packed: Packed) -> "Rounding":
        logs = signed_log(packed.positions)
        return cls(
            logs.amin(0),
            logs.amax(0),
            even_levels(packed.log_sizes, SIZE_STEP),
            even_levels(packed.base, COLOUR_STEP / FLAT_COLOUR),
            fit_levels(packed.palette),
        )

    @property
    def span(self) -> Tensor:
        return (self.high - self.low) / POSITION_CODES

    def position_codes(self, packed: Packed) -> Tensor:
        codes = (signed_log(packed.positions) - self.low) / self.span
        width = packed.log_sizes.median(1, keepdim=True).values.exp()
        allowed = POSITION_STEP * width / (self.span * (1 + packed.positions.abs()))
        steps = 2 ** allowed.log2().floor().clamp(0, 8)
        return ((codes / steps).round() * steps).clamp(0, POSITION_CODES)

    @torch.no_grad()
    def rounded(self, packed: Packed) -> Packed:
        positions = signed_exp(self.low + self.position_codes(packed) * self.span)
        turned = rotations_from(
            rotation_codes(packed.rotations, turn_steps(packed.log_sizes))
        )
        towards = (turned * packed.rotations).sum(1, keepdim=True).sign()
        return replace(
            packed,
            positions=positions,
            log_sizes=self.size_levels[level_codes(packed.log_sizes, self.size_levels)],
            rotations=turned * towards,
            opacities=(opacity_codes(packed.opacities) / OPAQUE) ** 2,
            base=self.base_levels[level_codes(packed.base, self.base_levels)],
            palette=self.palette_levels[
                level_codes(packed.palette, self.palette_levels)
            ],
        )

    def straight_through(self, packed: Packed) -> Packed:
        rounded = self.rounded(packed)

        def through(name: str) -> Tensor:
            raw = getattr(packed, name)
            return raw + (getattr(rounded, name) - raw).detach()

        return replace(packed, **{name: through(name) for name in ROUNDED})


def turn_forms(device: torch.device) -> tuple[Tensor, Tensor]:
    forms = [
        form
        for form in product((0, 1, -1), repeat=4)
        if sum(map(abs, form)) in (1, 2, 4) and next(filter(None, form)) > 0
    ]
    turns = normalize(torch.tensor(forms, dtype=torch.float32, device=device), dim=1)
    return turns, rotation_matrices(turns).abs().argmax(1)


def rotation_matrices(rotations: Tensor) -> Tensor:
    w, x, y, z = normalize(rotations, dim=1).unbind(1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        dim=1,
    ).reshape(-1, 3, 3)


def multiply(left: Tensor, right: Tensor) -> Tensor:
    a, b, c, d = left.unbind(-1)
    w, x, y, z = right.unbind(-1)
    return torch.stack(
        [
            a * w - b * x - c * y - d * z,
            a * x + b * w + c * z - d * y,
            a * y - b * z + c * w + d * x,
            a * z + b * y - c * x + d * w,
        ],
        dim=-1,
    )


@torch.no_grad()
def with_cheapest_turns(packed: Packed, rounds: int = 6) -> Packed:
    turns, axes = turn_forms(packed.positions.device)
    rotations = normalize(packed.rotations, dim=1)
    levels = even_levels(packed.log_sizes, SIZE_STEP)
    steps = turn_steps(packed.log_sizes)
    codes = torch.stack(
        [
            torch.cat(
                [
                    rotation_codes(multiply(rotations, turn), steps),
                    level_codes(packed.log_sizes[:, order], levels),
                ],
                dim=1,
            )
            for turn, order in zip(turns, axes, strict=True)
        ]
    ).long()
    rows = torch.arange(len(packed), device=codes.device)
    chosen = (codes[..., :3] - 128).square().sum(-1).argmin(0)
    for _ in range(rounds):
        cost = torch.zeros(codes.shape[:2], device=codes.device)
        for channel in range(codes.shape[-1]):
            counts = torch.bincount(codes[chosen, rows, channel], minlength=LEVELS)
            cost -= (counts + 1).log2()[codes[..., channel]]
        chosen = cost.argmin(0)
    return replace(
        packed,
        rotations=multiply(rotations, turns[chosen]),
        log_sizes=packed.log_sizes.gather(1, axes[chosen]),
    )


def spread_bits(values: Tensor) -> Tensor:
    for shift, mask in (
        (32, 0x1F00000000FFFF),
        (16, 0x1F0000FF0000FF),
        (8, 0x100F00F00F00F00F),
        (4, 0x10C30C30C30C30C3),
        (2, 0x1249249249249249),
    ):
        values = (values | (values << shift)) & mask
    return values


def morton_order(positions: Tensor, shift: Tensor | None = None) -> Tensor:
    low, high = positions.amin(0), positions.amax(0)
    share = (positions - low).double() / (high - low).clamp_min(1e-12)
    if shift is not None:
        share = (share + shift) / 2
    x, y, z = spread_bits((share * ((1 << 21) - 1)).long()).unbind(1)
    return (x | (y << 1) | (z << 2)).argsort()


def webp(pixels: np.ndarray, effort: int) -> bytes:
    stream = BytesIO()
    Image.fromarray(pixels).save(
        stream, "WEBP", lossless=True, exact=True, quality=100, method=effort
    )
    return stream.getvalue()


def texture(channels: list[Tensor], width: int, height: int) -> np.ndarray:
    pixels = np.zeros((height * width, 4), np.uint8)
    pixels[:, 3] = 255
    for at, channel in enumerate(channels):
        pixels[: len(channel), at] = channel.cpu().numpy().astype(np.uint8)
    return pixels.reshape(height, width, 4)


@torch.no_grad()
def sog_files(
    packed: Packed, rounding: Rounding, version: int = 3, effort: int = 4
) -> dict[str, bytes]:
    count, entries = len(packed), len(packed.palette)
    packed = packed.rows(morton_order(packed.positions))
    ranks = torch.arange(count, device=packed.labels.device, dtype=torch.float64)
    totals = torch.zeros(entries, device=ranks.device, dtype=torch.float64)
    members = torch.bincount(packed.labels, minlength=entries).clamp_min(1)
    order = (totals.index_add(0, packed.labels, ranks) / members).argsort()
    labels = order.argsort()[packed.labels]
    colours = level_codes(packed.palette[order], rounding.palette_levels)
    colours = torch.nn.functional.pad(colours, (0, 0, 0, 0, 0, -entries % PALETTE_ROW))

    width = math.ceil(math.sqrt(count) / 4) * 4
    height = math.ceil(count / width / 4) * 4
    means = rounding.position_codes(packed).int()
    sizes = level_codes(packed.log_sizes, rounding.size_levels)
    base = level_codes(packed.base, rounding.base_levels)
    if version == 3:
        turns = rotation_codes(packed.rotations, turn_steps(packed.log_sizes))
        opacities = opacity_codes(packed.opacities)
    else:
        turns = old_rotation_codes(packed.rotations)
        opacities = (packed.opacities * 255).round()
    pictures = {
        "means_l": texture([*(means & 255).unbind(1)], width, height),
        "means_u": texture([*(means >> 8).unbind(1)], width, height),
        "scales": texture([*sizes.unbind(1)], width, height),
        "quats": texture([*turns.unbind(1)], width, height),
        "sh0": texture([*base.unbind(1), opacities], width, height),
        "shN_centroids": texture(
            [*colours.reshape(-1, 3).unbind(1)],
            PALETTE_ROW * colours.shape[1],
            len(colours) // PALETTE_ROW,
        ),
        "shN_labels": texture(
            [labels & 255, (labels >> 8) & 255, labels >> 16], width, height
        ),
    }
    meta = {
        "version": version,
        "asset": {"generator": "dgfx-models compressor"},
        "count": count,
        **({"model": "antialiased"} if packed.trained_with == "antialiased" else {}),
        "means": {
            "mins": rounding.low.tolist(),
            "maxs": rounding.high.tolist(),
            "files": ["means_l.webp", "means_u.webp"],
        },
        "scales": {
            "codebook": rounding.size_levels.tolist(),
            "files": ["scales.webp"],
        },
        "quats": {"files": ["quats.webp"]},
        "sh0": {"codebook": rounding.base_levels.tolist(), "files": ["sh0.webp"]},
        "shN": {
            "count": entries,
            "bands": round(math.sqrt(colours.shape[1] + 1)) - 1,
            "codebook": rounding.palette_levels.tolist(),
            "files": ["shN_centroids.webp", "shN_labels.webp"],
        },
    }
    with ThreadPoolExecutor() as pool:
        encoded = pool.map(lambda pixels: webp(pixels, effort), pictures.values())
        files = {
            f"{name}.webp": data for name, data in zip(pictures, encoded, strict=True)
        }
    return {"meta.json": json.dumps(meta, separators=(",", ":")).encode(), **files}


def sog_size(files: dict[str, bytes]) -> int:
    return 22 + sum(76 + 2 * len(name) + len(data) for name, data in files.items())


def write_sog(path: Path, files: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
