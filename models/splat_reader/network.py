from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import pairwise

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from models.splat_reader.grid import Neighbours, Stage

INPUT_NUMBERS = 32
FORWARD_NUMBERS = 2**29
BACKWARD_NUMBERS = 2**24
ROTARY_BASE = 100.0
ANSWERS = {"seen": 66, "importance": 3, "broken": 4, "normal": 3}


@dataclass(frozen=True)
class Settings:
    widths: tuple[int, ...] = (32, 64, 128, 192, 384)
    depths: tuple[int, ...] = (2, 2, 2, 4, 2)
    attention_heads: tuple[int, ...] = (0, 0, 0, 8, 16)
    up_widths: tuple[int, ...] = (64, 64, 128, 192)
    window: int = 1024
    drop_path: float = 0.2
    splat_width: int = 128
    answers: Mapping[str, int] = field(default_factory=lambda: dict(ANSWERS))

    @property
    def attends(self) -> tuple[bool, ...]:
        return tuple(heads > 0 for heads in self.attention_heads)


READER = Settings()
LITEPT_S = Settings(
    widths=(36, 72, 144, 252, 504),
    depths=(2, 2, 2, 6, 2),
    attention_heads=(0, 0, 0, 14, 28),
    up_widths=(72, 72, 144, 252),
    drop_path=0.3,
)
BROWSER = Settings(
    widths=(24, 48, 96, 144, 288),
    attention_heads=(0, 0, 0, 6, 12),
    up_widths=(48, 48, 96, 144),
)


def multiply_neighbours(values: Tensor, weight: Tensor, table: Tensor) -> Tensor:
    count, width_in = values.shape
    width_out, offsets = weight.shape[0], table.shape[1]
    cube = weight.view(width_out, offsets, width_in)
    at_once = max(1, min(offsets, FORWARD_NUMBERS // (count * width_out)))
    answer = values.new_zeros(count, width_out)
    for part, columns in zip(
        cube.split(at_once, 1), table.split(at_once, 1), strict=True
    ):
        group = columns.shape[1]
        products = values.new_empty(count * group + 1, width_out)
        towards = part.permute(2, 1, 0).flatten(1)
        torch.mm(values, towards, out=products[:-1].view(count, -1))
        products[-1] = 0
        slots = columns * group + torch.arange(group, device=table.device).int()
        slots = torch.where(columns < count, slots, count * group)
        answer += F.embedding_bag(slots, products, mode="sum")
    return answer


class NeighbourProduct(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        values: Tensor,
        weight: Tensor,
        table: Tensor,
    ) -> Tensor:
        ctx.save_for_backward(values, weight, table)
        return multiply_neighbours(values, weight.to(values.dtype), table)

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx, gradient: Tensor
    ) -> tuple[Tensor, Tensor, None]:
        values, weight, table = ctx.saved_tensors
        offsets = table.shape[1]
        width_in, width_out = values.shape[1], gradient.shape[1]
        cube = weight.view(width_out, offsets, width_in).to(gradient.dtype)
        back = cube.flip(1).transpose(0, 1).flatten(0, 1)
        padded = torch.cat([gradient, gradient.new_zeros(1, width_out)])
        change = weight.new_zeros(width_in, offsets * width_out)
        answers = []
        rows = max(1, BACKWARD_NUMBERS // (offsets * width_out))
        for part, own in zip(table.split(rows), values.split(rows), strict=True):
            around = padded[part].flatten(1)
            answers.append(around @ back)
            change += own.T @ around
        change = change.view(width_in, offsets, width_out).flip(1)
        return torch.cat(answers), change.permute(2, 1, 0).flatten(1), None


class SparseConvolution(nn.Linear):
    def __init__(
        self, width_in: int, width_out: int, reach: int = 1, bias: bool = True
    ) -> None:
        super().__init__((2 * reach + 1) ** 3 * width_in, width_out, bias)

    def forward(self, values: Tensor, neighbours: Neighbours) -> Tensor:
        kind = values.device.type
        if torch.is_autocast_enabled(kind):
            values = values.to(torch.get_autocast_dtype(kind))
        if isinstance(neighbours, Tensor):
            product = NeighbourProduct.apply(values, self.weight, neighbours)
        else:
            from models.splat_reader.with_spconv import multiply_with_spconv

            product = multiply_with_spconv(values, self.weight, neighbours)
        return product if self.bias is None else product + self.bias.to(product.dtype)


def batch_norm(width: int) -> nn.BatchNorm1d:
    return nn.BatchNorm1d(width, eps=1e-3, momentum=0.01)


def pool(values: Tensor, parents: Tensor, count: int, how: str) -> Tensor:
    index = parents[:, None].expand_as(values)
    empty = values.new_zeros(count, values.shape[1])
    return empty.scatter_reduce(0, index, values, how, include_self=False)


class ConvolutionBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.convolution = SparseConvolution(width, width)
        self.mix = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, values: Tensor, stage: Stage) -> Tensor:
        return values + self.norm(self.mix(self.convolution(values, stage.neighbours)))


def rotate(values: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
    first, second = values.unflatten(-1, (3, 2, -1)).unbind(-2)
    turned = (first * cosine - second * sine, second * cosine + first * sine)
    return torch.stack(turned, -2).flatten(-3).to(values.dtype)


class Attention(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.enter = nn.Linear(width, 3 * width)
        self.leave = nn.Linear(width, width)
        per_axis = width // heads // 3
        powers = torch.arange(0, per_axis, 2) / per_axis
        self.register_buffer("frequencies", ROTARY_BASE**-powers, persistent=False)

    def forward(self, values: Tensor, stage: Stage, curve_number: int) -> Tensor:
        curve = stage.curves[curve_number]
        angles = stage.cells[:, None, :, None] * self.frequencies
        cosine, sine = angles.cos(), angles.sin()
        parts = self.enter(values).unflatten(-1, (3, self.heads, -1)).unbind(1)
        query, key, value = (
            rotate(parts[0], cosine, sine),
            rotate(parts[1], cosine, sine),
            parts[2],
        )
        answers = F.scaled_dot_product_attention(
            *(part[curve.window_rows].transpose(1, 2) for part in (query, key, value)),
            attn_mask=stage.filled,
        )
        return self.leave(
            answers.transpose(1, 2).flatten(0, 1).flatten(1)[curve.answer_slots]
        )


class AttentionBlock(nn.Module):
    def __init__(self, width: int, heads: int, drop_path: float, curve: int) -> None:
        super().__init__()
        self.enter_norm = nn.LayerNorm(width)
        self.attention_norm = nn.LayerNorm(width)
        self.attention = Attention(width, heads)
        self.mix_norm = nn.LayerNorm(width)
        self.mix = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.drop_path = drop_path
        self.curve = curve

    def forward(self, values: Tensor, stage: Stage) -> Tensor:
        values = self.enter_norm(values)
        change = self.attention(self.attention_norm(values), stage, self.curve)
        values = values + self.drop_rows(change)
        return values + self.drop_rows(self.mix(self.mix_norm(values)))

    def drop_rows(self, change: Tensor) -> Tensor:
        if not self.training or self.drop_path == 0:
            return change
        kept = torch.rand(len(change), 1, device=change.device) >= self.drop_path
        return change * kept / (1 - self.drop_path)


class Down(nn.Module):
    def __init__(self, width_in: int, width_out: int) -> None:
        super().__init__()
        self.mix = nn.Linear(width_in, width_out)
        self.norm = batch_norm(width_out)

    def forward(self, values: Tensor, stage: Stage) -> Tensor:
        pooled = pool(self.mix(values), stage.parents, len(stage.cells), "amax")
        return F.gelu(self.norm(pooled))


class Up(nn.Module):
    def __init__(self, fine: int, coarse: int, width: int) -> None:
        super().__init__()
        self.from_fine = nn.Sequential(
            nn.Linear(fine, width), batch_norm(width), nn.GELU()
        )
        self.from_coarse = nn.Sequential(
            nn.Linear(coarse, width), batch_norm(width), nn.GELU()
        )

    def forward(self, fine: Tensor, coarse: Tensor, parents: Tensor) -> Tensor:
        return self.from_fine(fine) + self.from_coarse(coarse)[parents]


class Trunk(nn.Module):
    def __init__(self, settings: Settings) -> None:
        super().__init__()
        widths, depths = settings.widths, settings.depths
        drops = torch.linspace(0, settings.drop_path, sum(depths)).split(depths)
        self.blocks = nn.ModuleList(
            nn.ModuleList(
                AttentionBlock(width, heads, float(drop), number % 4)
                if heads
                else ConvolutionBlock(width)
                for number, drop in enumerate(stage_drops)
            )
            for width, heads, stage_drops in zip(
                widths, settings.attention_heads, drops, strict=True
            )
        )
        self.downs = nn.ModuleList(map(Down, widths[:-1], widths[1:]))
        coarse_widths = (*settings.up_widths[1:], widths[-1])
        self.ups = nn.ModuleList(
            map(Up, widths[:-1], coarse_widths, settings.up_widths)
        )

    def forward(self, values: Tensor, stages: tuple[Stage, ...]) -> Tensor:
        finer = []
        for depth, stage in enumerate(stages):
            if depth:
                finer.append(values)
                values = self.downs[depth - 1](values, stage)
            for block in self.blocks[depth]:
                values = block(values, stage)
        for up, stage in zip(reversed(self.ups), reversed(stages[1:]), strict=True):
            values = up(finer.pop(), values, stage.parents)
        return values


class SplatNorm(nn.LayerNorm):
    def forward(self, values: Tensor) -> Tensor:
        weight, bias = self.weight.to(values.dtype), self.bias.to(values.dtype)
        with torch.autocast(values.device.type, enabled=False):
            return F.layer_norm(values, self.normalized_shape, weight, bias, self.eps)


def splat_layers(*widths: int) -> nn.Sequential:
    return nn.Sequential(
        *(
            layer
            for width_in, width_out in pairwise(widths)
            for layer in (
                nn.Linear(width_in, width_out),
                SplatNorm(width_out),
                nn.GELU(),
            )
        )
    )


class SplatReader(nn.Module):
    def __init__(self, settings: Settings = READER) -> None:
        super().__init__()
        width, splat_width = settings.widths[0], settings.splat_width
        self.stem = splat_layers(INPUT_NUMBERS, width, width)
        self.gather = nn.Sequential(
            nn.Linear(2 * width, width), batch_norm(width), nn.GELU()
        )
        self.trunk = Trunk(settings)
        self.spread = splat_layers(
            settings.up_widths[0] + width, splat_width, splat_width
        )
        self.heads = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(splat_width, splat_width),
                    nn.GELU(),
                    nn.Linear(splat_width, count),
                )
                for name, count in settings.answers.items()
            }
        )
        for head in self.heads.values():
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def read(self, splats: Tensor, stages: tuple[Stage, ...]) -> Tensor:
        count = len(stages[0].cells)
        splats = splats.to(torch.promote_types(splats.dtype, torch.float32))
        pooled = [
            pool(splats, stages[0].parents, count, how) for how in ("mean", "amax")
        ]
        return self.trunk(self.gather(torch.cat(pooled, 1)), stages)

    def answer(
        self, splats: Tensor, voxels: Tensor, parents: Tensor
    ) -> dict[str, Tensor]:
        spread = self.spread(torch.cat([voxels[parents], splats], 1))
        return {name: head(spread) for name, head in self.heads.items()}

    def forward(self, numbers: Tensor, stages: tuple[Stage, ...]) -> dict[str, Tensor]:
        splats = self.stem(numbers)
        return self.answer(splats, self.read(splats, stages), stages[0].parents)
