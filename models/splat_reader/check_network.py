import math
import sys
import types
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from models.splat_reader.grid import (
    Stage,
    build_stages,
    hilbert_code,
    neighbour_table,
    z_code,
)
from models.splat_reader.inputs import Scene, prepare
from models.splat_reader.network import (
    BROWSER,
    INPUT_NUMBERS,
    LITEPT_S,
    READER,
    SparseConvolution,
    SplatReader,
    Trunk,
    batch_norm,
    pool,
)
from shared.checks import Checks

ROUNDING = 1e-5


class VoxelStem(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.convolution = SparseConvolution(INPUT_NUMBERS, width, reach=2, bias=False)
        self.norm = batch_norm(width)

    def forward(self, voxels: Tensor, table: Tensor) -> Tensor:
        return nn.functional.gelu(self.norm(self.convolution(voxels, table)))


class LitePTCopy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = VoxelStem(LITEPT_S.widths[0])
        self.trunk = Trunk(LITEPT_S)

    def forward(self, voxels: Tensor, stages: tuple[Stage, ...]) -> Tensor:
        table = neighbour_table(stages[0].cells, stages[0].crops, 2)
        return self.trunk(self.stem(voxels, table), stages)


def exact_attention(
    packed: Tensor,
    bounds: Tensor,
    max_seqlen: int,
    dropout_p: float,
    softmax_scale: float,
) -> Tensor:
    answers = []
    for begin, end in pairwise(bounds.tolist()):
        query, key, value = packed[begin:end].transpose(0, 2).unbind(1)
        weights = (query @ key.transpose(1, 2) * softmax_scale).softmax(-1)
        answers.append((weights @ value).transpose(0, 1))
    return torch.cat(answers)


def load_litept(folder: Path) -> types.ModuleType:
    stand_in = types.ModuleType("flash_attn")
    stand_in.__dict__["flash_attn_varlen_qkvpacked_func"] = exact_attention
    sys.modules["flash_attn"] = stand_in
    sys.path.insert(0, str(folder))
    import litept.model

    return litept.model


def our_name(name: str) -> str:
    head, *rest = name.split(".")
    tail = rest[-1]
    if head == "embedding":
        return f"stem.{'convolution' if rest[1] == 'conv' else 'norm'}.{tail}"
    stage = int(rest[0][3:])
    if head == "dec":
        side = "from_coarse" if rest[2] == "proj" else "from_fine"
        return f"trunk.ups.{stage}.{side}.{rest[3]}.{tail}"
    if rest[1] == "down":
        return (
            f"trunk.downs.{stage - 1}.{'mix' if rest[2] == 'proj' else 'norm'}.{tail}"
        )
    part = {
        "conv.0": "convolution",
        "conv.1": "mix",
        "conv.2": "norm",
        "norm0.0": "enter_norm",
        "norm1.0": "attention_norm",
        "attn.qkv": "attention.enter",
        "attn.proj": "attention.leave",
        "norm2.0": "mix_norm",
        "mlp.0.fc1": "mix.0",
        "mlp.0.fc2": "mix.2",
    }[".".join(rest[2:-1])]
    return f"trunk.blocks.{stage}.{rest[1][5:]}.{part}.{tail}"


def in_our_layout(named: Iterable[tuple[str, Tensor]]) -> dict[str, Tensor]:
    return {
        our_name(name): value.flatten(1) if value.dim() == 5 else value
        for name, value in named
    }


@contextmanager
def full_precision_attention() -> Generator[None]:
    half = torch.Tensor.half
    torch.Tensor.half = lambda values: values
    try:
        yield
    finally:
        torch.Tensor.half = half


def watch(
    modules: dict[str, nn.Module], read: Callable[..., Tensor]
) -> dict[str, Tensor]:
    seen: dict[str, Tensor] = {}
    for name, module in modules.items():
        module.register_forward_hook(
            lambda _, __, output, name=name: seen.update(
                {name: read(output).detach().cpu()}
            )
        )
    return seen


def their_layers(model: nn.Module) -> dict[str, nn.Module]:
    layers = {"stem": model.embedding}
    for stage, part in enumerate(model.enc._modules.values()):
        for name, module in part._modules.items():
            layers[f"stage {stage} {name}"] = module
    for name, part in model.dec._modules.items():
        layers[f"up {name[3:]}"] = part.up
    return layers


def our_layers(model: LitePTCopy) -> dict[str, nn.Module]:
    layers: dict[str, nn.Module] = {"stem": model.stem}
    for stage, blocks in enumerate(model.trunk.blocks):
        if stage:
            layers[f"stage {stage} down"] = model.trunk.downs[stage - 1]
        layers |= {
            f"stage {stage} block{number}": block for number, block in enumerate(blocks)
        }
    return layers | {f"up {stage}": up for stage, up in enumerate(model.trunk.ups)}


def difference(left: Tensor, right: Tensor) -> float:
    return float((left.double() - right.double()).norm() / right.double().norm())


def largest_difference(left: Tensor, right: Tensor) -> float:
    return float((left.double() - right.double()).abs().max() / right.double().std())


def compare_with_litept(
    voxels: Tensor,
    cells: Tensor,
    crops: Tensor,
    folder: Path,
    checks: Checks,
    in_64_bits: bool,
) -> None:
    litept = load_litept(folder)
    torch.manual_seed(0)
    theirs = litept.LitePT(
        in_channels=INPUT_NUMBERS, drop_path=0.0, shuffle_orders=False
    )
    for module in theirs.modules():
        if isinstance(module, litept.GridPooling):
            module.shuffle_orders = False
    theirs = theirs.to(voxels.device)
    ours = LitePTCopy().to(voxels.device)
    missing = ours.load_state_dict(
        in_our_layout(theirs.state_dict().items()), strict=True
    )
    checks.expect(
        not any(missing), "every weight of LitePT-S has one place in our network"
    )
    count = sum(part.numel() for part in ours.parameters())
    checks.expect(
        count == sum(part.numel() for part in theirs.parameters()),
        f"both have {count:,} weights",
    )
    stages = build_stages(cells, crops, LITEPT_S.attends, LITEPT_S.window)
    checks.expect(
        torch.equal(stages[0].cells, cells),
        "our first stage keeps the voxels in the given order",
    )
    print("voxels per stage", [len(stage.cells) for stage in stages])

    def run_theirs() -> Tensor:
        data = {
            "feat": voxels,
            "coord": cells.float(),
            "grid_coord": cells,
            "batch": crops,
        }
        return theirs(data).feat

    their_outputs = watch(their_layers(theirs), lambda output: output.feat)
    our_outputs = watch(our_layers(ours), lambda output: output)
    theirs.eval(), ours.eval()
    with torch.no_grad():
        run_theirs()
        rounded = dict(their_outputs)
        with full_precision_attention():
            run_theirs()
        ours(voxels, stages)
        single = dict(our_outputs)
        if in_64_bits:
            ours.double()(voxels.double(), stages)
    print("| Layer | LitePT to ours | largest | with 16-bit attention | our rounding |")
    print("|---|---|---|---|---|")
    for name, exact in their_outputs.items():
        apart = difference(exact, single[name])
        own = difference(single[name], our_outputs[name]) if in_64_bits else 0
        print(
            f"| {name} | {apart:.1e} | {largest_difference(exact, single[name]):.1e}"
            f" | {difference(rounded[name], single[name]):.1e}"
            f" | {f'{own:.1e}' if in_64_bits else 'not measured'} |"
        )
        checks.expect(apart < ROUNDING, f"{name} agrees up to rounding")


def layer_gradient(gradients: dict[str, Tensor], layer: str) -> Tensor:
    parts = [f"{layer}.weight", f"{layer}.bias"]
    return torch.cat([gradients[part].flatten() for part in parts if part in gradients])


def compare_gradients(
    voxels: Tensor, cells: Tensor, crops: Tensor, folder: Path, checks: Checks
) -> None:
    litept = load_litept(folder)
    torch.manual_seed(1)
    theirs = litept.LitePT(
        in_channels=INPUT_NUMBERS, drop_path=0.0, shuffle_orders=False
    )
    for module in theirs.modules():
        if isinstance(module, litept.GridPooling):
            module.shuffle_orders = False
    theirs = theirs.to(voxels.device).train()
    ours = LitePTCopy().to(voxels.device).train()
    for block in ours.trunk.modules():
        if hasattr(block, "drop_path"):
            block.drop_path = 0.0
    ours.load_state_dict(in_our_layout(theirs.state_dict().items()))
    stages = build_stages(cells, crops, LITEPT_S.attends, LITEPT_S.window)
    goal = torch.randn(len(cells), LITEPT_S.up_widths[0], device=voxels.device)
    data = {"feat": voxels, "coord": cells.float(), "grid_coord": cells, "batch": crops}
    with full_precision_attention():
        (theirs(data).feat * goal).mean().backward()
    (ours(voxels, stages) * goal).mean().backward()
    their_gradients = in_our_layout(
        (name, part.grad) for name, part in theirs.named_parameters()
    )
    our_gradients = {name: part.grad for name, part in ours.named_parameters()}
    layers = {name.rpartition(".")[0] for name in our_gradients}
    worst = max(
        (
            difference(
                layer_gradient(our_gradients, layer),
                layer_gradient(their_gradients, layer),
            ),
            layer,
        )
        for layer in layers
    )
    checks.expect(
        worst[0] < 1e-3,
        f"the gradients of all {len(layers)} layers with weights agree, "
        f"the worst one is {worst[1]} ({worst[0]:.1e})",
    )
    buffers = in_our_layout(theirs.named_buffers())
    worst_buffer = max(
        difference(value, buffers[name])
        for name, value in ours.named_buffers()
        if name in buffers and value.is_floating_point()
    )
    checks.expect(
        worst_buffer < ROUNDING, f"the running means agree ({worst_buffer:.1e})"
    )


def compare_with_spconv(cells: Tensor, crops: Tensor, checks: Checks) -> None:
    from models.splat_reader.with_spconv import spconv_table

    torch.manual_seed(3)
    for width_in, width_out in ((32, 32), (64, 64)):
        layer = SparseConvolution(width_in, width_out, bias=False).to(cells.device)
        start = torch.randn(len(cells), width_in, device=cells.device)
        goal = torch.randn(len(cells), width_out, device=cells.device)
        found = []
        for table in (neighbour_table(cells, crops), spconv_table(cells, crops)):
            values = start.clone().requires_grad_()
            layer.zero_grad()
            answer = layer(values, table)
            (answer * goal).sum().backward()
            found.append((answer.detach(), values.grad, layer.weight.grad.clone()))
        for name, plain, theirs in zip(
            ("output", "gradient of the values", "gradient of the weights"),
            *found,
            strict=True,
        ):
            apart = difference(plain, theirs)
            checks.expect(
                apart < ROUNDING,
                f"plain and spconv layer, {len(cells):,} voxels, {width_in} to "
                f"{width_out} numbers, same {name} ({apart:.1e})",
            )


def compare_curves(cells: Tensor, folder: Path, checks: Checks) -> None:
    load_litept(folder)
    from litept.serialization import encode

    bits = (int(cells.max()) + 1).bit_length()
    swapped = cells[:, [1, 0, 2]]
    ours = {
        "z": z_code(cells),
        "z-trans": z_code(swapped),
        "hilbert": hilbert_code(cells, bits),
        "hilbert-trans": hilbert_code(swapped, bits),
    }
    for name, code in ours.items():
        same = torch.equal(code, encode(cells, None, bits, order=name))
        checks.expect(
            same, f"curve {name} gives the same {len(cells):,} codes as LitePT"
        )


def slow_layer(row: np.ndarray, layer: nn.Module) -> np.ndarray:
    if isinstance(layer, nn.Sequential):
        for part in layer:
            row = slow_layer(row, part)
        return row
    if isinstance(layer, nn.Linear):
        weight, bias = layer.weight.detach().numpy(), layer.bias.detach().numpy()
        return np.array(
            [
                sum(weight[i, j] * row[j] for j in range(len(row))) + bias[i]
                for i in range(len(bias))
            ]
        )
    if isinstance(layer, nn.GELU):
        return np.array([x * 0.5 * (1 + math.erf(x / math.sqrt(2))) for x in row])
    scale, shift = layer.weight.detach().numpy(), layer.bias.detach().numpy()
    if isinstance(layer, nn.LayerNorm):
        mean = sum(row) / len(row)
        variance = sum((x - mean) ** 2 for x in row) / len(row)
        return (row - mean) / math.sqrt(variance + layer.eps) * scale + shift
    mean, variance = layer.running_mean.numpy(), layer.running_var.numpy()
    return (row - mean) / np.sqrt(variance + layer.eps) * scale + shift


def check_own_parts(
    numbers: Tensor, stages: tuple[Stage, ...], crops: Tensor, checks: Checks
) -> None:
    torch.manual_seed(2)
    model = SplatReader().double()
    for head in model.heads.values():
        nn.init.normal_(head[-1].weight)
        nn.init.normal_(head[-1].bias)
    for module in model.modules():
        if isinstance(module, nn.BatchNorm1d):
            nn.init.normal_(module.running_mean)
            nn.init.uniform_(module.running_var, 0.5, 2)
    model.eval()
    numbers = numbers.double()
    cells = stages[0].cells[stages[0].parents]
    caught: dict[str, Tensor] = {}
    model.gather.register_forward_hook(
        lambda _, __, output: caught.update(voxels=output)
    )
    model.trunk.register_forward_hook(lambda _, __, output: caught.update(trunk=output))
    with torch.no_grad():
        fast = model(numbers, stages)

    stems = [slow_layer(row, model.stem) for row in numbers.numpy()]
    members: dict[tuple[int, ...], list[int]] = {}
    for row, (crop, cell) in enumerate(
        zip(crops.tolist(), cells.tolist(), strict=True)
    ):
        members.setdefault((crop, *cell), []).append(row)
    order = sorted(members)
    pooled = []
    for place in order:
        own = [stems[row] for row in members[place]]
        mean = sum(own) / len(own)
        largest = np.array([max(row[k] for row in own) for k in range(len(own[0]))])
        pooled.append(slow_layer(np.concatenate([mean, largest]), model.gather))
    crowd = max(len(rows) for rows in members.values())
    checks.expect(
        [tuple(cell) for cell in stages[0].cells.tolist()]
        == [place[1:] for place in order],
        f"{len(numbers)} splats fall into the same {len(order)} voxels, up to {crowd} in one",
    )
    error = float((caught["voxels"] - torch.tensor(np.array(pooled))).abs().max())
    checks.expect(
        error < 1e-10,
        f"splat stem and pooling equal the slow calculation ({error:.1e})",
    )

    voxel_of = {
        row: number for number, place in enumerate(order) for row in members[place]
    }
    trunk = caught["trunk"].numpy()
    worst = 0.0
    for row in range(len(numbers)):
        spread = slow_layer(
            np.concatenate([trunk[voxel_of[row]], stems[row]]), model.spread
        )
        for name, head in model.heads.items():
            worst = max(
                worst,
                float(np.abs(slow_layer(spread, head) - fast[name][row].numpy()).max()),
            )
    checks.expect(
        worst < 1e-10,
        f"voxel to splat and heads equal the slow calculation ({worst:.1e})",
    )


def count_weights(checks: Checks) -> None:
    for name, settings, expected in (
        ("ours", READER, 6.98),
        ("browser", BROWSER, 3.94),
    ):
        model = SplatReader(settings)
        trunk = sum(part.numel() for part in model.trunk.parameters())
        total = sum(part.numel() for part in model.parameters())
        checks.expect(
            abs(total / 1e6 - expected) < 0.1,
            f"{name}: {total:,} weights, {trunk:,} in the trunk",
        )


def ball_of(scene: Scene, middle: Tensor, count: int) -> Tensor:
    return (scene.splats.position - middle).norm(dim=1).argsort()[:count]


def numbers_of(
    scene: Scene, pieces: list[Tensor]
) -> tuple[Tensor, tuple[Stage, ...], Tensor]:
    rows = torch.cat(pieces)
    crops = torch.cat(
        [torch.full_like(piece, number) for number, piece in enumerate(pieces)]
    )
    knots = scene.knots.expand(len(pieces), -1, -1)
    splats, distance = scene.splats[rows], scene.distance[rows]
    return *prepare(splats, crops, distance, knots, READER), crops


def check_against_litept(scene: Scene, folder: Path, checks: Checks) -> None:
    near = scene.splats.position.norm(dim=1) < 40
    middle = scene.splats.position[(scene.splats.opacity * near).argmax()]
    small = [ball_of(scene, middle, count) for count in (150_000, 9_000)]
    everything = torch.arange(len(scene.splats), device=middle.device)
    for pieces, in_64_bits in (([everything, *small], False), (small, True)):
        numbers, stages, _ = numbers_of(scene, pieces)
        cells, crops = stages[0].cells, stages[0].crops
        voxels = pool(numbers, stages[0].parents, len(cells), "mean")
        print(f"{[len(piece) for piece in pieces]} splats, {len(cells):,} voxels")
        if in_64_bits:
            compare_gradients(voxels, cells, crops, folder, checks)
        else:
            compare_curves(cells, folder, checks)
            compare_with_spconv(cells, crops, checks)
        torch.cuda.empty_cache()
        compare_with_litept(voxels, cells, crops, folder, checks, in_64_bits)
        torch.cuda.empty_cache()


def check_slowly(scene: Scene, checks: Checks) -> None:
    count_weights(checks)
    numbers, stages, _ = numbers_of(
        scene, [torch.arange(len(scene.splats), device=scene.rows.device)]
    )
    voxels = stages[0].parents
    crowded = torch.bincount(voxels)[voxels].argmax()
    near = ball_of(scene, scene.splats.position[crowded], 1200)
    numbers, stages, crops = numbers_of(scene, [near[:200], near[1000:]])
    check_own_parts(numbers, stages, crops, checks)
