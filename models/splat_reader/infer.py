from collections.abc import Callable, Iterator

import torch
from torch import Tensor

from models.splat_reader.grid import Neighbours, neighbour_table
from models.splat_reader.inputs import BROKEN_NUMBERS, is_broken, prepare, read_scene
from models.splat_reader.network import Settings, SplatReader

WHOLE_SCENE = 4_000_000
TILE = 1_000_000
MARGIN = 0.1
ROWS_AT_ONCE = 1_000_000


def cut_into_tiles(position: Tensor, largest: int) -> Iterator[Tensor]:
    waiting = [torch.arange(len(position), device=position.device)]
    while waiting:
        rows = waiting.pop()
        if len(rows) <= largest:
            yield rows
            continue
        own = position[rows]
        axis = int((own.amax(0) - own.amin(0)).argmax())
        order = own[:, axis].argsort()
        waiting += [rows[half] for half in order.chunk(2)]


def rows_around(position: Tensor, tile: Tensor) -> Tensor:
    low, high = position[tile].amin(0), position[tile].amax(0)
    margin = MARGIN * (high - low)
    inside = ((position >= low - margin) & (position <= high + margin)).all(1)
    return inside.nonzero()[:, 0]


@torch.no_grad()
def answer_splats(
    model: SplatReader,
    settings: Settings,
    position: Tensor,
    log_size: Tensor,
    rotation: Tensor,
    opacity: Tensor,
    harmonics: Tensor,
    whole_scene: int = WHOLE_SCENE,
    tile_size: int = TILE,
    precision: torch.dtype = torch.float16,
    find_neighbours: Callable[[Tensor, Tensor], Neighbours] = neighbour_table,
) -> tuple[dict[str, Tensor], Tensor]:
    arrays = (position, log_size, rotation, opacity, harmonics)
    answers = {
        name: torch.full((len(position), width), torch.nan)
        for name, width in settings.answers.items()
    }
    broken = is_broken(*arrays)
    if broken.all():
        return answers, torch.full_like(broken, BROKEN_NUMBERS, dtype=torch.uint8)
    scene = read_scene(*arrays)
    places, rows_of_file = scene.splats.position, scene.rows.cpu()
    largest = len(places) if len(places) <= whole_scene else tile_size
    for tile in cut_into_tiles(places, largest):
        rows = rows_around(places, tile)
        numbers, stages = prepare(
            scene.splats[rows],
            torch.zeros_like(rows),
            scene.distance[rows],
            scene.knots[None],
            settings,
            find_neighbours,
        )
        is_core = torch.zeros(len(places), dtype=torch.bool, device=places.device)
        is_core[tile] = True
        core = is_core[rows].nonzero()[:, 0]
        with torch.autocast(places.device.type, precision):
            stems = torch.cat(
                [model.stem(part) for part in numbers.split(ROWS_AT_ONCE)]
            )
            voxels = model.read(stems, stages)
            for part in core.split(ROWS_AT_ONCE):
                found = model.answer(stems[part], voxels, stages[0].parents[part])
                for name, values in found.items():
                    answers[name][rows_of_file[rows[part].cpu()]] = values.float().cpu()
    return answers, scene.states
