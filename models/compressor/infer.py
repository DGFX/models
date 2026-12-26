import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import pad

from models.compressor.correct import Targets, correct, draw_targets
from models.compressor.drawings import BROWSER
from models.compressor.exam import Exam, Scores, draw, evenly, grade
from models.compressor.floaters import needed_floaters
from models.compressor.palette import measure_outlook, pack
from models.compressor.sog import Packed, sog_files, write_sog
from models.compressor.thin import BY_VIEWS, Thinned, thin_out
from models.compressor.tool import rows_without_floaters
from models.compressor.views import measure_room, pick_cameras
from shared.cameras import Camera
from shared.converter import read_splat, write_splat
from shared.renderer import SplatTensors, to_tensors
from shared.splats import Splat, build_splat

CAMERAS = 768
GLANCES = 128
CHECKS = 8


@dataclass(frozen=True)
class Settings:
    splats: int | None = None
    steps: int = 1000
    is_dropping_floaters: bool = True


@dataclass
class Clock:
    seconds: dict[str, float] = field(default_factory=dict)
    memory_gib: dict[str, float] = field(default_factory=dict)

    @contextmanager
    def step(self, name: str) -> Generator[None]:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        yield
        torch.cuda.synchronize()
        spent = self.seconds.get(name, 0) + time.monotonic() - started
        self.seconds[name] = round(spent, 2)
        self.memory_gib[name] = round(torch.cuda.max_memory_allocated() / 2**30, 2)


@dataclass(frozen=True)
class Scene:
    wanted: SplatTensors
    is_wanted: Tensor
    cameras: list[Camera]


@dataclass(frozen=True)
class Report:
    given: int
    without_floaters: int
    written: int
    files: dict[str, Path]
    scores: dict[str, Scores]
    clock: Clock


def tensors_of(splat: Splat) -> SplatTensors:
    splats = to_tensors(splat)
    harmonics = splats.harmonics
    if harmonics.shape[1] == 1:
        harmonics = pad(harmonics, (0, 0, 0, 3))
    return replace(splats, opacities=splats.opacities.clamp(max=1), harmonics=harmonics)


def flag_all_but(kept: np.ndarray, count: int) -> Tensor:
    is_flagged = np.ones(count, dtype=bool)
    is_flagged[kept] = False
    return torch.from_numpy(is_flagged).cuda()


def look_around(
    given: SplatTensors,
    is_flagged: Tensor,
    clock: Clock,
    cameras: list[Camera] | None = None,
) -> Scene:
    random = torch.Generator("cuda").manual_seed(0)
    with clock.step("pick cameras"):
        trusted = given.pick(~is_flagged)
        room = measure_room(trusted)
        cameras = cameras or pick_cameras(trusted, room, CAMERAS + CHECKS, random)
    with clock.step("check floaters"):
        is_needed = needed_floaters(given, is_flagged, evenly(cameras, GLANCES))
        is_wanted = ~is_flagged | is_needed
        wanted = given.pick(is_wanted)
    return Scene(wanted, is_wanted, cameras)


def thin(
    scene: Scene,
    splats: SplatTensors,
    count: int,
    clock: Clock,
    thinning: str = BY_VIEWS,
) -> Thinned:
    random = torch.Generator("cuda").manual_seed(0)
    with clock.step("thin"):
        return thin_out(splats, scene.cameras, count, random, thinning)


def draft(scene: Scene, thinned: Thinned, clock: Clock) -> Packed:
    random = torch.Generator("cuda").manual_seed(0)
    splats, weights = thinned
    with clock.step("palette"):
        outlook = measure_outlook(splats, evenly(scene.cameras, GLANCES))
        return pack(splats, weights, outlook, random)


def targets_of(scene: Scene, steps: int, clock: Clock) -> Targets:
    with clock.step("draw targets"):
        return draw_targets(scene.wanted, evenly(scene.cameras, steps))


def corrected(start: Packed, targets: Targets, steps: int, clock: Clock) -> Packed:
    with clock.step("correct"):
        packed = correct(start, targets, steps)
        return packed.rows(packed.is_visible())


@torch.no_grad()
def plain_splat(packed: Packed) -> Splat:
    splats = packed.splats()
    return build_splat(
        splats.positions.cpu().numpy(),
        splats.sizes.log().cpu().numpy(),
        splats.rotations.cpu().numpy(),
        splats.opacities.clamp(1e-6, 1 - 1e-6).logit().cpu().numpy(),
        splats.harmonics.cpu().numpy(),
    ).with_drawing(splats.trained_with)


def write_files(packed: Packed, folder: Path, clock: Clock) -> dict[str, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    files = {
        "SOG v3": folder / "v3.sog",
        "SOG v2": folder / "v2.sog",
        "SPZ v4": folder / "v4.spz",
    }
    with clock.step("write SOG v3"):
        write_sog(files["SOG v3"], sog_files(packed))
    with clock.step("write SOG v2"):
        write_sog(files["SOG v2"], sog_files(packed, version=2))
    with clock.step("write SPZ v4"):
        write_splat(files["SPZ v4"], plain_splat(packed))
    return files


def compress(source: Path, folder: Path, settings: Settings) -> Report:
    clock = Clock()
    with clock.step("read"):
        table = read_splat(source)
        given = tensors_of(table)
        is_flagged = torch.zeros(len(table), dtype=torch.bool, device="cuda")
    if settings.is_dropping_floaters:
        with clock.step("find floaters"):
            is_flagged = flag_all_but(rows_without_floaters(table), len(table))
    scene = look_around(given, is_flagged, clock)
    cameras = list(scene.cameras)
    checks = cameras[:: CAMERAS // CHECKS + 1]
    del cameras[:: CAMERAS // CHECKS + 1]
    scene = replace(scene, cameras=cameras)
    most = len(scene.wanted.positions)
    count = min(settings.splats or most, most)
    packed = draft(scene, thin(scene, scene.wanted, count, clock), clock)
    if settings.steps:
        targets = targets_of(scene, settings.steps, clock)
        packed = corrected(packed, targets, settings.steps, clock)
    files = write_files(packed, folder, clock)
    with clock.step("read back and measure"):
        exam = Exam(checks, {BROWSER: draw(scene.wanted, checks, BROWSER)})
        scores = {}
        for name, file in files.items():
            drawn = draw(to_tensors(read_splat(file)), checks, BROWSER)
            scores[name] = grade(drawn, exam, BROWSER)["renders"]
    return Report(
        given=len(table),
        without_floaters=len(scene.wanted.positions),
        written=len(packed),
        files=files,
        scores=scores,
        clock=clock,
    )
