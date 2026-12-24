import math
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

from models.fill_and_repair.pairs import list_pairs, read_pair, to_tensor
from models.fill_and_repair.protect import protect
from shared.checks import Checks


@dataclass(frozen=True)
class Planted:
    """A known mistake that we put into a picture ourselves."""

    name: str
    zoom: float = 1
    shift: tuple[float, float] = (0, 0)
    gain: tuple[float, float, float] = (1, 1, 1)
    offset: tuple[float, float, float] = (0, 0, 0)
    bend: float = 0
    turn: float = 0
    worse: bool = False
    expected: str = "use"

    def put_into(self, photo: Image.Image) -> Image.Image:
        """Pillow moves the pixels here, so our own code does not check itself."""
        side, edge = photo.width, 64
        rim = ((edge, edge), (edge, edge), (0, 0))
        wide = Image.fromarray(np.pad(np.asarray(photo), rim, mode="reflect"))
        smooth = Image.Resampling.BICUBIC
        if self.bend:
            wide = wide.transform(wide.size, Image.Transform.MESH, self.mesh(), smooth)
        if self.turn:
            wide = wide.rotate(self.turn, smooth)
        middle, step = side / 2 + edge, 1 / self.zoom
        right, down = (middle - step * (middle + shift) for shift in self.shift)
        places = (step, 0, right, 0, step, down)
        wide = wide.transform(wide.size, Image.Transform.AFFINE, places, smooth)
        moved = wide.crop((edge, edge, edge + side, edge + side))
        values = np.asarray(moved) * np.array(self.gain) + np.array(self.offset)
        if self.worse:
            values += np.random.default_rng(0).normal(0, 3, values.shape)
        changed = Image.fromarray(values.round().clip(0, 255).astype(np.uint8))
        if self.worse:
            content = BytesIO()
            changed.filter(ImageFilter.GaussianBlur(0.8)).save(
                content, "jpeg", quality=50
            )
            changed = Image.open(content).convert("RGB")
        return changed

    def mesh(self) -> list[tuple[tuple[int, ...], tuple[float, ...]]]:
        def source(x: int, y: int) -> tuple[float, float]:
            return (
                x + self.bend * math.sin(2 * math.pi * y / 170),
                y + self.bend * math.sin(2 * math.pi * x / 130),
            )

        cells = []
        for y in range(0, 640, 16):
            for x in range(0, 640, 16):
                corners = ((x, y), (x, y + 16), (x + 16, y + 16), (x + 16, y))
                quad = tuple(value for corner in corners for value in source(*corner))
                cells.append(((x, y, x + 16, y + 16), quad))
        return cells


PLANTED = (
    Planted("nothing"),
    Planted("zoom 0.95", zoom=0.95),
    Planted("zoom 1.02", zoom=1.02),
    Planted("zoom 1.05", zoom=1.05),
    Planted("shift 3 right, 2 up", shift=(3, -2)),
    Planted("shift 12 left, 8 down", shift=(-12, 8)),
    Planted("colour +20, -12, +6", offset=(20, -12, 6)),
    Planted("contrast x1.2, x0.9, x0.8", gain=(1.2, 0.9, 0.8)),
    Planted(
        "zoom 1.02, shift 4 right, 3 up, both colours",
        zoom=1.02,
        shift=(4, -3),
        gain=(1.1, 0.95, 1.05),
        offset=(6, -4, 3),
    ),
    Planted(
        "the same, then noise, blur and JPEG",
        zoom=1.02,
        shift=(4, -3),
        gain=(1.1, 0.95, 1.05),
        offset=(6, -4, 3),
        worse=True,
    ),
    Planted("bent by 0.5 px", bend=0.5),
    Planted("bent by 3 px", bend=3, expected="refuse"),
    Planted("turned by 2 degrees", turn=2, expected="refuse"),
    Planted("shift 60 right", shift=(60, 0), expected="use or refuse"),
)


def check_measuring(root: Path) -> int:
    """Plants known mistakes in photos and compares them with what we measure.

    Returns how many checks failed. The numbers are the worst of all pictures that
    were not refused.
    """
    checks = Checks()
    pairs = [
        read_pair(*pair) for pair in list_pairs(root) if pair[1]["job"] == "repair"
    ]
    cpu = torch.device("cpu")

    def run(made: Image.Image, photo: Image.Image, mask: Image.Image) -> tuple:
        before, may_change = to_tensor(photo, cpu), to_tensor(mask, cpu) > 0
        finished, drift = protect(to_tensor(made, cpu) / 255, before, may_change)
        outside = ~may_change.expand(-1, 3, -1, -1)
        if not torch.equal(finished[outside], before[outside]):
            raise AssertionError("A pixel outside the mask changed.")
        return finished, drift

    print(
        "| Planted | Our position is off by (px) | Shift left (px) | "
        "Error inside as made | Error inside corrected | Refused |\n"
        "|---|---|---|---|---|---|"
    )
    for planted in PLANTED:
        position, left, as_made, corrected, refused = [], [], [], [], 0
        for number, pair in enumerate(pairs):
            photo, mask = pair.target, pair.mask
            # Inside the mask the model paints something new. Here it is another photo.
            new = pairs[(number + 1) % len(pairs)].target
            right_answer = Image.composite(new, photo, mask)
            made = planted.put_into(right_answer)
            finished, drift = run(made, photo, mask)
            if drift.do_not_use or drift.zoom is None or drift.shift is None:
                refused += 1
                continue
            across, down = (
                abs(measured - known)
                for measured, known in zip(drift.shift, planted.shift, strict=True)
            )
            # The largest mistake is in one of the corners.
            corner = abs(drift.zoom - planted.zoom) * photo.width / 2
            position.append(math.hypot(corner + across, corner + down))
            left.append(drift.shift_left or 0)
            inside = to_tensor(mask, cpu).expand(-1, 3, -1, -1) > 0
            goal = to_tensor(right_answer, cpu)[inside].float()
            as_made.append((to_tensor(made, cpu)[inside] - goal).abs().mean().item())
            corrected.append((finished[inside] - goal).abs().mean().item())
        right_count = {
            "use": refused == 0,
            "refuse": refused == len(pairs),
            "use or refuse": True,
        }
        worst = (max(numbers, default=0) for numbers in (position, left))
        errors = (max(numbers, default=0) for numbers in (as_made, corrected))
        checks.expect(
            right_count[planted.expected] and max(position, default=0) < 1,
            f"| {planted.name} | {' | '.join(f'{number:.2f}' for number in worst)} | "
            f"{' | '.join(f'{number:.1f}' for number in errors)} | "
            f"{refused} of {len(pairs)} |",
        )
    for name, make in (
        ("another photo", lambda number: pairs[(number + 1) % len(pairs)].target),
        ("plain grey", lambda number: Image.new("RGB", (512, 512), (128, 128, 128))),
    ):
        drifts = [
            run(make(number), pair.target, pair.mask)[1]
            for number, pair in enumerate(pairs)
        ]
        refused = sum(drift.do_not_use is not None for drift in drifts)
        checks.expect(
            refused == len(pairs), f"| {name} | | | | | {refused} of {len(pairs)} |"
        )
    print("Every pixel outside the masks is exactly the one of the photo.")
    return checks.failed
