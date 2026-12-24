import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

MOST_SHIFT_LEFT = 1.0
BLOCK = 64
SEARCH = 4


@dataclass(frozen=True)
class Drift:
    """What the model did to the part outside the mask, where nothing should change.

    `zoom` 1.02 means that everything came out 2% larger. `shift` is in pixels to
    the right and down, `colour_change` in steps of 255 for red, green and blue.
    Both were taken out of the picture. `shift_left` is what 90% of the blocks
    outside the mask stay under after that. All are None when nothing can be measured.
    """

    zoom: float | None
    shift: tuple[float, float] | None
    shift_left: float | None
    colour_change: tuple[float, float, float] | None
    do_not_use: str | None


def blur(picture: torch.Tensor, sigma: float) -> torch.Tensor:
    reach = math.ceil(3 * sigma)
    distance = torch.arange(-reach, reach + 1, device=picture.device)
    kernel = torch.exp(-(distance**2) / (2 * sigma**2))
    channels = picture.shape[1]
    across = (kernel / kernel.sum()).view(1, 1, 1, -1).expand(channels, -1, -1, -1)
    rows = F.conv2d(picture, across, padding=(0, reach), groups=channels)
    return F.conv2d(rows, across.mT, padding=(reach, 0), groups=channels)


def blur_known(
    picture: torch.Tensor, known: torch.Tensor, sigma: float
) -> torch.Tensor:
    return blur(picture * known, sigma) / blur(known, sigma).clamp_min(1e-4)


def fill_smoothly(picture: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
    """Fills what is not known with the colours around it, smoother further away."""
    average = (picture * known).sum((2, 3), keepdim=True) / known.sum().clamp_min(1)
    filled = average.expand_as(picture)
    for sigma in (64, 32, 16, 8):
        near = blur(known, sigma) > 0.02
        filled = torch.where(near, blur_known(picture, known, sigma), filled)
    return torch.where(known > 0, picture, filled)


def warp(picture: torch.Tensor, placement: torch.Tensor) -> torch.Tensor:
    zoom, right, down = placement
    zero = torch.zeros_like(zoom)
    rows = torch.stack([zoom, zero, right, zero, zoom, down]).view(1, 2, 3)
    places = F.affine_grid(rows, picture.shape, align_corners=False)
    return F.grid_sample(
        picture, places, mode="bicubic", padding_mode="border", align_corners=False
    )


def find_placement(
    made: torch.Tensor, original: torch.Tensor, known: torch.Tensor
) -> torch.Tensor:
    """Finds where the model put the picture: zoom about the centre, right and down.

    Right and down count in halves of the picture, so they mean the same at every
    size. The search goes from coarse to fine and corrects itself by Gauss-Newton.
    """
    placement = torch.tensor([1.0, 0.0, 0.0], device=made.device)
    for scale in (16, 8, 4, 2, 1):
        fully_known = (F.avg_pool2d(known, scale) > 0.999).float()
        inner = -F.max_pool2d(-fully_known, 3, stride=1, padding=1)
        if inner.sum() < 64:
            continue
        small_made = F.avg_pool2d(made, scale)
        small_original = F.avg_pool2d(original, scale)
        goal = small_original - blur_known(small_original, fully_known, 4)
        height, width = goal.shape[-2:]
        y = torch.linspace(1 / height - 1, 1 - 1 / height, height, device=made.device)
        x = torch.linspace(1 / width - 1, 1 - 1 / width, width, device=made.device)
        for _ in range(12):
            moved = warp(small_made, placement)
            moved = moved - blur_known(moved, fully_known, 4)
            gain = (inner * moved * goal).sum() / (inner * moved**2).sum().clamp_min(
                1e-9
            )
            down, right = torch.gradient((gain * moved + goal) / 2, dim=(-2, -1))
            down, right = down * height / 2, right * width / 2
            slopes = torch.stack(
                [right * x + down * y.view(-1, 1), right, down]
            ).flatten(1)
            miss = (gain * moved - goal).flatten()
            usual_miss = 1.5 * miss.abs()[inner.flatten() > 0].median()
            trust = inner.flatten() / (1 + (miss / (2 * usual_miss + 1e-6)) ** 2)
            matrix = (trust * slopes) @ slopes.T
            matrix += torch.eye(3, device=made.device) * (1e-3 * matrix.trace() + 1e-6)
            placement = placement - torch.linalg.solve(matrix, (trust * slopes) @ miss)
    return placement


def measure_shift_left(
    made: torch.Tensor, original: torch.Tensor, known: torch.Tensor
) -> tuple[float | None, str | None]:
    """Looks in blocks of 64 px how far the two pictures are still apart."""
    edge = (SEARCH,) * 4
    known = F.pad(known[..., SEARCH:-SEARCH, SEARCH:-SEARCH], edge)
    made = blur_known(made, known, 1) - blur_known(made, known, 8)
    original = blur_known(original, known, 1) - blur_known(original, known, 8)

    def average(picture: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(known * picture, BLOCK, BLOCK // 2).flatten()

    texture = average(original**2)
    share_known = average(known)
    steps = range(-SEARCH, SEARCH + 1)
    agreement = []
    for down in steps:
        for right in steps:
            moved = torch.roll(made, (-down, -right), (-2, -1))
            size = (texture * average(moved**2)).sqrt().clamp_min(1e-9)
            agreement.append(average(moved * original) / size)
    agreement = torch.stack(agreement).view(len(steps), len(steps), -1)
    best, place = agreement.flatten(0, 1).max(dim=0)
    blocks = torch.arange(len(best), device=best.device)
    down, right = place // len(steps), place % len(steps)

    def offset(line: torch.Tensor, peak: torch.Tensor) -> torch.Tensor:
        peak = peak.clamp(1, len(steps) - 2)
        before, top, after = (line[peak + step, blocks] for step in (-1, 0, 1))
        bend = (before - 2 * top + after).clamp_max(-1e-6)
        return peak + ((before - after) / (2 * bend)).clamp(-1, 1) - SEARCH

    distance = torch.hypot(
        offset(agreement[:, right, blocks], down),
        offset(agreement[down, :, blocks].T, right),
    )
    textured = (share_known > 0.5) & (texture > share_known * (2 / 255) ** 2)
    matching = textured & (best > 0.5)
    if textured.sum() < 8:
        return None, "Too little texture outside the mask to measure the shift."
    if matching.sum() < textured.sum() / 2:
        return None, "The model repainted what is outside the mask."
    shift_left = distance[matching].quantile(0.9).item()
    if shift_left > MOST_SHIFT_LEFT:
        return shift_left, f"{shift_left:.1f} px of shift is left outside the mask."
    return shift_left, None


def match_colour(
    made: torch.Tensor, original: torch.Tensor, known: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fits brightness and contrast of each channel on the 48 px around the mask."""
    rows = F.max_pool2d(mask.float(), (97, 1), stride=1, padding=(48, 0))
    ring = known * F.max_pool2d(rows, (1, 97), stride=1, padding=(0, 48))
    ring /= ring.sum().clamp_min(1)

    def average(picture: torch.Tensor) -> torch.Tensor:
        return (ring * picture).sum(dim=(-2, -1), keepdim=True)

    smooth_made = blur_known(made, known, 4)
    smooth_original = blur_known(original, known, 4)
    mean_made, mean_original = average(smooth_made), average(smooth_original)
    from_mean = smooth_made - mean_made
    pull = (8 / 255) ** 2
    gain = (average(from_mean * (smooth_original - mean_original)) + pull) / (
        average(from_mean**2) + pull
    )
    change = 255 * (mean_made - mean_original).flatten()
    return (made - mean_made) * gain + mean_original, change


@torch.inference_mode()
def protect(
    made: torch.Tensor, original: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, Drift]:
    """Takes zoom, shift and colour change back and pastes the known pixels.

    `made` has values from 0 to 1, `original` is the 8-bit input, `mask` is true where
    the picture may change. Everywhere else the answer is exactly `original`.
    """
    before = original.float() / 255
    pure_green = (original == original.new_tensor([0, 255, 0]).view(1, 3, 1, 1)).all(1)
    known = (~mask & ~pure_green[:, None]).float()
    if known.sum() < 8 * BLOCK**2:
        finished = torch.where(mask, (255 * made).round().byte(), original)
        too_little = "Too little is known outside the mask to measure the shift."
        return finished, Drift(None, None, None, None, too_little)

    grey_before = before.mean(1, keepdim=True)
    placement = find_placement(made.mean(1, keepdim=True), grey_before, known)
    straight, colour_change = match_colour(warp(made, placement), before, known, mask)
    shift_left, do_not_use = measure_shift_left(
        straight.mean(1, keepdim=True), grey_before, known
    )
    seam = blur((before - straight) * known, 8) / blur(known, 8).clamp_min(0.5)
    finished = (255 * (straight + seam).clamp(0, 1)).round().byte()

    height, width = original.shape[-2:]
    zoom, right, down = placement.tolist()
    red, green, blue = colour_change.tolist()
    return torch.where(mask, finished, original), Drift(
        zoom,
        (right * width / 2, down * height / 2),
        shift_left,
        (red, green, blue),
        do_not_use,
    )
