import math
from typing import NamedTuple

import lpips
import numpy as np
import torch
from dreamsim import dreamsim
from PIL import Image
from torchmetrics.functional.image import structural_similarity_index_measure

from shared.cameras import Camera

DEPTH_TOLERANCE = 0.01
DREAMSIM_SIDE = 224


class Drawn(NamedTuple):
    picture: torch.Tensor
    depth: torch.Tensor
    camera: Camera


def square_around(mask: np.ndarray) -> tuple[slice, ...]:
    """The smallest square around the mask that DreamSim need not enlarge."""
    ends = [(places.min(), places.max() + 1) for places in np.nonzero(mask)]
    side = max(DREAMSIM_SIDE, *(end - start for start, end in ends))
    starts = [
        max(0, min((start + end - side) // 2, limit - side))
        for (start, end), limit in zip(ends, mask.shape, strict=True)
    ]
    return tuple(slice(start, start + side) for start in starts)


def psnr(squared_error: torch.Tensor) -> float:
    mean = squared_error.double().mean().item()
    return 100.0 if mean == 0 else min(100.0, -10 * math.log10(mean))


class PictureMetrics:
    def __init__(self, device: str) -> None:
        self.device = device
        self.networks = {
            (name, spatial): lpips.LPIPS(net=name, spatial=spatial, verbose=False).to(
                device
            )
            for name in ("alex", "vgg")
            for spatial in (False, True)
        }
        self.dreamsim, self.squeeze = dreamsim(
            device=device, cache_dir=torch.hub.get_dir()
        )

    def picture_tensor(self, picture: np.ndarray) -> torch.Tensor:
        channels_first = torch.tensor(picture, device=self.device).permute(2, 0, 1)
        return channels_first[None].float() / 255

    def perceptual_distance(
        self, network: str, picture: torch.Tensor, truth: torch.Tensor, *, spatial: bool
    ) -> torch.Tensor:
        return self.networks[network, spatial](
            picture, truth, normalize=network == "alex"
        )

    def dreamsim_distance(self, picture: np.ndarray, truth: np.ndarray) -> float:
        ours, theirs = (
            self.squeeze(Image.fromarray(values)).to(self.device)
            for values in (picture, truth)
        )
        return self.dreamsim(ours, theirs).item()

    @torch.inference_mode()
    def compare(self, picture: np.ndarray, truth: np.ndarray) -> dict[str, float]:
        ours, theirs = self.picture_tensor(picture), self.picture_tensor(truth)
        return {
            "psnr": psnr((ours - theirs) ** 2),
            "ssim": structural_similarity_index_measure(
                ours, theirs, data_range=1.0
            ).item(),
            **{
                f"lpips_{network}": self.perceptual_distance(
                    network, ours, theirs, spatial=False
                ).item()
                for network in ("alex", "vgg")
            },
            "dreamsim": self.dreamsim_distance(picture, truth),
        }

    @torch.inference_mode()
    def compare_inside(
        self, picture: np.ndarray, truth: np.ndarray, mask: np.ndarray
    ) -> dict[str, float]:
        inside = torch.tensor(mask, device=self.device)
        patched = np.where(mask[..., None], picture, truth)
        ours, theirs = self.picture_tensor(patched), self.picture_tensor(truth)
        around = square_around(mask)
        _, similarity = structural_similarity_index_measure(
            ours, theirs, data_range=1.0, return_full_image=True
        )
        return {
            "psnr_in_mask": psnr((ours - theirs)[..., inside] ** 2),
            "ssim_in_mask": similarity[..., inside].mean().item(),
            **{
                f"lpips_{network}_in_mask": self.perceptual_distance(
                    network, ours, theirs, spatial=True
                )[..., inside]
                .mean()
                .item()
                for network in ("alex", "vgg")
            },
            "dreamsim_in_mask": self.dreamsim_distance(patched[around], truth[around]),
        }

    def drawn(self, picture: np.ndarray, depth: np.ndarray, camera: Camera) -> Drawn:
        return Drawn(
            self.picture_tensor(picture)[0].double(),
            torch.tensor(depth, device=self.device).double(),
            camera,
        )

    @torch.inference_mode()
    def agreement(self, view: Drawn, neighbour: Drawn) -> dict[str, float]:
        known = torch.isfinite(view.depth) & (view.depth > 0)
        x, y, depth = move_into(neighbour.camera, view.camera, view.depth)
        width, height = neighbour.camera.width, neighbour.camera.height
        landed = (
            known
            & (depth > 0)
            & (x > 0.5 - 1e-6)
            & (x < width - 0.5 + 1e-6)
            & (y > 0.5 - 1e-6)
            & (y < height - 0.5 + 1e-6)
        )
        x, y, depth = x[landed], y[landed], depth[landed]

        left = (x - 0.5).floor().long().clamp(0, width - 2)
        top = (y - 0.5).floor().long().clamp(0, height - 2)
        across, down = x - 0.5 - left, y - 0.5 - top
        corners = [
            (top, left, (1 - across) * (1 - down)),
            (top, left + 1, across * (1 - down)),
            (top + 1, left, (1 - across) * down),
            (top + 1, left + 1, across * down),
        ]
        depths = torch.stack(
            [neighbour.depth[row, column] for row, column, _ in corners]
        )
        colours = torch.stack(
            [neighbour.picture[:, row, column] * part for row, column, part in corners]
        ).sum(0)

        judged = (torch.isfinite(depths) & (depths > 0)).all(0)
        nearest, farthest = depths.amin(0), depths.amax(0)
        same = (
            judged
            & (nearest >= depth * (1 - DEPTH_TOLERANCE))
            & (farthest <= depth * (1 + DEPTH_TOLERANCE))
        )
        looked_through = judged & (nearest > depth * (1 + DEPTH_TOLERANCE))
        seen_twice, conflicts = same.sum().item(), looked_through.sum().item()
        scores = {"agreement_share": seen_twice / view.depth.numel()}
        if seen_twice + conflicts:
            scores["agreement_conflicts"] = conflicts / (seen_twice + conflicts)
        if seen_twice:
            difference = (view.picture[:, landed] - colours)[:, same]
            scores["agreement_psnr"] = psnr(difference**2)
        return scores


def move_into(
    target: Camera, source: Camera, depth: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    row, column = torch.meshgrid(
        torch.arange(source.height, device=depth.device, dtype=torch.float64) + 0.5,
        torch.arange(source.width, device=depth.device, dtype=torch.float64) + 0.5,
        indexing="ij",
    )
    points = torch.stack(
        [
            (column - source.centre[0]) / source.focal[0] * depth,
            (row - source.centre[1]) / source.focal[1] * depth,
            depth,
        ]
    )
    source_to_target = torch.tensor(
        target.world_to_camera @ np.linalg.inv(source.world_to_camera),
        device=depth.device,
        dtype=torch.float64,
    )
    moved = torch.einsum("ij,jhw->ihw", source_to_target[:3, :3], points)
    moved = moved + source_to_target[:3, 3, None, None]
    return (
        moved[0] / moved[2] * target.focal[0] + target.centre[0],
        moved[1] / moved[2] * target.focal[1] + target.centre[1],
        moved[2],
    )
