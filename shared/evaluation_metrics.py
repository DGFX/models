import numpy as np
import torch
from dreamsim import dreamsim
from PIL import Image

from shared.picture_metrics import PictureMetrics

DREAMSIM_SIDE = 224


def square_around(mask: np.ndarray) -> tuple[slice, ...]:
    """The smallest square around the mask that DreamSim need not enlarge."""
    ends = [(places.min(), places.max() + 1) for places in np.nonzero(mask)]
    side = max(DREAMSIM_SIDE, *(end - start for start, end in ends))
    starts = [
        max(0, min((start + end - side) // 2, limit - side))
        for (start, end), limit in zip(ends, mask.shape, strict=True)
    ]
    return tuple(slice(start, start + side) for start in starts)


class EvaluationMetrics(PictureMetrics):
    """The picture metrics and DreamSim, whose packages only the evaluation installs."""

    def __init__(self, device: str) -> None:
        super().__init__(device)
        self.dreamsim, self.squeeze = dreamsim(
            device=device, cache_dir=torch.hub.get_dir()
        )

    @torch.inference_mode()
    def dreamsim_distance(self, picture: np.ndarray, truth: np.ndarray) -> float:
        ours, theirs = (
            self.squeeze(Image.fromarray(values)).to(self.device)
            for values in (picture, truth)
        )
        return self.dreamsim(ours, theirs).item()

    def compare(self, picture: np.ndarray, truth: np.ndarray) -> dict[str, float]:
        return super().compare(picture, truth) | {
            "dreamsim": self.dreamsim_distance(picture, truth)
        }

    def compare_inside(
        self, picture: np.ndarray, truth: np.ndarray, mask: np.ndarray
    ) -> dict[str, float]:
        patched = np.where(mask[..., None], picture, truth)
        around = square_around(mask)
        return super().compare_inside(picture, truth, mask) | {
            "dreamsim_in_mask": self.dreamsim_distance(patched[around], truth[around])
        }
