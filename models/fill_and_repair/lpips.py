from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file
from torchvision.models.vgg import cfgs, make_layers

from models.fill_and_repair.pairs import to_tensor


class Lpips(torch.nn.Module):
    """LPIPS with VGG16: how different two pictures look (Zhang et al., CVPR 2018).

    The package `lpips` is not used, because its weights are pickled files.
    """

    def __init__(self, weights: Path, device: str = "cuda") -> None:
        super().__init__()
        vgg = load_file(weights / "lpips" / "model.safetensors")
        self.vgg = make_layers(cfgs["D"])
        self.vgg.load_state_dict(
            {
                name.removeprefix("features."): values
                for name, values in vgg.items()
                if name.startswith("features.")
            }
        )
        linear = load_file(weights / "lpips" / "vgg_lpips_linear.safetensors")
        self.linear = [linear[f"{number}.weight"].to(device) for number in range(5)]
        self.shift = torch.tensor([-0.030, -0.088, -0.188], device=device)[
            :, None, None
        ]
        self.scale = torch.tensor([0.458, 0.448, 0.450], device=device)[:, None, None]
        self.to(device).requires_grad_(False)

    def forward(
        self, made: torch.Tensor, truth: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        """The pictures have values from -1 to 1, `weight` says how much a pixel counts."""
        seen = (torch.cat([made, truth]) - self.shift) / self.scale
        total = made.new_zeros(())
        # After each of these five groups of layers the two pictures are compared.
        for start, end, linear in zip(
            (0, 4, 9, 16, 23), (4, 9, 16, 23, 30), self.linear, strict=True
        ):
            seen = self.vgg[start:end](seen)
            first, second = F.normalize(seen, dim=1, eps=1e-10).chunk(2)
            distance = F.conv2d((first - second) ** 2, linear)
            total += (
                F.adaptive_avg_pool2d(weight, distance.shape[2:]) * distance
            ).mean()
        return total

    @torch.inference_mode()
    def compare_inside(
        self, made: Image.Image, truth: Image.Image, mask: Image.Image
    ) -> tuple[float, float]:
        """The mean error in steps of 255, and LPIPS, both only inside the mask."""
        device = self.shift.device
        weight = (to_tensor(mask, device) > 0).float()
        weight /= weight.mean()
        pictures = [to_tensor(p, device) / 127.5 - 1 for p in (made, truth)]
        error = 127.5 * (weight * (pictures[0] - pictures[1]).abs()).mean()
        return error.item(), self(*pictures, weight).item()
