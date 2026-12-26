import math

import numpy as np
import torch
from depth_anything_3.cfg import create_object, load_config
from depth_anything_3.registry import MODEL_REGISTRY
from PIL import ExifTags, Image, ImageOps
from safetensors.torch import load_model
from torch import Tensor, nn
from torch.nn.functional import interpolate
from torchvision.transforms.functional import normalize, to_tensor

from shared.cameras import Camera
from shared.photo_lift import PhotoDepth

LONGEST = 504
PATCH = 14


def load_network(name: str) -> nn.Module:
    with torch.device("cuda"):
        network = create_object(load_config(MODEL_REGISTRY[name.lower()]))
    load_model(
        nn.ModuleDict({"model": network}), f"/weights/{name}.safetensors", device="cuda"
    )
    return network.eval()


def network_input(photo: Image.Image) -> Tensor:
    shrink = LONGEST / max(photo.size)
    size = [PATCH * math.floor(side * shrink / PATCH + 0.5) for side in photo.size]
    way = Image.Resampling.HAMMING if shrink < 1 else Image.Resampling.BICUBIC
    small = to_tensor(photo.resize((size[0], size[1]), way))
    return normalize(small, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]).cuda()


@torch.inference_mode()
def run_network(network: nn.Module, picture: Tensor) -> dict[str, Tensor]:
    with torch.autocast("cuda", torch.float16):
        return network(picture[None, None])


def focal_from_exif(photo: Image.Image) -> float | None:
    facts = photo.getexif().get_ifd(ExifTags.IFD.Exif)
    equivalent = facts.get(ExifTags.Base.FocalLengthIn35mmFilm)
    if not equivalent:
        return None
    return equivalent * math.hypot(*photo.size) / math.hypot(36, 24)


def fitted(shape: Tensor, metres: Tensor, is_solid: Tensor) -> Tensor:
    """Brings `shape` to `metres` with one scale and one shift.

    In every round of least squares, pixels that do not fit count less.
    """
    known = metres[is_solid].double()
    rows = torch.stack([shape[is_solid].double(), torch.ones_like(known)], dim=1)
    rows /= known[:, None]
    weight = torch.ones_like(rows[:, :1])
    for _ in range(10):
        found = torch.linalg.lstsq(rows * weight, weight).solution
        weight = (rows @ found - 1).abs().clamp(min=0.01) ** -0.5
    scale, shift = found[:, 0]
    return (scale * shape + shift).clamp(min=0.05 * known.median().item())


def at_photo_size(values: Tensor, photo: Image.Image) -> np.ndarray:
    size = (photo.height, photo.width)
    return interpolate(values, size, mode="bilinear")[0, 0].cpu().numpy()


class DepthModel:
    """Finds the depth of one photo in metres.

    The details come from DA3MONO-LARGE. Its depth has no unit and can be bent, so it
    is fitted to DA3METRIC-LARGE.
    """

    def __init__(self) -> None:
        self.metric = load_network("DA3METRIC-LARGE")
        self.mono = load_network("DA3MONO-LARGE")
        self.base = load_network("DA3-BASE")

    def guess_focal(self, picture: Tensor, photo: Image.Image) -> float:
        lens = run_network(self.base, picture)["intrinsics"][0, 0]
        across = lens[0, 0] * photo.width / picture.shape[2]
        down = lens[1, 1] * photo.height / picture.shape[1]
        return ((across + down) / 2).item()

    def __call__(self, photo: Image.Image, focal: float | None = None) -> PhotoDepth:
        in_exif = focal_from_exif(photo)
        photo = ImageOps.exif_transpose(photo).convert("RGB")
        picture = network_input(photo)
        if focal is not None:
            focal_from = "given"
        elif in_exif is not None:
            focal, focal_from = in_exif, "exif"
        else:
            focal, focal_from = self.guess_focal(picture, photo), "guessed"
        shrink = (picture.shape[2] / photo.width + picture.shape[1] / photo.height) / 2
        seen = run_network(self.metric, picture)
        metres = seen["depth"] * focal * shrink / 300
        shape = run_network(self.mono, picture)["depth"]
        depth = fitted(shape, metres, seen["sky"] < 0.3)
        middle = (photo.width / 2, photo.height / 2)
        return PhotoDepth(
            np.array(photo),
            Camera("photo", *photo.size, (focal, focal), middle, np.eye(4)),
            at_photo_size(depth, photo),
            at_photo_size(seen["sky"], photo) >= 0.3,
            focal_from,
        )
