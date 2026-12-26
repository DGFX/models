import math
from dataclasses import dataclass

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

PATCH = 14


@dataclass(frozen=True)
class PhotoDepth:
    photo: np.ndarray
    camera: Camera
    focal_from: str
    depth: np.ndarray
    sky: np.ndarray


def load_network(name: str) -> nn.Module:
    with torch.device("cuda"):
        network = create_object(load_config(MODEL_REGISTRY[name.lower()]))
    load_model(
        nn.ModuleDict({"model": network}), f"/weights/{name}.safetensors", device="cuda"
    )
    return network.eval()


def network_input(photo: Image.Image, longest: int) -> Tensor:
    shrink = longest / max(photo.size)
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


def at_photo_size(values: Tensor, photo: Image.Image) -> np.ndarray:
    size = (photo.height, photo.width)
    return interpolate(values[None], size, mode="bilinear")[0, 0].cpu().numpy()


class DepthModel:
    def __init__(self) -> None:
        self.metric = load_network("DA3METRIC-LARGE")
        self.base = load_network("DA3-BASE")

    def guess_focal(self, photo: Image.Image) -> float:
        picture = network_input(photo, 504)
        lens = run_network(self.base, picture)["intrinsics"][0, 0]
        across = lens[0, 0] * photo.width / picture.shape[2]
        down = lens[1, 1] * photo.height / picture.shape[1]
        return ((across + down) / 2).item()

    def __call__(self, photo: Image.Image, focal: float | None = None) -> PhotoDepth:
        in_exif = focal_from_exif(photo)
        photo = ImageOps.exif_transpose(photo).convert("RGB")
        if focal is not None:
            focal_from = "given"
        elif in_exif is not None:
            focal, focal_from = in_exif, "exif"
        else:
            focal, focal_from = self.guess_focal(photo), "guessed"
        picture = network_input(photo, 504)
        found = run_network(self.metric, picture)
        shrink = (picture.shape[2] / photo.width + picture.shape[1] / photo.height) / 2
        return PhotoDepth(
            np.asarray(photo),
            Camera(
                "photo",
                *photo.size,
                (focal, focal),
                (photo.width / 2, photo.height / 2),
                np.eye(4),
            ),
            focal_from,
            at_photo_size(found["depth"] * focal * shrink / 300, photo),
            at_photo_size(found["sky"], photo) >= 0.3,
        )
