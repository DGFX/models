from __future__ import annotations

import math
import sys
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import modal
import numpy as np

from shared.cameras import Camera, pinhole_cameras, read_colmap
from shared.checks import Checks
from shared.modal_jobs import Job, paid, run_job
from shared.photo_image import photo_image
from shared.pictures import SheetRow, draw_sheet

# One photo of each place and three others that look at it from the side.
PLACES = {
    "blendedmvs/58d36897f387231e6c929903": "00000082 00000081 00000083 00000125",
    "blendedmvs/5947b62af1b45630bd0c2a02": "00000069 00000070 00000068 00000067",
    "blendedmvs/5a3ca9cb270f0e3f14d0eddb": "00000036 00000060 00000025 00000050",
    "blendedmvs/5b271079e0878c3816dacca4": "00000047 00000321 00000584 00000006",
    "blendedmvs/5b4933abf2b5f44e95de482a": "00000005 00000014 00000008 00000010",
    "blendedmvs/5bf03590d4392319481971dc": "00000094 00000097 00000015 00000063",
    "blendedmvs/5bf17c0fd439231948355385": "00000056 00000025 00000079 00000173",
    "blendedmvs/5c34529873a8df509ae57b58": "00000020 00000003 00000015 00000011",
    "tartanair/Hospital_P004": "000689 000729 000697 000721",
    "tartanair/Hospital_P009": "000952 000945 000966 000973",
    "tartanair/NordicHarbor_P001": "001540 001614 001532 001623",
    "tartanair/ShoreCaves_P008": "000256 000268 000281 000206",
}
SHOWN = ("5a3ca9cb", "5bf03590", "5c345298", "P004", "P009", "NordicHarbor")
SHEET = Path(__file__).with_name("photo-lift-check.jpg")
CREDIT = (
    "Photos: BlendedMVS, Yao et al., CVPR 2020, and TartanAir-V2, Wang et al., "
    "doi.org/10.57967/hf/8938, both CC BY 4.0"
)

app = modal.App()
image = photo_image.add_local_python_source("shared")
scenes = modal.Volume.from_name("dgfx-models-training-scenes")
with image.imports():
    import torch
    from PIL import Image
    from torch import Tensor
    from torch.nn.functional import grid_sample, pad

    from shared.photo_depth import DepthModel
    from shared.photo_lift import (
        PhotoDepth,
        distance_behind,
        lift_photos,
        look_from,
        rays_of,
        seen_at,
        surface_of,
    )
    from shared.renderer import SplatTensors, render, to_tensors


def read_view(place: str, camera: Camera) -> PhotoDepth:
    folder = Path("/scenes", place)
    depth = np.array(Image.open(folder / "depth" / f"{camera.name}.tif"))
    sky = depth > 1000
    photo = np.array(Image.open(folder / "images" / camera.name))
    return PhotoDepth(photo, camera, np.where(sky, 0, depth), sky)


def coloured_by_place(seen: PhotoDepth) -> PhotoDepth:
    height, width = seen.depth.shape
    line, column = np.mgrid[:height, :width].astype(np.float32) + 0.5
    colours = [column * 255 / width, line * 255 / height, np.zeros_like(line)]
    return replace(seen, photo=np.stack(colours, axis=-1))


def places_of(camera: Camera, depth: Tensor, rays: Tensor | None = None) -> Tensor:
    to_world = depth.new_tensor(np.linalg.inv(camera.world_to_camera))
    rays = rays_of(camera) if rays is None else rays
    return rays * depth[..., None] @ to_world[:3, :3].T + to_world[:3, 3]


def pixels_off(
    coloured: SplatTensors, seen: PhotoDepth, camera: Camera, drawing: str
) -> Tensor:
    """Measures how far beside its true place a view shows each thing."""
    view = render(coloured, camera, drawing)
    shares = (view.colour / view.alpha.clamp(min=1e-6)[..., None])[..., :2]
    lens = seen.camera
    corner = shares.new_tensor([lens.width, lens.height])
    beside = (shares * corner - shares.new_tensor(lens.centre)) / shares.new_tensor(
        lens.focal
    )
    depth = torch.from_numpy(seen.depth).cuda()[None, None]
    nearness = torch.where(depth > 0, 1 / depth, 0)
    grid = (2 * shares - 1)[None]
    smooth = grid_sample(nearness, grid, align_corners=False)[0, 0]
    nearest = grid_sample(nearness, grid, "nearest", align_corners=False)[0, 0]
    places = places_of(lens, 1 / smooth, pad(beside, (0, 1), value=1))
    column, line, _ = seen_at(camera, places)
    rays = rays_of(camera)
    true_column = rays[..., 0] * camera.focal[0] + camera.centre[0]
    true_line = rays[..., 1] * camera.focal[1] + camera.centre[1]
    off = torch.hypot(column - true_column, line - true_line)
    return off.where((smooth / nearest - 1).abs() < 0.05, math.nan)


def psnr(ours: np.ndarray, theirs: np.ndarray) -> float:
    return -10 * math.log10(np.square((ours / 255.0 - theirs / 255.0)).mean())
