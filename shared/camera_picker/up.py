"""Finds out which way is up, from pictures of the cleanest places."""

import itertools
import math
from dataclasses import dataclass

import torch
from geocalib import GeoCalib

from shared.camera_picker.image import GEOCALIB_WEIGHTS
from shared.camera_picker.looks import (
    frame_of,
    poses_at,
    turns_towards,
    upright_directions,
)
from shared.camera_picker.panorama import Panoramas, Rays
from shared.camera_picker.sight import bad_rays, bad_shares
from shared.drawing import CardSplats, draw

SIZE = (320, 320)
FIELD_OF_VIEW = 70
PITCH = math.radians(-10)
AGREE = math.cos(math.radians(10))
YAWS = 8
FIRST_VIEWS = 4
LAST_VIEWS = 24


@dataclass(frozen=True)
class Up:
    """`certainty` is the share of the test pictures that agree with the direction."""

    direction: torch.Tensor
    certainty: float


@dataclass(frozen=True)
class Views:
    places: torch.Tensor
    turns: torch.Tensor

    def __getitem__(self, rows: torch.Tensor) -> "Views":
        return Views(self.places[rows], self.turns[rows])


def guesses() -> torch.Tensor:
    """The six axes and the eight corners of a cube."""
    steps = itertools.product((-1.0, 0.0, 1.0), repeat=3)
    chosen = [step for step in steps if sum(map(abs, step)) in (1, 3)]
    return torch.nn.functional.normalize(torch.tensor(chosen, device="cuda"), dim=1)


class UpFinder:
    def __init__(self, splats: CardSplats, panoramas: Panoramas, rays: Rays) -> None:
        bad = bad_rays(panoramas).float() @ rays.solid_angle
        self.panoramas = panoramas[bad.argsort(stable=True)[:LAST_VIEWS]]
        self.splats = splats
        self.rays = rays
        self.frame = frame_of(SIZE, FIELD_OF_VIEW)
        self.network = GeoCalib(GEOCALIB_WEIGHTS).cuda()

    def views(self, up: torch.Tensor, count: int) -> Views:
        """The cleanest of eight looks from each of the cleanest places."""
        panoramas = self.panoramas[torch.arange(min(count, len(self.panoramas)))]
        places = torch.arange(len(panoramas), device="cuda")
        turn = 2 * math.pi / YAWS
        yaws = torch.arange(YAWS, device="cuda") * turn + places[:, None] * turn / 3
        towards = upright_directions(up, yaws, torch.full_like(yaws, PITCH))
        turns = turns_towards(towards, up)
        best = bad_shares(panoramas, self.rays, turns, self.frame).argmin(1)
        return Views(panoramas.places, turns[places, best])

    def ask(
        self, views: Views, *, together: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The up direction that each picture shows and how much weight it deserves."""
        lenses = self.frame.lens.expand(len(views.turns), 3, 3)
        poses = poses_at(views.places, views.turns)
        pictures = draw(self.splats, poses, lenses, *SIZE).colours.clamp(0, 1)
        result = self.network.calibrate(
            pictures.permute(0, 3, 1, 2),
            priors={"focal": lenses[:, 0, 0]},
            camera_R_rig=views.turns if together else None,
        )
        in_camera = result["gravity"].vec3d.float()
        uncertainty = result["gravity_uncertainty"].float().flatten()
        return torch.einsum("nji,nj->ni", views.turns, in_camera), uncertainty**-2


def strongest_group(directions: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Marks the directions within 10 degrees of the one that most agree with."""
    close = directions @ directions.T > AGREE
    return close[(close.float() @ weights).argmax()]


def mean_direction(directions: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(directions.mean(0), dim=0)


def find_up(splats: CardSplats, panoramas: Panoramas, rays: Rays) -> Up:
    """Tries 14 guesses, keeps what the pictures agree on and measures it again."""
    finder = UpFinder(splats, panoramas, rays)
    tries = [finder.views(guess, FIRST_VIEWS) for guess in guesses()]
    directions, weights = finder.ask(
        Views(
            torch.cat([views.places for views in tries]),
            torch.cat([views.turns for views in tries]),
        )
    )
    first = mean_direction(directions[strongest_group(directions, weights)])
    views = finder.views(first, LAST_VIEWS)
    directions, weights = finder.ask(views)
    agreeing = strongest_group(directions, weights)
    joint, _ = finder.ask(views[agreeing], together=True)
    return Up(mean_direction(joint), agreeing.float().mean().item())
