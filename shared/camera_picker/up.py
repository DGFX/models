"""Finds out which way is up, from flat surfaces and from pictures.

The floor is nearly always the largest flat surface that faces the places where a
camera can stand. Between narrow walls or under a low ceiling it is not. So pictures
have a say too: GeoCalib tells in which of them everything stands upright.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass

import torch
from geocalib import GeoCalib
from torch.nn.functional import normalize

from shared.camera_picker.coverage import sphere_directions
from shared.camera_picker.image import GEOCALIB_WEIGHTS
from shared.camera_picker.looks import (
    camera_at,
    frame_of,
    turns_towards,
    upright_directions,
)
from shared.camera_picker.panorama import SIDE_PIXELS, Panoramas, Rays
from shared.camera_picker.sight import bad_around, bad_shares, clear_rays
from shared.renderer import SplatTensors, render

PLACES = 24
WAYS = 2048
WAYS_AT_ONCE = 2**16
STEP = 3
FACES_ALIKE = math.cos(math.radians(10))
FACES_AWAY = math.cos(math.radians(30))
MOST_SURFACES = 4
SMALLEST_SURFACE = 0.25
WHOLE_NUMBERS = 2**20

SIZE = (320, 320)
FIELD_OF_VIEW = 70
PICTURE_PLACES = 12
PITCHES = (-10, 10)
YAWS = 8
AGREES = math.cos(math.radians(20))
MOST_UNCERTAIN = 8
CANNOT_TELL = 15**-2
DECIMALS = 3
Y_POINTS_DOWN = (0.0, -1.0, 0.0)


@dataclass(frozen=True)
class Up:
    """`certainty` is the share of all evidence that speaks for the direction."""

    direction: torch.Tensor
    certainty: float


@dataclass(frozen=True)
class Answer:
    """What the pictures say that were taken with one direction as up."""

    direction: torch.Tensor
    agrees: float
    is_sure: float


def facing(panoramas: Panoramas, rays: Rays) -> tuple[torch.Tensor, torch.Tensor]:
    """Where each clear piece of surface faces, and how much of the view it fills."""
    sides = (-1, SIDE_PIXELS, SIDE_PIXELS)
    points = (rays.towards * panoramas.distance[..., None]).reshape(*sides, 3)
    clear = clear_rays(panoramas).reshape(sides)
    sizes = rays.solid_angle.expand(len(panoramas), -1).reshape(sides)
    before, here, after = (
        slice(None, -2 * STEP),
        slice(STEP, -STEP),
        slice(2 * STEP, None),
    )
    normals = torch.linalg.cross(
        points[:, after, here] - points[:, before, here],
        points[:, here, after] - points[:, here, before],
    )
    normals = normalize(normals, dim=-1)
    towards_eye = -(normals * points[:, here, here]).sum(-1, keepdim=True).sign()
    usable = clear[:, here, here] & clear[:, before, here] & clear[:, after, here]
    usable = usable & clear[:, here, before] & clear[:, here, after]
    sizes = (sizes[:, here, here][usable] * WHOLE_NUMBERS).round().long()
    return (normals * towards_eye)[usable], sizes


def flat_surfaces(
    panoramas: Panoramas, rays: Rays
) -> Iterator[tuple[torch.Tensor, float]]:
    """Where the largest flat surfaces face, and their share of all that is seen."""
    normals, sizes = facing(panoramas, rays)
    ways = sphere_directions(WAYS)
    nearest = [(part @ ways.T).argmax(1) for part in normals.split(WAYS_AT_ONCE)]
    filled = torch.zeros(WAYS, dtype=torch.long, device="cuda")
    filled.index_add_(0, torch.cat(nearest), sizes)
    shares = (ways @ ways.T > FACES_ALIKE).double() @ filled.double()
    shares = shares / filled.sum().clamp(min=1)
    smallest = SMALLEST_SURFACE * shares.max()
    for _ in range(MOST_SURFACES):
        best = shares.argmax()
        if shares[best] <= smallest:
            break
        alike = normals @ ways[best] > FACES_ALIKE
        way = (normals[alike].double() * sizes[alike, None]).sum(0)
        yield normalize(way, dim=0).float(), shares[best].item()
        shares[ways @ ways[best] > FACES_AWAY] = 0


class Pictures:
    """Asks GeoCalib in which of the pictures from the cleanest places is upright."""

    def __init__(self, splats: SplatTensors, panoramas: Panoramas, rays: Rays) -> None:
        self.splats = splats
        self.panoramas = panoramas
        self.rays = rays
        self.frame = frame_of(SIZE, FIELD_OF_VIEW)
        self.network = GeoCalib(GEOCALIB_WEIGHTS).cuda()

    def cleanest_turns(self, up: torch.Tensor, pitch: int) -> torch.Tensor:
        yaws = torch.arange(YAWS, device="cuda") * 2 * math.pi / YAWS
        pitches = torch.full_like(yaws, math.radians(pitch))
        turns = turns_towards(upright_directions(up, yaws, pitches), up)
        every = turns.expand(len(self.panoramas), -1, -1, -1)
        return turns[bad_shares(self.panoramas, self.rays, every, self.frame).argmin(1)]

    def ask(self, up: torch.Tensor) -> Answer:
        directions, weights = [], []
        for pitch in PITCHES:
            turns = self.cleanest_turns(up, pitch)
            cameras = [
                camera_at(self.frame, place, turn)
                for place, turn in zip(self.panoramas.places, turns, strict=True)
            ]
            views = [render(self.splats, camera).colour for camera in cameras]
            result = self.network.calibrate(
                torch.stack(views).permute(0, 3, 1, 2).clamp(0, 1),
                priors={"focal": torch.full((len(turns),), self.frame.focal[0]).cuda()},
            )
            in_camera = result["gravity"].vec3d.float()
            uncertain = result["gravity_uncertainty"].float().flatten().rad2deg()
            directions.append(torch.einsum("nji,nj->ni", turns, in_camera))
            weights.append(torch.where(uncertain < MOST_UNCERTAIN, uncertain**-2, 0))
        found, weight = torch.cat(directions), torch.cat(weights)
        agreeing = weight * (found @ up > AGREES)
        return Answer(
            normalize(agreeing @ found + CANNOT_TELL * len(found) * up, dim=0),
            agreeing.mean().item() + CANNOT_TELL,
            weight.mean().item() + CANNOT_TELL,
        )


def find_up(splats: SplatTensors, panoramas: Panoramas, rays: Rays) -> Up:
    cleanest = bad_around(panoramas, rays).argsort(stable=True)
    surfaces = list(flat_surfaces(panoramas[cleanest[:PLACES]], rays))
    if not surfaces:
        return Up(torch.tensor(Y_POINTS_DOWN, device="cuda"), 0)
    pictures = Pictures(splats, panoramas[cleanest[:PICTURE_PLACES]], rays)
    answers = [pictures.ask(way) for way, _ in surfaces]
    evidence = [
        share * answer.agrees
        for (_, share), answer in zip(surfaces, answers, strict=True)
    ]
    best = max(range(len(evidence)), key=evidence.__getitem__)
    answer = answers[best]
    return Up(
        normalize(answer.direction.round(decimals=DECIMALS), dim=0),
        evidence[best] / sum(evidence) * answer.agrees / answer.is_sure,
    )
