"""Finds out which way is up, from the floor and from pictures.

Each of many directions is tried as up. For each one the places are taken from which
the least is broken or missing below the horizon, and the largest flat surface below
them. Where somebody took the photos, that is the floor or the table. A ceiling can
come close. So pictures have a say too: GeoCalib tells in which of them everything
stands upright.
"""

import math
from collections.abc import Iterator, Sequence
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
from shared.camera_picker.panorama import Panoramas, Rays
from shared.camera_picker.sight import clear_rays, missing_shares, picture_means
from shared.renderer import SplatTensors, render_colour

WAYS = 100
PLACES = 16
BEST_PLACES = 0.01
MISSING_COUNTS = 0.02
TRIES = 1500
CORNER_CHOICES = 48
TRIED_POINTS = 12_000
CORNERS_APART = 0.1
FLAT = 0.04
ABOVE_IT = 0.9
FACES_UP = math.cos(math.radians(45))
FACES_AWAY = math.cos(math.radians(30))
REFINEMENTS = 3
MOST_FLOORS = 4
LEAST_WEIGHT = 0.1
NOT_FOUND = 0.1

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
    """`certainty` is the share of all evidence that speaks for the direction.

    Some evidence always stands for a floor that was not found. So a flat surface
    alone, without a picture that can tell, is worth about a half.
    """

    direction: torch.Tensor
    certainty: float


@dataclass(frozen=True)
class Floor:
    """A flat surface, how much speaks for it, and the places that see it best."""

    up: torch.Tensor
    weight: float
    places: torch.Tensor


@dataclass(frozen=True)
class Answer:
    """What the pictures say that were taken with one direction as up."""

    direction: torch.Tensor
    agrees: float
    is_sure: float


def missing_below(
    panoramas: Panoramas, rays: Rays, ways: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """With each way as up: what is missing below each place, the best places first."""
    below = torch.stack([rays.below(way) for way in ways], 1)
    return missing_shares(panoramas, below).sort(dim=0, stable=True)


def corners(
    points: torch.Tensor, near: float, generator: torch.Generator
) -> Iterator[torch.Tensor]:
    """Three points close to each other, for every try."""
    first = points[torch.randint(len(points), (TRIES,), generator=generator).cuda()]
    yield first
    for _ in range(2):
        shape = (TRIES, CORNER_CHOICES)
        choices = torch.randint(len(points), shape, generator=generator).cuda()
        apart = (points[choices] - first[:, None]).norm(dim=2)
        nearest = torch.where(apart < near, torch.inf, apart).argmin(1, keepdim=True)
        yield points[choices.gather(1, nearest)[:, 0]]


def largest_plane(
    panoramas: Panoramas, rays: Rays, way: torch.Tensor, generator: torch.Generator
) -> tuple[torch.Tensor, float] | None:
    """The flat surface below the places that fills most of their view, and its share."""
    clear = clear_rays(panoramas)
    place, ray = clear.nonzero().T
    if len(place) < TRIES:
        return None
    distance = panoramas.distance[clear]
    points = panoramas.places[place] + rays.towards[ray] * distance[:, None]
    sizes, usual = rays.solid_angle[ray], distance.median().item()
    one, two, three = corners(points, CORNERS_APART * usual, generator)
    normals = normalize(torch.linalg.cross(two - one, three - one), dim=1)
    normals = normals * (normals @ way).sign()[:, None]
    heights = (normals * one).sum(1)
    above = (panoramas.places @ normals.T > heights).float().mean(0) >= ABOVE_IT
    usable = above & (normals @ way > FACES_UP)
    if not usable.any():
        return None
    normals, heights = normals[usable], heights[usable]
    some = torch.randperm(len(points), generator=generator)[:TRIED_POINTS].cuda()
    on_it = (points[some] @ normals.T - heights).abs() < FLAT * usual
    best = (sizes[some] @ on_it.float()).argmax()
    normal, height = normals[best], heights[best]
    for _ in range(REFINEMENTS):
        flat = points[(points @ normal - height).abs() < FLAT * usual]
        middle = flat.mean(0)
        axis = torch.linalg.eigh((flat - middle).T @ (flat - middle))[1][:, 0]
        normal = axis * (axis @ normal).sign()
        height = normal @ middle
    on_it = (points @ normal - height).abs() < FLAT * usual
    return normal, (sizes[on_it].sum() / sizes.sum()).item()


def likely_floors(panoramas: Panoramas, rays: Rays) -> Iterator[Floor]:
    """The flat surfaces that could be the floor, the most likely one first."""
    generator = torch.Generator().manual_seed(0)
    ways = sphere_directions(WAYS)
    _, cleanest = missing_below(panoramas, rays, ways)
    planes = [
        largest_plane(panoramas[places], rays, way, generator)
        for places, way in zip(cleanest[:PLACES].T, ways, strict=True)
    ]
    planes = [plane for plane in planes if plane is not None]
    if not planes:
        return
    normals = torch.stack([normal for normal, _ in planes])
    missing, cleanest = missing_below(panoramas, rays, normals)
    least = missing[: math.ceil(BEST_PLACES * len(missing))].mean(0)
    weights = least.new_tensor([share for _, share in planes])
    weights = weights * torch.exp((least.min() - least) / MISSING_COUNTS)
    smallest = LEAST_WEIGHT * weights.max()
    for _ in range(MOST_FLOORS):
        best = weights.argmax()
        if weights[best] <= smallest:
            break
        yield Floor(normals[best], weights[best].item(), cleanest[:, best])
        weights[normals @ normals[best] > FACES_AWAY] = 0


class Pictures:
    """Asks GeoCalib in which pictures everything stands upright."""

    def __init__(self, splats: SplatTensors, rays: Rays) -> None:
        self.splats = splats
        self.rays = rays
        self.frame = frame_of(SIZE, FIELD_OF_VIEW)
        self.network = GeoCalib(GEOCALIB_WEIGHTS).cuda()

    def clearest_turns(
        self, panoramas: Panoramas, up: torch.Tensor, pitch: int
    ) -> torch.Tensor:
        yaws = torch.arange(YAWS, device="cuda") * 2 * math.pi / YAWS
        pitches = torch.full_like(yaws, math.radians(pitch))
        turns = turns_towards(upright_directions(up, yaws, pitches), up)
        every = turns.expand(len(panoramas), -1, -1, -1)
        clear = clear_rays(panoramas)[..., None].float()
        shares = picture_means(self.rays, every, self.frame, clear)
        return turns[shares[..., 0].argmax(1)]

    def ask(self, panoramas: Panoramas, up: torch.Tensor) -> Answer:
        directions, weights = [], []
        for pitch in PITCHES:
            turns = self.clearest_turns(panoramas, up, pitch)
            cameras = [
                camera_at(self.frame, place, turn)
                for place, turn in zip(panoramas.places, turns, strict=True)
            ]
            views = [render_colour(self.splats, camera) for camera in cameras]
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


def most_likely(floors: Sequence[Floor], answers: Sequence[Answer]) -> Up:
    evidence = [
        floor.weight * answer.agrees
        for floor, answer in zip(floors, answers, strict=True)
    ]
    best = max(range(len(evidence)), key=evidence.__getitem__)
    share = evidence[best] / (sum(evidence) + NOT_FOUND * CANNOT_TELL)
    answer = answers[best]
    return Up(
        normalize(answer.direction.round(decimals=DECIMALS), dim=0),
        share * answer.agrees / answer.is_sure,
    )


def find_up(splats: SplatTensors, panoramas: Panoramas, rays: Rays) -> Up:
    panoramas, rays = panoramas.thinned(), rays.thinned()
    floors = list(likely_floors(panoramas, rays))
    if not floors:
        return Up(torch.tensor(Y_POINTS_DOWN, device="cuda"), 0)
    pictures = Pictures(splats, rays)
    answers = [
        pictures.ask(panoramas[floor.places[:PICTURE_PLACES]], floor.up)
        for floor in floors
    ]
    return most_likely(floors, answers)
