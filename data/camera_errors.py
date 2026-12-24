from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path

import cv2
import numpy as np

from data.scene import (
    read_cameras,
    read_clouds,
    read_depth,
    read_mask,
    read_object_splats,
    read_photo,
    read_scene,
)
from shared.cameras import Camera

LIMIT_PX = 10.0
LIMIT_ON_MASK = 0.8
MIN_PAIRS = 4
MIN_MATCHES = 15

FLIPPED = "y and z turned over"
INVERTED = "camera-to-world read as world-to-camera"
OTHER_UP = "world with another up axis"
WRONG_POSES: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    FLIPPED: lambda pose: np.diag([1.0, -1.0, -1.0, 1.0]) @ pose,
    INVERTED: np.linalg.inv,
    OTHER_UP: lambda pose: (
        pose
        @ np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 0], [0, 1.0, 0, 0], [0, 0, 0, 1.0]])
    ),
}


@dataclass(frozen=True)
class PhotoPair:
    first: Camera
    second: Camera
    first_px: np.ndarray
    second_px: np.ndarray


def get_intrinsics(camera: Camera) -> np.ndarray:
    across, down = camera.focal
    x, y = camera.centre
    return np.array([[across, 0, x], [0, down, y], [0, 0, 1]])


def project(world: np.ndarray, camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    rotation, translation = np.split(camera.world_to_camera[:3], [3], axis=1)
    image = (world @ rotation.T + translation.T) @ get_intrinsics(camera).T
    depth = image[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return image[:, :2] / depth[:, None], depth


def lift(pixels: np.ndarray, depth: np.ndarray, camera: Camera) -> np.ndarray:
    rays = np.column_stack([pixels, np.ones(len(pixels))])
    seen = (rays @ np.linalg.inv(get_intrinsics(camera)).T) * depth[:, None]
    camera_to_world = np.linalg.inv(camera.world_to_camera)
    return seen @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]


def is_in_frame(pixels: np.ndarray, depth: np.ndarray, camera: Camera) -> np.ndarray:
    size = [camera.width, camera.height]
    return (depth > 0) & np.all((pixels >= 0) & (pixels < size), axis=1)


def find_partners(cameras: list[Camera], index: int, similar: int = 2) -> list[int]:
    poses = np.stack([np.linalg.inv(camera.world_to_camera) for camera in cameras])
    directions, centres = poses[:, :3, 2], poses[:, :3, 3]
    cosines = np.clip(directions @ directions[index], -1, 1)
    angles = np.degrees(np.arccos(cosines))
    distances = np.linalg.norm(centres - centres[index], axis=1)

    similar_views = [
        other
        for other in np.argsort(distances)
        if other != index and angles[other] < 40
    ][:10]
    similar_views.sort(key=lambda other: abs(angles[other] - 12))
    next_photo = index + 1 if index + 1 < len(cameras) else index - 1
    return list(dict.fromkeys([*map(int, similar_views[:similar]), next_photo]))


class PhotoMatcher:
    def __init__(self, folder: Path, hides_people: bool) -> None:
        self.folder = folder
        self.hides_people = hides_people
        self.sift = cv2.SIFT.create(nfeatures=2000)
        self.features: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def get_features(self, camera: Camera) -> tuple[np.ndarray, np.ndarray]:
        if camera.name not in self.features:
            photo = read_photo(self.folder, camera, cv2.IMREAD_GRAYSCALE)
            usable = read_mask(self.folder, camera.name) if self.hides_people else None
            keypoints, descriptors = self.sift.detectAndCompute(photo, usable)
            pixels = np.array([keypoint.pt for keypoint in keypoints]).reshape(-1, 2)
            if descriptors is None:
                descriptors = np.empty((0, 128), np.float32)
            self.features[camera.name] = (pixels + 0.5, descriptors)
        return self.features[camera.name]

    def match(self, first: Camera, second: Camera) -> PhotoPair | None:
        first_px, first_descriptors = self.get_features(first)
        second_px, second_descriptors = self.get_features(second)
        if min(len(first_px), len(second_px)) < 2:
            return None
        nearest = cv2.BFMatcher().knnMatch(first_descriptors, second_descriptors, k=2)
        matches = np.array(
            [
                (best.queryIdx, best.trainIdx)
                for best, runner_up in nearest
                if best.distance < 0.75 * runner_up.distance
            ]
        ).reshape(-1, 2)
        _, match_of_point, uses = np.unique(
            matches[:, 1], return_index=True, return_counts=True
        )
        matches = matches[match_of_point[uses == 1]]
        if len(matches) < 30:
            return None
        first_px, second_px = first_px[matches[:, 0]], second_px[matches[:, 1]]
        _, agrees = cv2.findFundamentalMat(
            first_px, second_px, cv2.USAC_MAGSAC, 1.0, 0.999, 2000
        )
        if agrees is None or agrees.sum() < max(30, len(matches) / 2):
            return None
        agrees = agrees.ravel() > 0
        return PhotoPair(first, second, first_px[agrees], second_px[agrees])


def find_pairs(
    cameras: list[Camera], indexes: Iterable[int], matcher: PhotoMatcher
) -> Iterator[PhotoPair]:
    for index in indexes:
        for partner in find_partners(cameras, index):
            if pair := matcher.match(cameras[index], cameras[partner]):
                yield pair
                break


def match_photos(cameras: list[Camera], matcher: PhotoMatcher) -> list[PhotoPair]:
    """Ten photos are enough for most scenes. When they give too few pairs, up to 90
    others are tried until there are ten pairs."""
    evenly_spread = np.unique(np.linspace(0, len(cameras) - 1, 10).astype(int))
    pairs = list(find_pairs(cameras, evenly_spread, matcher))
    if len(pairs) < MIN_PAIRS:
        others = np.setdiff1d(np.arange(len(cameras)), evenly_spread)
        shuffled = np.random.default_rng(0).permutation(others)[:90]
        pairs += islice(find_pairs(cameras, shuffled, matcher), 10 - len(pairs))
    return pairs


def get_view_errors(pair: PhotoPair) -> np.ndarray:
    """Distance from what the second photo shows to the line on which the first
    photo and the two cameras allow it to be, for depths from 0 to infinity."""
    pose = pair.second.world_to_camera @ np.linalg.inv(pair.first.world_to_camera)
    rays = np.column_stack([pair.first_px, np.ones(len(pair.first_px))])
    rays = rays @ np.linalg.inv(get_intrinsics(pair.first)).T
    at_infinity = rays @ (get_intrinsics(pair.second) @ pose[:3, :3]).T
    at_zero = np.broadcast_to(
        get_intrinsics(pair.second) @ pose[:3, 3], at_infinity.shape
    )
    seen = np.column_stack([pair.second_px, np.ones(len(pair.second_px))])

    with np.errstate(divide="ignore", invalid="ignore"):
        line = np.cross(at_infinity, at_zero)
        normal = np.linalg.norm(line[:, :2], axis=1)
        to_line = np.abs(np.sum(line * seen, axis=1)) / normal
        foot = seen[:, :2] - (
            (np.sum(line * seen, axis=1) / normal**2)[:, None] * line[:, :2]
        )
        foot = np.column_stack([foot, np.ones(len(foot))])
        away_from_infinity = np.cross(at_infinity, foot)
        away_from_zero = np.cross(at_zero, foot)
        inverse_depth = -np.sum(away_from_infinity * away_from_zero, axis=1) / np.sum(
            away_from_zero**2, axis=1
        )
        is_foot_visible = (inverse_depth >= 0) & (
            at_infinity[:, 2] + inverse_depth * at_zero[:, 2] > 0
        )
        to_ends = [
            np.where(
                end[:, 2] > 0,
                np.linalg.norm(end[:, :2] / end[:, 2:] - pair.second_px, axis=1),
                np.inf,
            )
            for end in (at_infinity, at_zero)
        ]
    return np.where(is_foot_visible, to_line, np.minimum(*to_ends))


def get_transfer_errors(pair: PhotoPair, depth_map: np.ndarray) -> np.ndarray:
    """Distance from what the second photo shows to where the 3D puts it."""
    height, width = depth_map.shape
    scale = [width / pair.first.width, height / pair.first.height]
    columns, rows = (pair.first_px * scale).astype(int).T
    depth = depth_map[rows, columns]
    is_known = depth > 0
    world = lift(pair.first_px[is_known], depth[is_known], pair.first)
    pixels, second_depth = project(world, pair.second)
    distances = np.linalg.norm(pixels - pair.second_px[is_known], axis=1)
    return np.where(second_depth > 0, distances, np.inf)


def draw_depth_map(cloud: np.ndarray, camera: Camera, cell_px: int) -> np.ndarray:
    pixels, depth = project(cloud, camera)
    in_frame = is_in_frame(pixels, depth, camera)
    columns, rows = (pixels[in_frame] / cell_px).astype(int).T
    depth = depth[in_frame]
    far_to_near = np.argsort(-depth)
    depth_map = np.zeros(
        (-(-camera.height // cell_px), -(-camera.width // cell_px)), np.float32
    )
    depth_map[rows[far_to_near], columns[far_to_near]] = depth[far_to_near]
    return depth_map


def turn_wrong(pair: PhotoPair, wrong: str) -> PhotoPair:
    first, second = (
        replace(camera, world_to_camera=WRONG_POSES[wrong](camera.world_to_camera))
        for camera in (pair.first, pair.second)
    )
    return replace(pair, first=first, second=second)


def get_median_px(errors_of_pairs: list[np.ndarray], photo_px: int) -> float | None:
    medians = [
        np.median(errors) for errors in errors_of_pairs if len(errors) >= MIN_MATCHES
    ]
    if len(medians) < MIN_PAIRS:
        return None
    return round(float(min(np.median(medians), photo_px)), 2)


def get_pair_error(folder: Path, pair: PhotoPair) -> float:
    errors = [get_view_errors(pair)]
    depth_map = read_depth(folder, pair.first.name)
    if depth_map is not None:
        errors.append(get_transfer_errors(pair, depth_map))
    return max(float(np.median(e)) for e in errors if len(e) >= MIN_MATCHES)


def judge_suspects(
    folder: Path, cameras: list[Camera], pairs: list[PhotoPair], matcher: PhotoMatcher
) -> dict[str, list[str]]:
    """A pair over the limit has a wrong camera or wrong matches, so both of its
    photos are compared with more photos. A wrong camera agrees with none of them.
    A double exposed photo or a facade that repeats agrees with some."""
    suspects = {
        camera.name
        for pair in pairs
        if get_pair_error(folder, pair) > LIMIT_PX
        for camera in (pair.first, pair.second)
    }
    found: dict[str, list[str]] = {"wrong_photos": [], "undecided_photos": []}
    for index, camera in enumerate(cameras):
        if camera.name not in suspects:
            continue
        partners = find_partners(cameras, index, similar=8)
        matched = [matcher.match(camera, cameras[partner]) for partner in partners]
        errors = [get_pair_error(folder, pair) for pair in matched if pair]
        if len(errors) >= MIN_PAIRS and min(errors) > LIMIT_PX:
            found["wrong_photos"].append(camera.name)
        elif len(errors) < MIN_PAIRS or np.median(errors) > LIMIT_PX:
            found["undecided_photos"].append(camera.name)
    return found


def get_share_on_mask(
    folder: Path, splats: np.ndarray, cameras: list[Camera]
) -> float | None:
    shares = []
    for camera in cameras:
        mask = read_mask(folder, camera.name)
        if mask is None or not mask.any():
            continue
        pixels, depth = project(splats, camera)
        in_frame = is_in_frame(pixels, depth, camera)
        columns, rows = pixels[in_frame].astype(int).T
        shares.append(np.mean(mask[rows, columns] > 127) if in_frame.any() else 0.0)
    return round(float(np.median(shares)), 3) if len(shares) >= MIN_PAIRS else None


def is_good(part: str, error: float) -> bool:
    return error >= LIMIT_ON_MASK if part == "object_on_mask" else error <= LIMIT_PX


def judge(
    errors: dict[str, float | None],
    wrong_errors: dict[str, dict[str, float | None]],
    suspects: dict[str, list[str]],
) -> dict[str, str]:
    bad = [
        f"{part} is {error}"
        for part, error in errors.items()
        if error is not None and not is_good(part, error)
    ]
    bad += [f"camera of {photo} is wrong" for photo in suspects["wrong_photos"]]
    if bad:
        return {"result": "not ok", "reason": ", ".join(bad)}

    unclear = [f"no {part}" for part, error in errors.items() if error is None]
    unclear += [
        f"{photo} agrees with too few photos" for photo in suspects["undecided_photos"]
    ]
    for wrong, parts in wrong_errors.items():
        unclear += [
            f"{part} does not notice: {wrong}"
            for part, error in parts.items()
            if part != "object_on_mask" and error is not None and is_good(part, error)
        ]
    if unclear:
        return {"result": "cannot decide", "reason": ", ".join(unclear)}
    return {"result": "ok"}


def check_scene(folder: Path) -> dict:
    if not (folder / "images").exists():
        return {"result": "cannot decide", "reason": "no photos", "pairs": 0}
    if not (folder / "sparse/0").exists():
        return {"result": "cannot decide", "reason": "no cameras", "pairs": 0}
    scene = read_scene(folder)
    cameras = read_cameras(folder)
    matcher = PhotoMatcher(folder, hides_people=scene.get("mask_white") == "keep")
    pairs = match_photos(cameras, matcher)
    counts = {"pairs": len(pairs), "matches": sum(len(p.first_px) for p in pairs)}
    if len(pairs) < MIN_PAIRS:
        reason = f"only {len(pairs)} photos show the same thing as another photo"
        return {"result": "cannot decide", "reason": reason, **counts}

    photo_px = max(pairs[0].first.width, pairs[0].first.height)
    depth_maps = [read_depth(folder, pair.first.name) for pair in pairs]
    clouds = read_clouds(folder)
    object_splats = None
    if scene.get("mask_white") == "object" and "splat" in clouds:
        object_splats = read_object_splats(folder)

    def measure(wrong: str | None) -> dict[str, float | None]:
        turned = [turn_wrong(p, wrong) if wrong else p for p in pairs]
        measured: dict[str, float | None] = {}
        if wrong != OTHER_UP:
            measured["cameras_px"] = get_median_px(
                [get_view_errors(pair) for pair in turned], photo_px
            )
            if any(depth_map is not None for depth_map in depth_maps):
                measured["depth_px"] = get_median_px(
                    [
                        get_transfer_errors(pair, depth_map)
                        for pair, depth_map in zip(turned, depth_maps, strict=True)
                        if depth_map is not None
                    ],
                    photo_px,
                )
        for part, cloud in clouds.items():
            errors = [
                get_transfer_errors(pair, draw_depth_map(cloud, pair.first, cell_px=8))
                for pair in turned
            ]
            measured[f"{part}_px"] = get_median_px(errors, photo_px)
        if object_splats is not None:
            measured["object_on_mask"] = get_share_on_mask(
                folder, object_splats, [pair.first for pair in turned]
            )
        return measured

    errors = measure(None)
    wrong_errors = {wrong: found for wrong in WRONG_POSES if (found := measure(wrong))}
    cameras_px = errors["cameras_px"]
    are_most_good = cameras_px is not None and is_good("cameras_px", cameras_px)
    suspects = judge_suspects(folder, cameras, pairs if are_most_good else [], matcher)
    worst_pair_px = max(np.median(get_view_errors(pair)) for pair in pairs)
    return {
        **judge(errors, wrong_errors, suspects),
        **counts,
        "worst_pair_px": round(float(min(worst_pair_px, photo_px)), 2),
        **suspects,
        "errors": errors,
        "wrong": wrong_errors,
    }
