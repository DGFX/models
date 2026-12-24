"""Finds scenes of one source that show the same place, by matching their photos."""

import csv
import os
import time
from argparse import ArgumentParser
from collections.abc import Mapping, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass
from itertools import chain
from operator import attrgetter
from pathlib import Path

# The photos are already spread over the threads, so NumPy must not add its own.
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import cv2
import modal
import numpy as np
from numpy.typing import NDArray

from data.copying import SCENES, WORK, image, list_folders, volume
from data.scene import encode, is_finished, read_image, spread
from shared.modal_jobs import Job, paid, run_job

WORDS = 64
LOOKALIKES = 50
points_of = attrgetter("points")
CORES = 8

app = modal.App(image=image)


@dataclass(frozen=True)
class Photo:
    """`corners` are in pixels, `features` holds one SIFT feature for each of them."""

    path: Path
    corners: NDArray[np.float32]
    features: NDArray[np.uint8]


@dataclass(frozen=True)
class PhotoMatch:
    """`corners` are the numbers of the matching corners, one row per match."""

    first: Photo
    second: Photo
    corners: NDArray[np.intp]

    @property
    def points(self) -> int:
        return len(self.corners)


@dataclass(frozen=True)
class ScenePair:
    """`points` match in the best pair of photos, which is the picture.

    `photos` of the first scene, out of the `compared` ones, have at least 25 matching
    points in the second one.
    """

    first: str
    second: str
    points: int
    photos: int
    compared: int
    picture: bytes

    @property
    def proof(self) -> str:
        """Photos of different places had up to 15 matching points in BlendedMVS.

        In Megalith up to 24, by the name of the photographer or a number plate. Its
        scenes have one photo, so that one has to be enough.
        """
        if self.photos >= min(3, self.compared):
            return "strong"
        return "weak" if self.points > 15 else "none"


def read_photo(path: Path) -> Photo | None:
    corners, features = cv2.SIFT.create(nfeatures=600).detectAndCompute(
        read_image(path, cv2.IMREAD_GRAYSCALE), None
    )
    if len(corners) < 20:
        return None
    return Photo(
        path,
        np.array(cv2.KeyPoint.convert(corners), np.float32),
        features.astype(np.uint8),
    )


def unit_features(photo: Photo) -> NDArray[np.float32]:
    """Square roots, because they tell SIFT features apart better (RootSIFT)."""
    features = photo.features.astype(np.float32)
    return np.sqrt(features / features.sum(1, keepdims=True))


def choose_words(photos: Sequence[Photo]) -> NDArray[np.float32]:
    chosen = photos[:: len(photos) // 300 + 1]
    features = np.concatenate([unit_features(photo)[::3] for photo in chosen])
    cv2.setRNGSeed(0)
    stop = (cv2.TERM_CRITERIA_MAX_ITER, 15, 0)
    _, _, words = cv2.kmeans(features, WORDS, None, stop, 1, cv2.KMEANS_PP_CENTERS)
    return words.astype(np.float32)


def summarise(photo: Photo, words: NDArray[np.float32]) -> NDArray[np.float32]:
    """Returns one vector. Photos that look alike have similar ones (VLAD)."""
    features = unit_features(photo)
    nearest = np.argmax(features @ words.T - (words**2).sum(1) / 2, axis=1)
    has_word = np.eye(WORDS, dtype=np.float32)[nearest]
    offsets = has_word.T @ features - has_word.sum(0)[:, None] * words
    offsets /= np.linalg.norm(offsets, axis=1, keepdims=True) + 1e-6
    return (offsets / np.linalg.norm(offsets)).ravel()


def choose_pairs(
    summaries: Mapping[str, NDArray[np.float32]], threads: Executor
) -> list[tuple[str, str]]:
    """Pairs every scene with the `LOOKALIKES` scenes that look most like it.

    To match all pairs would take hours when a source has thousands of scenes.
    """
    scenes = list(summaries)
    everything = np.concatenate(list(summaries.values()))
    first_rows = np.cumsum([0, *map(len, summaries.values())])[:-1]

    def pair_up(index: int) -> list[tuple[int, int]]:
        likeness = (everything @ summaries[scenes[index]].T).max(1)
        likeness_of_scenes = np.maximum.reduceat(likeness, first_rows)
        likeness_of_scenes[index] = -np.inf
        others = np.argsort(-likeness_of_scenes)[: min(LOOKALIKES, len(scenes) - 1)]
        return [(min(index, other), max(index, other)) for other in others.tolist()]

    pairs = set(chain.from_iterable(threads.map(pair_up, range(len(scenes)))))
    return [(scenes[first], scenes[second]) for first, second in sorted(pairs)]


def match_photos(first: Photo, second: Photo) -> PhotoMatch:
    similarity = unit_features(first) @ unit_features(second).T
    rows = np.arange(len(similarity))
    nearest = similarity.argmax(1)
    best = similarity[rows, nearest]
    is_mutual = similarity.argmax(0)[nearest] == rows
    # The nearest feature has to be clearly nearer than the next one. The square of
    # the distance between two unit vectors is 2 - 2 * similarity.
    similarity[rows, nearest] = -1
    is_clear = 1 - best < 0.8**2 * (1 - similarity.max(1))
    chosen = np.flatnonzero(is_mutual & is_clear)
    corners = np.stack([chosen, nearest[chosen]], axis=1)

    fits = None
    if len(corners) >= 12:
        # Keeps the matches that one movement of the camera can explain.
        _, fits = cv2.findFundamentalMat(
            first.corners[corners[:, 0]],
            second.corners[corners[:, 1]],
            cv2.FM_RANSAC,
            1.5,
            0.999,
            2000,
        )
    if fits is None:
        return PhotoMatch(first, second, corners[:0])
    return PhotoMatch(first, second, corners[fits.ravel() == 1])


def draw_match(match: PhotoMatch) -> bytes:
    def corners(photo: Photo) -> list[cv2.KeyPoint]:
        return [cv2.KeyPoint(float(x), float(y), 1) for x, y in photo.corners]

    picture = cv2.drawMatches(
        read_image(match.first.path, cv2.IMREAD_COLOR),
        corners(match.first),
        read_image(match.second.path, cv2.IMREAD_COLOR),
        corners(match.second),
        [cv2.DMatch(int(first), int(second), 0) for first, second in match.corners],
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_NOT_DRAW_SINGLE_POINTS,
    )
    height, width = picture.shape[:2]
    size = 1200, round(height * 1200 / width)
    return encode(".jpg", cv2.resize(picture, size, interpolation=cv2.INTER_AREA))


@app.function(volumes={str(SCENES): volume.read_only()})
@paid
def find_pairs(
    source: str, scenes: Sequence[str], photos_per_scene: int, shown: int
) -> list[ScenePair]:
    cv2.setNumThreads(1)
    started = time.monotonic()
    folder = SCENES / source
    # More threads than cores, because they also wait for the volume. Each one needs up
    # to 250 MB for a photo of 1024 px.
    with ThreadPoolExecutor(4 * CORES) as threads:
        reading = {
            scene: threads.map(
                read_photo,
                spread((folder / scene / "images").rglob("*.jpg"), photos_per_scene),
            )
            for scene in scenes
            if is_finished(folder / scene)
        }
        photos = {
            scene: usable
            for scene, found in reading.items()
            if (usable := list(filter(None, found)))
        }
    read = time.monotonic()
    words = choose_words([photo for scene in photos for photo in photos[scene]])
    summaries = {
        scene: np.stack([summarise(photo, words) for photo in photos[scene]])
        for scene in photos
    }

    def match_scenes(
        pair: tuple[str, str], photo_pairs: int, tries: int
    ) -> list[PhotoMatch]:
        """Matches the pairs of photos that look most alike, best match first.

        Each photo is tried with the `tries` photos that look most like it.
        """
        first, second = pair
        likeness = summaries[first] @ summaries[second].T
        most_alike = np.argsort(-likeness.max(1))[:photo_pairs]
        matches = [
            max(
                (
                    match_photos(photos[first][i], photos[second][j])
                    for j in np.argsort(-likeness[i])[:tries]
                ),
                key=points_of,
            )
            for i in most_alike
        ]
        return sorted(matches, key=points_of, reverse=True)

    def look_closer(pair: tuple[str, str]) -> ScenePair:
        matches = match_scenes(pair, photos_per_scene, tries=3)
        return ScenePair(
            *pair,
            points=matches[0].points,
            photos=sum(match.points >= 25 for match in matches),
            compared=len(matches),
            picture=draw_match(matches[0]),
        )

    with ThreadPoolExecutor(CORES) as threads:
        pairs = choose_pairs(summaries, threads)
        quick = threads.map(lambda pair: match_scenes(pair, 4, tries=1)[0], pairs)
        points = [match.points for match in quick]
        best = sorted(zip(points, pairs, strict=True), reverse=True)[:shown]
        found = list(threads.map(look_closer, [pair for _, pair in best]))

    matched = time.monotonic()
    print(
        f"{len(photos)} scenes, {sum(map(len, photos.values()))} photos: "
        f"{read - started:.0f} s for reading, "
        f"{matched - read:.0f} s for {len(pairs)} pairs of scenes"
    )
    return sorted(found, key=lambda pair: (pair.photos, pair.points), reverse=True)


def write_pairs(pairs: Sequence[ScenePair], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "pairs.csv").open("w", newline="") as table:
        rows = csv.writer(table)
        rows.writerow(["proof", "points", "photos", "first", "second", "picture"])
        for number, pair in enumerate(pairs, start=1):
            picture = f"{number:03d}.jpg"
            (folder / picture).write_bytes(pair.picture)
            rows.writerow(
                [pair.proof, pair.points, pair.photos, pair.first, pair.second, picture]
            )
            print(
                f"{picture} proof: {pair.proof}, {pair.points} matching points, "
                f"{pair.photos} photos, {pair.first} and {pair.second}"
            )


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument(
        "folder", type=Path, help="gets the pairs with the best proof and their photos"
    )
    parser.add_argument("--photos-per-scene", type=int, default=40)
    parser.add_argument(
        "--shown", type=int, default=60, help="more, if the last pair still has a proof"
    )
    options = parser.parse_args()
    job = Job(
        name="same-place",
        work=WORK,
        note=f"searches {options.source} for scenes that show the same place",
        expected_minutes=5,
        max_minutes=20,
        cores=CORES,
        memory_gib=12,
    )
    scenes = list_folders(options.source)
    request = options.source, scenes, options.photos_per_scene, options.shown
    (pairs,) = run_job(job, find_pairs, [request])
    write_pairs(pairs, options.folder)
