import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from itertools import chain

import cv2
import modal
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from data.copying import (
    SCENES,
    WORK,
    CopiedScene,
    Expected,
    FailedScene,
    Machine,
    copy_scene,
    copy_scenes,
    image,
    volume,
)
from data.download import RemoteFile, list_hugging_face_files, read_file, session
from data.scene import LONGEST_SIDE, SceneFacts, SceneWriter
from shared.modal_jobs import Job, paid, run_job

REPOSITORY = "Spawning/megalith-cc0"
REVISION = "3aa3a5760d944af63939db9eaf94fdd6c68af888"
# The biggest originals need more than half a GiB to decode.
MACHINE = Machine(cores=0.5, memory_gib=2, max_containers=10)
PHOTOS_PER_THEME = 600

PERSON = (
    r"\b(?:man|men|woman|women|person|people|boys?|girls?|child|children|kids?|baby|"
    r"couple|crowd|players?|riders?|bikers?|cyclists?|soldiers?|pedestrians?|he|she)\b"
)
# What the captions call the main thing of a photo, right after "The image shows".
SUBJECTS = {
    "people": r"(?:man|men|woman|women|people|boys?|girls?|children|couple)\b(?!')",
    "rooms": r"(?:living room|bedroom|kitchen|bathroom|dining room|classroom|office|"
    r"hallway|corridor|lobby|conference room|room|interior of a "
    r"(?:\w+ )?(?:building|house|church|room|restaurant|store|cathedral|museum))\b",
    "streets": r"(?:street|street scene|alley|alleyway|intersection|crosswalk)\b"
    r"(?! (?:sign|lamp|light|food|art|vendor|performer|market|musician))",
    "nature": r"(?:forest|mountains?|mountain range|lake|river|stream|waterfall|beach|"
    r"desert|valley|meadow|ocean|cliffs?|trees?|flowers?|leaves|mushrooms?|bird|"
    r"butterfly)\b(?! (?:arrangement|bik|house|pot|shop))",
    "objects": r"(?:vase|bowl|cup|mug|teapot|bottle|clock|wristwatch|camera|guitar|"
    r"chair|lamp|toy|shoes?|helmet|bicycle|motorcycle|car|typewriter|telephone|radio|"
    r"basket|bell|coins?|book|figurine|jar|sewing machine|backpack|violin|drum)\b",
}
# Words that may stand between "The image shows" and the main thing.
LEAD_IN = (
    r"the image (?:shows|is a (?:close-up|photograph|landscape photograph)(?: photo)? of) "
    r"(?:(?:a|the) (?:close-up|view|group) of )?"
    r"(?:(?!(?:of|in|on|with|at|from|near|over|by|and|next|through|that)\b)[\w'-]+,? ){0,5}?"
)
THEMES = {theme: re.compile(LEAD_IN + subject) for theme, subject in SUBJECTS.items()}
NOT_A_PLAIN_PHOTO = re.compile(
    r"\b(?:paintings?|drawing|illustration|posters?|screenshot|cartoon|digital|logo|"
    r"map|sign|mural|page|text|statues?|sculptures?|screen|collage|model|miniature)\b"
)

app = modal.App(image=image, volumes={str(SCENES): volume})


@dataclass(frozen=True)
class Photo:
    name: str
    file: RemoteFile
    theme: str
    caption: str
    licence: str
    aesthetic_score: float

    def __str__(self) -> str:
        return self.name


def get_theme(caption: str) -> str | None:
    """Returns nothing when the caption fits no theme or more than one."""
    text = caption.strip().lower()
    first_sentence = text.partition(". ")[0]
    if NOT_A_PLAIN_PHOTO.search(first_sentence):
        return None
    themes = [
        theme for theme, pattern in THEMES.items() if pattern.match(first_sentence)
    ]
    if len(themes) != 1 or (themes != ["people"] and re.search(PERSON, text)):
        return None
    return themes[0]


def read_list() -> pa.Table:
    """Returns the big photos of the list. The names are random, so is their order."""
    files = list_hugging_face_files(REPOSITORY, REVISION)
    parts = [file for path, file in files.items() if path.endswith(".parquet")]
    with ThreadPoolExecutor(2) as threads:
        tables = threads.map(
            lambda part: pq.read_table(
                BytesIO(read_file(part)),
                filters=[
                    [("mime_type", "=", "image/jpeg"), (side, ">=", LONGEST_SIDE)]
                    for side in ("width", "height")
                ],
            ),
            parts,
        )
        return pa.concat_tables(tables).sort_by("id")


def choose_candidates(count: int) -> dict[str, list[dict]]:
    """Returns the first photos of each theme, by theme."""
    candidates: dict[str, list[dict]] = {theme: [] for theme in THEMES}
    for batch in read_list().to_batches(max_chunksize=20_000):
        for row in batch.to_pylist():
            theme = get_theme(row["caption"])
            if theme and len(candidates[theme]) < count:
                candidates[theme].append(row)
        if all(len(rows) == count for rows in candidates.values()):
            return candidates
    raise ValueError({theme: len(rows) for theme, rows in candidates.items()})


def find_size(row: dict) -> int | str:
    """Returns the bytes of a photo, or why it cannot be used."""
    response = session.head(row["url"], timeout=60)
    if response.status_code in (403, 404):
        return "gone"
    response.raise_for_status()
    # The bucket gives the md5 of a file as its tag.
    if response.headers["ETag"].strip('"') != row["hash"]:
        return "not the file of the list"
    return int(response.headers["Content-Length"])


@app.function()
@paid
def list_photos() -> dict[Photo, Expected]:
    """Returns the wanted photos, the themes in turn."""
    candidates = choose_candidates(PHOTOS_PER_THEME * 4 // 3)
    photos = defaultdict(list)
    passed_over = Counter[str]()
    with ThreadPoolExecutor(32) as threads:
        for theme, rows in candidates.items():
            for row, size in zip(rows, threads.map(find_size, rows), strict=True):
                if len(photos[theme]) == PHOTOS_PER_THEME:
                    break
                if isinstance(size, str):
                    passed_over[size] += 1
                else:
                    photo = Photo(
                        name=row["id"],
                        file=RemoteFile(row["url"], size, f"md5:{row['hash']}"),
                        theme=theme,
                        caption=row["caption"].strip(),
                        licence=row["license"],
                        aesthetic_score=row["aesthetic_score"],
                    )
                    photos[theme].append(photo)
    print(f"photos that were passed over: {dict(passed_over)}")
    in_turn = chain.from_iterable(zip(*photos.values(), strict=True))
    # Measured on 49 photos. A copy has 1,024 px, whatever the size of the original.
    return dict.fromkeys(in_turn, Expected(seconds=2, bytes=0.35e6))


def write_photo(photo: Photo, writer: SceneWriter) -> SceneFacts:
    # Decoding here turns the photo upright, and its EXIF data stays behind.
    pixels = cv2.imdecode(
        np.frombuffer(read_file(photo.file), np.uint8), cv2.IMREAD_COLOR
    )
    if pixels is None:
        raise ValueError(f"{photo.file.url} is not a picture")
    writer.write_photo(f"{photo.name}.jpg", pixels.astype(np.uint8))
    return SceneFacts(
        url=photo.file.url,
        revision=REVISION,
        licence=photo.licence,
        credit="Photo from Megalith-10m by Ollin Boer Bohan, CC0 list by Spawning",
        kind="single photo",
        notes=[f"The theme by the caption is {photo.theme}."],
        captions=[photo.caption],
        scores={"aesthetic": photo.aesthetic_score},
    )


@app.function()
@paid
def copy_photo(photo: Photo) -> CopiedScene | FailedScene | None:
    return copy_scene(
        "megalith", photo.name, lambda _, writer: write_photo(photo, writer)
    )


def main(first: int | None) -> None:
    listing = Job(
        name="list-megalith",
        work=WORK,
        note="choose the photos of Megalith",
        expected_minutes=2,
        max_minutes=8,
        cores=2,
        memory_gib=10,
    )
    (photos,) = run_job(listing, list_photos, [()])
    copy_scenes("megalith", copy_photo, photos, MACHINE, first)
