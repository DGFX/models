import time
from collections.abc import AsyncIterator, Collection
from datetime import timedelta
from pathlib import Path, PurePath

import modal

from server.money import reserve, settle, usd_per_second
from server.pages import Page
from server.problem import Problem
from server.records import (
    APP,
    EVERYONE,
    new_id,
    now,
    one_at_a_time,
    records,
    uploads,
)

LIFETIME = timedelta(days=7)
UPLOADS = Path("/uploads")
CHECK_CORES = 2
CHECK_GIB = 4
CHECK_TIMEOUT = 110
CHECK_USD_PER_SECOND = usd_per_second(CHECK_CORES, CHECK_GIB)
UNREADABLE = "This file could not be read. Please try another one."
NO_SUCH_FILE = "There is no such file. It may be older than 7 days."


def announce(person: str, name: str, size: int, pages: Collection[Page]) -> dict:
    kind = PurePath(name).suffix.lower()
    inputs = [page.input for page in pages if page.job and page.input]
    if not any(kind in accepted.types for accepted in inputs):
        types = sorted({kind for accepted in inputs for kind in accepted.types})
        raise Problem(f"Please choose a splat file: {', '.join(types)}.")
    refuse_large_file(size, max(accepted.max_bytes for accepted in inputs))
    if size <= 0:
        raise Problem("This file is empty.")
    return add_file(person, name, kind, size)


def add_file(person: str, name: str, kind: str, size: int) -> dict:
    """Holds back the money for the check, so that no upload is in vain."""
    file_id = new_id()
    announced_at = now()
    with one_at_a_time():
        reserve(f"check-{file_id}", announced_at, CHECK_TIMEOUT * CHECK_USD_PER_SECOND)
    file = {
        "id": file_id,
        "person": person,
        "name": PurePath(name).name[:200],
        "stored_as": f"input{kind}",
        "bytes": size,
        "received": 0,
        "splats": None,
        "announced_at": announced_at,
        "deleted_at": None if person == EVERYONE else announced_at + LIFETIME,
    }
    records[f"file:{file['id']}"] = file
    return file


def refuse_large_file(size: int, limit: int) -> None:
    if size > limit:
        raise Problem(
            f"This file has {size / 1e6:,.0f} MB. The limit is {limit / 1e6:,.0f} MB.",
            413,
        )


def file_of(person: str, file_id: str) -> dict:
    file = records.get(f"file:{file_id}")
    if (
        file is None
        or file["person"] not in (person, EVERYONE)
        or (file["deleted_at"] and file["deleted_at"] <= now())
    ):
        raise Problem(NO_SUCH_FILE, 404)
    return file


async def receive(file: dict, offset: int, chunks: AsyncIterator[bytes]) -> int:
    path = UPLOADS / file["id"] / file["stored_as"]
    path.parent.mkdir(exist_ok=True)
    path.touch()
    if not 0 <= offset <= min(file["received"], path.stat().st_size):
        raise Problem("A part of the file got lost. Please send the file again.", 409)
    end = offset
    with path.open("r+b") as target:
        target.seek(offset)
        async for chunk in chunks:
            end += len(chunk)
            if end > file["bytes"]:
                raise Problem("The file is bigger than announced.", 413)
            target.write(chunk)
    return end


def check(file: dict, most_splats: int) -> int:
    began = time.monotonic()
    seconds = None
    answer: dict = {"error": UNREADABLE}
    try:
        answer = (
            modal.Function.from_name(APP, "check_splats")
            .with_options(
                volumes={
                    "/input": uploads.with_mount_options(
                        sub_path=file["id"], read_only=True
                    )
                }
            )
            .remote(file["stored_as"], most_splats)
        )
        seconds = answer["seconds"]
    except modal.exception.Error as error:
        print("check failed:", type(error).__name__)
    finally:
        seconds = seconds or time.monotonic() - began
        settle(
            f"check-{file['id']}",
            file["announced_at"],
            seconds * CHECK_USD_PER_SECOND,
        )
    if "error" in answer:
        raise Problem(answer["error"])
    return answer["splats"]


def drop(file: dict) -> None:
    records.pop(f"file:{file['id']}", None)
    uploads.remove_file(f"/{file['id']}", recursive=True)
