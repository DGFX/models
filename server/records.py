import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import modal

APP = "dgfx-models-web"
EVERYONE = "everyone"
UPLOADS = Path("/uploads")

records = modal.Dict.from_name(f"{APP}-records", create_if_missing=True)
uploads = modal.Volume.from_name(f"{APP}-files", create_if_missing=True, version=2)
runs = modal.Volume.from_name(f"{APP}-runs", create_if_missing=True, version=2)

LOCK_SECONDS = 60
one_at_a_time_here = threading.Lock()


def new_id() -> str:
    return uuid4().hex


def now() -> datetime:
    return datetime.now(UTC)


@contextmanager
def one_at_a_time() -> Generator[None]:
    with one_at_a_time_here:
        while not records.put(
            "lock", {"until": time.time() + LOCK_SECONDS}, skip_if_exists=True
        ):
            lock = records.get("lock")
            if lock and lock["until"] < time.time():
                records.pop("lock", None)
            time.sleep(0.1)
        try:
            yield
        finally:
            records.pop("lock", None)
