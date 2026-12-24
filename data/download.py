import hashlib
import random
import struct
import time
import zipfile
import zlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from io import BytesIO
from itertools import accumulate, count, pairwise
from pathlib import Path
from urllib.parse import quote

import requests
from requests.adapters import HTTPAdapter
from requests.exceptions import ChunkedEncodingError, HTTPError, Timeout

NETWORK_ERRORS = (
    requests.exceptions.ConnectionError,
    ChunkedEncodingError,
    HTTPError,
    Timeout,
)
# Together more than 5 minutes, because Hugging Face counts requests per 5 minutes.
PAUSES_IN_SECONDS = (1, 2, 4, 8, 16, 32, 64, 120, 120)

session = requests.Session()
session.headers["Accept-Encoding"] = "identity"
session.mount("https://", HTTPAdapter(pool_maxsize=64))

# Only the first request for a file goes to the source, the next ones go straight
# to the address it redirected to.
redirects: dict[str, str] = {}


@dataclass(frozen=True)
class RemoteFile:
    """`checksum` is `sha256:<hex>`, `md5:<hex>` or `git:<hex>`, the name git gives a file."""

    url: str
    size: int | None = None
    checksum: str | None = None


def pause_or_raise(url: str, error: requests.RequestException, failures: int) -> None:
    retry_after = ""
    tries = len(PAUSES_IN_SECONDS)
    if error.response is not None:
        status = error.response.status_code
        retry_after = error.response.headers.get("Retry-After", "")
        if status == 404:
            # Hugging Face sometimes says for a few seconds that a file does not exist.
            tries = 4
        elif status != 429 and status < 500:
            tries = 0
    if failures >= tries:
        raise error
    pause = PAUSES_IN_SECONDS[failures] * random.uniform(1, 1.5)
    if retry_after.isdigit():
        pause = max(pause, int(retry_after))
    print(f"{url}: trying again in {pause:.0f} s: {error}")
    time.sleep(pause)


def read_range(
    file: RemoteFile, start: int = 0, end: int | None = None
) -> Iterator[bytes]:
    """Yields the bytes from `start` up to `end`. Goes on where a connection broke."""
    position = start
    failures = 0
    while position != end:
        headers = {}
        if position > 0 or end is not None:
            last_byte = "" if end is None else end - 1
            headers["Range"] = f"bytes={position}-{last_byte}"
        address = redirects.get(file.url, file.url)
        try:
            with session.get(
                address, headers=headers, stream=True, timeout=60
            ) as response:
                response.raise_for_status()
                if headers and response.status_code != 206:
                    raise ValueError(f"{file.url}: the server cannot send a part")
                redirects[file.url] = response.url
                for chunk in response.iter_content(1 << 20):
                    yield chunk
                    position += len(chunk)
                    failures = 0
                return
        except NETWORK_ERRORS as error:
            redirects.pop(file.url, None)
            expired = (
                address != file.url
                and error.response is not None
                and error.response.status_code in (401, 403)
            )
            if not expired:
                pause_or_raise(file.url, error, failures)
                failures += 1


def read_checked(file: RemoteFile) -> Iterator[bytes]:
    algorithm, _, expected = (file.checksum or "sha256:").partition(":")
    if algorithm == "git":
        digest = hashlib.sha1(f"blob {file.size}\0".encode())
    else:
        digest = hashlib.new(algorithm)
    size = 0
    for chunk in read_range(file):
        digest.update(chunk)
        size += len(chunk)
        yield chunk
    if file.size not in (None, size):
        raise ValueError(f"{file.url}: {size} bytes instead of {file.size}")
    if expected not in ("", digest.hexdigest()):
        raise ValueError(
            f"{file.url}: wrong checksum, {algorithm} is {digest.hexdigest()} "
            f"instead of {expected}"
        )


def read_file(file: RemoteFile) -> bytes:
    return b"".join(read_checked(file))


def save_file(file: RemoteFile, path: Path) -> None:
    with path.open("wb") as output:
        output.writelines(read_checked(file))


def list_hugging_face_files(
    repository: str, revision: str, folder: str = ""
) -> dict[str, RemoteFile]:
    """Returns all files of a dataset below `folder`, by their path in the repository."""
    datasets = "https://huggingface.co"
    page = (
        f"{datasets}/api/datasets/{repository}/tree/{revision}/{quote(folder)}"
        "?recursive=true"
    )
    files = {}
    while page:
        for failures in count():
            try:
                response = session.get(page, timeout=60)
                response.raise_for_status()
                break
            except NETWORK_ERRORS as error:
                pause_or_raise(page, error, failures)
        for entry in response.json():
            if entry["type"] != "file":
                continue
            path = entry["path"]
            files[path] = RemoteFile(
                url=f"{datasets}/datasets/{repository}/resolve/{revision}/{quote(path)}",
                size=entry["size"],
                checksum=f"sha256:{entry['lfs']['oid']}"
                if "lfs" in entry
                else f"git:{entry['oid']}",
            )
        page = response.links.get("next", {}).get("url")
    return files


class RemoteZip:
    """Reads single members of a zip without downloading the rest.

    A split zip is the list of its parts in order, with the `.zip` part last.
    Many threads can read at the same time.
    """

    def __init__(self, *parts: RemoteFile) -> None:
        self.parts = parts
        self.part_starts = list(accumulate(self._sizes(parts), initial=0))
        self.members = self._read_directory()

    @staticmethod
    def _sizes(parts: Sequence[RemoteFile]) -> Iterator[int]:
        for part in parts:
            if part.size is None:
                raise ValueError(f"{part.url}: reading a zip needs its size")
            yield part.size

    def _read_bytes(self, start: int, end: int) -> bytes:
        chunks = []
        for part, (part_start, part_end) in zip(
            self.parts, pairwise(self.part_starts), strict=True
        ):
            if start < part_end and end > part_start:
                chunks += read_range(
                    part,
                    max(start, part_start) - part_start,
                    min(end, part_end) - part_start,
                )
        return b"".join(chunks)

    def _read_directory(self) -> dict[str, zipfile.ZipInfo]:
        archive_end = self.part_starts[-1]
        tail_start = max(0, archive_end - (1 << 17))
        tail = self._read_bytes(tail_start, archive_end)
        directory_end = tail.rfind(b"PK\5\6")
        if directory_end < 0:
            raise ValueError(f"{self.parts[-1].url} is not the end of a zip")
        (directory_size,) = struct.unpack_from("<I", tail, directory_end + 12)
        if tail[: directory_end - 16].endswith(b"PK\6\7"):
            directory_end -= 76
            (directory_size,) = struct.unpack_from("<Q", tail, directory_end + 40)

        directory_end += tail_start
        directory = self._read_bytes(directory_end - directory_size, directory_end)
        # `zipfile` refuses split zips, but it reads their directory when it stands alone.
        end_record = struct.pack(
            "<4s4H2IH", b"PK\5\6", 0, 0, 0, 0, directory_size, 0, 0
        )
        with zipfile.ZipFile(BytesIO(directory + end_record)) as directory_only:
            return {member.filename: member for member in directory_only.infolist()}

    def read(self, name: str) -> bytes:
        member = self.members[name]
        start = self.part_starts[member.volume] + member.header_offset
        # The length of the header is only known after reading it: 30 bytes, the name
        # and extra fields that are almost always shorter than 1,024 bytes.
        longest_header = 30 + len(name.encode()) + 1024
        end = start + longest_header + member.compress_size
        content = self._read_bytes(start, min(end, self.part_starts[-1]))
        name_length, extra_length = struct.unpack_from("<2H", content, 26)
        content_start = 30 + name_length + extra_length
        content = content[content_start : content_start + member.compress_size]
        if member.compress_type == zipfile.ZIP_DEFLATED:
            content = zlib.decompress(content, wbits=-15)
        checksum = zlib.crc32(content)
        if checksum != member.CRC:
            raise ValueError(
                f"{name}: wrong checksum, crc32 is {checksum:08x} "
                f"instead of {member.CRC:08x}"
            )
        return content
