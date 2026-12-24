import hashlib
from pathlib import Path
from urllib.request import urlopen


def fetch(url: str, sha256: str, target: Path) -> None:
    digest = hashlib.sha256()
    with urlopen(url, timeout=60) as source, target.open("wb") as made:
        while block := source.read(1 << 20):
            digest.update(block)
            made.write(block)
    if digest.hexdigest() != sha256:
        target.unlink()
        raise ValueError("The downloaded file does not have the checksum of the page.")
