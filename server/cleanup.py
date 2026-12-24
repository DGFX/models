from datetime import datetime, timedelta

from server.jobs import OPEN_STATES, refreshed, sample_key
from server.pages import read_pages
from server.records import EVERYONE, one_at_a_time, records, runs, uploads

LONGEST_PUBLISHING = timedelta(days=1)


def delete_old_things(at: datetime) -> list[str]:
    folders = [
        (volume, kind, entry.path.strip("/"))
        for volume, kind in ((uploads, "file"), (runs, "job"))
        for entry in volume.listdir("/")
    ]
    shown = shown_samples()
    deleted = [key for key in list(records.keys()) if is_over(key, at, shown)]
    for key in deleted:
        records.pop(key, None)
    for volume, kind, folder in folders:
        if records.get(f"{kind}:{folder}") is None:
            volume.remove_file(f"/{folder}", recursive=True)
            deleted.append(f"{kind} folder")
    return deleted


def shown_samples() -> set[str]:
    """The records that belong to the samples of the pages."""
    shown = set()
    for page in read_pages().values():
        for sample in page.samples:
            key = sample_key(page.id, sample.id)
            if published := records.get(key):
                shown |= {key, f"file:{published['file']}", f"job:{published['job']}"}
    return shown


def is_over(key: str, at: datetime, shown: set[str]) -> bool:
    """Reads every record, because Modal drops one that nobody read for 7 days."""
    record = records.get(key)
    kind, _, name = key.partition(":")
    if record is None:
        return False
    if kind in ("link", "session"):
        return record["expires_at"] <= at
    if kind == "job" and record["state"] in OPEN_STATES:
        refreshed(record)
    if kind == "traffic":
        return name < f"{at:%Y-%m-%d}"
    if kind == "sample":
        return key not in shown
    if kind in ("file", "job"):
        made_at = record["announced_at" if kind == "file" else "started_at"]
        end = record["deleted_at"] or made_at + LONGEST_PUBLISHING
        return key not in shown and end <= at
    if kind == "jobs" and name != EVERYONE:
        with one_at_a_time():
            records[key] = [it for it in records[key] if records.get(f"job:{it}")]
    return False
