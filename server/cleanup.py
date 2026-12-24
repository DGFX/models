from datetime import datetime

from server.jobs import OPEN_STATES, refreshed
from server.records import EVERYONE, one_at_a_time, records, runs, uploads


def delete_old_things(at: datetime) -> list[str]:
    folders = [
        (volume, kind, entry.path.strip("/"))
        for volume, kind in ((uploads, "file"), (runs, "job"))
        for entry in volume.listdir("/")
    ]
    deleted = [key for key in list(records.keys()) if is_over(key, at)]
    for key in deleted:
        records.pop(key, None)
    for volume, kind, folder in folders:
        if records.get(f"{kind}:{folder}") is None:
            volume.remove_file(f"/{folder}", recursive=True)
            deleted.append(f"{kind} folder")
    return deleted


def is_over(key: str, at: datetime) -> bool:
    """Reads every record, because Modal drops one that nobody read for 7 days."""
    record = records.get(key)
    kind, _, name = key.partition(":")
    if record is None:
        return False
    if kind in ("link", "session"):
        return record["expires_at"] <= at
    if kind == "job" and record["state"] in OPEN_STATES:
        refreshed(record)
    if kind in ("file", "job"):
        return record["deleted_at"] is not None and record["deleted_at"] <= at
    if kind == "jobs" and name != EVERYONE:
        with one_at_a_time():
            records[key] = [it for it in records[key] if records.get(f"job:{it}")]
    return False
