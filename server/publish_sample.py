import sys
import time

import modal

from server.files import add_file, check, drop
from server.jobs import OPEN_STATES, plan_on, refreshed, sample_key, start
from server.money import CHECK_USD_PER_SECOND, settle
from server.pages import read_pages, runnable
from server.records import APP, EVERYONE, now, records


def publish(model: str, sample_id: str) -> None:
    page, accepted, _ = runnable(read_pages(), model)
    sample = next(sample for sample in page.samples if sample.id == sample_id)

    file = add_file(EVERYONE, f"{sample.id}.ply", ".ply", 0)
    make = modal.Function.from_name(APP, "make_sample")
    try:
        size, seconds = make.remote(
            file["id"], sample.script, sample.download and sample.download.model_dump()
        )
    except Exception:
        drop(file)
        settle(f"check-{file['id']}", file["announced_at"], 0)
        raise
    settle(f"sample-{file['id']}", now(), seconds * CHECK_USD_PER_SECOND)
    file["bytes"] = file["received"] = size
    file["splats"] = check(file, accepted.max_splats)
    records[f"file:{file['id']}"] = file
    print(f"{file['splats']:,} splats, {file['bytes'] / 1e6:.1f} MB")

    job = start(EVERYONE, plan_on(page, file, sample.camera, sample.settings))
    while job["state"] in OPEN_STATES:
        time.sleep(3)
        job = refreshed(records[f"job:{job['id']}"])
        print(job["state"], job["step"], job["progress"], flush=True)
    if job["error"]:
        sys.exit(job["error"])
    print(f"{job['usd']} USD, {job['seconds']} s, forecast {job['forecast']}")

    before = records.get(sample_key(model, sample_id))
    records[sample_key(model, sample_id)] = {"file": file["id"], "job": job["id"]}
    if before:
        records.pop(f"file:{before['file']}", None)
        records.pop(f"job:{before['job']}", None)


if __name__ == "__main__":
    publish(*sys.argv[1:])
