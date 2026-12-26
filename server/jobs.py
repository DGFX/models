import json
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import PurePath

import modal
from pydantic import BaseModel

from server.files import LIFETIME, file_of, refuse_large_file
from server.money import (
    GRACE_SECONDS,
    Expense,
    ledger_key,
    reserve,
    settle,
    usd_per_second,
    write_expense,
)
from server.pages import Camera, JobStart, Page, SettingValue, runnable
from server.problem import Problem
from server.records import (
    EVERYONE,
    new_id,
    now,
    one_at_a_time,
    records,
    runs,
    uploads,
)
from shared.app_jobs import TOO_SLOW

RUNS_PER_HOUR = 10
LONGEST_WAIT_FOR_A_MACHINE = timedelta(minutes=10)
OPEN_STATES = ("queued", "running")
STOPPED = "The run stopped because of a problem on our side. Please try again."
NO_SUCH_JOB = "There is no such run. It may be older than 7 days."


class JobRequest(BaseModel):
    model: str
    file: str | None = None
    sample: str | None = None
    settings: dict[str, SettingValue] = {}


class PlannedJob(BaseModel):
    model: str
    start: JobStart
    file: dict
    camera: Camera | None
    settings: dict[str, SettingValue]
    seconds: float

    @property
    def usd(self) -> float:
        return self.seconds * self.usd_per_second

    @property
    def usd_per_second(self) -> float:
        return usd_per_second(self.start.cores, self.start.memory_gib)

    @property
    def most_seconds(self) -> int:
        return max(120, round(3 * self.seconds))

    @property
    def timeout(self) -> int:
        return self.most_seconds + GRACE_SECONDS


def sample_key(model: str, sample: str) -> str:
    return f"sample:{model}:{sample}"


def plan(person: str, request: JobRequest, pages: dict[str, Page]) -> PlannedJob:
    if (request.file is None) == (request.sample is None):
        raise Problem("Please choose one file or one sample.")
    page, accepted, _ = runnable(pages, request.model)
    file_id = request.file
    camera = None
    if request.sample is not None:
        published = records.get(sample_key(page.id, request.sample))
        written = next((it for it in page.samples if it.id == request.sample), None)
        if published is None or written is None:
            raise Problem("There is no such sample.", 404)
        file_id = published["file"]
        camera = written.camera
    file = file_of(person, str(file_id))
    if file["splats"] is None:
        raise Problem("This file is not complete yet. Please send the rest first.", 409)
    if PurePath(file["stored_as"]).suffix not in accepted.types:
        raise Problem("This model does not read this type of file.")
    refuse_large_file(file["bytes"], accepted.max_bytes)
    if file["splats"] > accepted.max_splats:
        raise Problem(f"This model takes up to {accepted.max_splats:,} splats.")
    return plan_on(page, file, camera, request.settings)


def plan_on(
    page: Page, file: dict, camera: Camera | None, settings: dict[str, SettingValue]
) -> PlannedJob:
    _, _, start = runnable({page.id: page}, page.id)
    checked = page.checked_settings(settings)
    seconds = start.seconds.start + start.seconds.per_million_splats * (
        file["splats"] / 1e6
    )
    for name, per_million in start.seconds.per_million_of.items():
        seconds += per_million * min(float(checked[name]), file["splats"]) / 1e6
    return PlannedJob(
        model=page.id,
        start=start,
        file=file,
        camera=camera,
        settings=checked,
        seconds=round(seconds, 1),
    )


def start(person: str, planned: PlannedJob) -> dict:
    settle_open_jobs()
    job_id = new_id()
    started_at = now()
    with one_at_a_time():
        job_ids = records.get(f"jobs:{person}", [])
        if person != EVERYONE:
            refuse_too_many_runs(job_ids, started_at)
        longest = planned.timeout + GRACE_SECONDS
        reserve(job_id, started_at, longest * planned.usd_per_second)
        try:
            call = spawn(job_id, planned)
        except modal.exception.Error as error:
            print("start failed:", type(error).__name__)
            write_expense(job_id, started_at, 0)
            raise Problem("The run could not start. Please try again.", 503) from error
        job = {
            "id": job_id,
            "person": person,
            "model": planned.model,
            "call": call.object_id,
            "timeout": planned.timeout,
            "usd_per_second": planned.usd_per_second,
            "state": "queued",
            "step": None,
            "progress": 0,
            "error": None,
            "settings": planned.settings,
            "forecast": {"usd": round(planned.usd, 6), "seconds": planned.seconds},
            "usd": None,
            "seconds": None,
            "file": planned.file,
            "camera": planned.camera.model_dump() if planned.camera else None,
            "has_input_view": False,
            "result": None,
            "started_at": started_at,
            "deleted_at": deletion_time(person, planned.file, started_at),
        }
        records[f"job:{job_id}"] = job
        records[f"jobs:{person}"] = [job_id, *job_ids]
    return job


def deletion_time(person: str, file: dict, started_at: datetime) -> datetime | None:
    return None if person == EVERYONE else file["deleted_at"] or started_at + LIFETIME


def refuse_too_many_runs(job_ids: list[str], at: datetime) -> None:
    an_hour_ago = at - timedelta(hours=1)
    recent = []
    for job_id in job_ids[:RUNS_PER_HOUR]:
        job = records.get(f"job:{job_id}")
        if job is None:
            continue
        if job["state"] in OPEN_STATES:
            raise Problem("One of your runs is still going. Wait until it ends.", 409)
        if job["started_at"] > an_hour_ago:
            recent.append(job["started_at"])
    if len(recent) >= RUNS_PER_HOUR:
        opens_at = min(recent) + timedelta(hours=1)
        raise Problem(
            f"You had {RUNS_PER_HOUR} runs in one hour. "
            f"The next one can start at {opens_at:%H:%M} UTC.",
            429,
        )


def spawn(job_id: str, planned: PlannedJob) -> modal.FunctionCall:
    return (
        modal.Function.from_name(planned.start.app, planned.start.function)
        .with_options(
            volumes={
                "/input": uploads.with_mount_options(
                    sub_path=planned.file["id"], read_only=True
                ),
                "/output": runs.with_mount_options(sub_path=job_id),
            },
            timeout=planned.timeout,
        )
        .spawn(
            file=planned.file["stored_as"],
            splats=planned.file["splats"],
            settings=planned.settings,
            most_seconds=planned.most_seconds,
        )
    )


def job_of(person: str | None, job_id: str) -> dict:
    job = records.get(f"job:{job_id}")
    if (
        job is None
        or job["person"] not in (person, EVERYONE)
        or (job["deleted_at"] and job["deleted_at"] <= now())
    ):
        raise Problem(NO_SUCH_JOB, 404)
    return refreshed(job)


def jobs_of(person: str, model: str | None) -> Iterator[dict]:
    for job_id in records.get(f"jobs:{person}", []):
        job = records.get(f"job:{job_id}")
        if job and model in (None, job["model"]) and job["deleted_at"] > now():
            yield refreshed(job)


def refreshed(job: dict) -> dict:
    if job["state"] not in OPEN_STATES:
        return job
    report = read_report(job["id"])
    call = modal.FunctionCall.from_id(job["call"])
    is_late = now() > job["started_at"] + LONGEST_WAIT_FOR_A_MACHINE + timedelta(
        seconds=job["timeout"]
    )
    try:
        answer = call.get(timeout=0)
    except modal.exception.FunctionTimeoutError:
        answer = {"error": TOO_SLOW, "seconds": job["timeout"] + GRACE_SECONDS}
    except (
        modal.exception.FunctionCallError,
        modal.exception.RemoteError,
        modal.exception.InputCancellation,
        modal.exception.OutputExpiredError,
    ) as error:
        print("run ended by itself:", type(error).__name__)
        answer = {"error": STOPPED}
    except TimeoutError:
        if not is_late:
            state = "running" if report else "queued"
            return job | {"state": state} | report
        call.cancel()
        answer = {"error": TOO_SLOW}
    return ended(job, answer)


def read_report(job_id: str) -> dict:
    try:
        text = b"".join(runs.read_file(f"{job_id}/progress.json"))
        report = json.loads(text)
    except (FileNotFoundError, modal.exception.NotFoundError, json.JSONDecodeError):
        return {}
    return {key: report[key] for key in ("step", "progress", "has_input_view")} | {
        "seconds_so_far": report["seconds"]
    }


def ended(job: dict, answer: dict) -> dict:
    report = read_report(job["id"])
    seconds = answer.get("seconds", report.get("seconds_so_far", 0))
    usd = round(seconds * job["usd_per_second"], 6)
    error = answer.get("error")
    result = None
    if error is None:
        made = PurePath(answer["result"])
        result = {
            "name": f"{PurePath(job['file']['name']).stem}-{answer['splats']}{made.suffix}",
            "stored_as": made.name,
            "bytes": answer["bytes"],
            "splats": answer["splats"],
        }
    job = (
        job
        | report
        | {
            "state": "failed" if error else "done",
            "error": error,
            "usd": usd,
            "seconds": round(seconds, 1),
            "result": result,
        }
    )
    if error is None:
        job["progress"] = 1
    settle(job["id"], job["started_at"], usd)
    records[f"job:{job['id']}"] = job
    return job


def settle_open_jobs() -> None:
    today = now()
    for month in {ledger_key(today), ledger_key(today - timedelta(days=1))}:
        ledger: dict[str, Expense] = records.get(month, {})
        for expense_id, expense in ledger.items():
            if expense["is_reserved"] and (job := records.get(f"job:{expense_id}")):
                refreshed(job)


def public(job: dict) -> dict:
    address = f"/api/jobs/{job['id']}"
    file = job["file"]
    result = job["result"]
    shown = {
        key: job[key]
        for key in (
            *("id", "model", "state", "step", "progress", "error", "settings"),
            *("forecast", "usd", "seconds", "started_at", "deleted_at"),
        )
    }
    shown["input"] = {
        "name": file["name"],
        "bytes": file["bytes"],
        "splats": file["splats"],
        "view_url": f"{address}/input-view" if job["has_input_view"] else None,
    }
    if job["camera"]:
        shown["input"]["camera"] = job["camera"]
    shown["result"] = result and {
        "name": result["name"],
        "bytes": result["bytes"],
        "splats": result["splats"],
        "url": f"{address}/result",
        "view_url": f"{address}/result-view",
    }
    return shown
