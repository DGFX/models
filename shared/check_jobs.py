import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import UTC, datetime
from decimal import Decimal
from multiprocessing import get_context
from pathlib import Path

import modal

from shared.checks import Checks
from shared.gpu_runs import LOG
from shared.modal_jobs import Checkpoint, FailedInputsError, Job, paid, run_job
from shared.spend import (
    PROJECT,
    BudgetError,
    Reservation,
    open_ledger,
    reserve,
    running_apps,
)

app = modal.App()
image = modal.Image.debian_slim(python_version="3.13").add_local_python_source("shared")
volume = modal.Volume.from_name(
    f"{PROJECT}-check-jobs", create_if_missing=True, version=2
)
WORK = "shared base"
RUNS = tuple(
    f"{PROJECT}-{name}-"
    for name in (
        "check-same-second",
        "check-resume",
        "check-containers",
        "check-failure",
        "check-time",
    )
)


@app.function(image=image, volumes={"/progress": volume})
@paid
def count_through_crash(folder: str, goal: int, crash_at: int) -> tuple[int, int]:
    checkpoint = Checkpoint(Path("/progress") / folder / "count.txt", volume)
    start = int(checkpoint.path.read_text()) if checkpoint.path.exists() else 0
    count = start
    while count < goal:
        count += 1
        checkpoint.save(lambda path, step=count: path.write_text(str(step)))
        if count == crash_at and start == 0:
            os._exit(1)
    return start, count


@app.function(image=image)
@paid
def wait_and_name_container(seconds: float) -> str:
    time.sleep(seconds)
    return os.environ["MODAL_TASK_ID"]


@app.function(image=image)
@paid
def invert(number: float) -> float:
    return 1 / number


def reservation_of(usd: int) -> Reservation:
    return Reservation(WORK, "H100", datetime.now(UTC), Decimal(4), Decimal(usd))


def check_month_limit(checks: Checks) -> None:
    ledger = open_ledger(f"{PROJECT}-check-ledger")
    ledger.clear()
    billed = {"finished": Decimal(30), "running": Decimal(2)}
    reserve(ledger, "running", reservation_of(9), billed)
    others_usd = reserve(ledger, "small", reservation_of(10), billed)
    checks.expect(
        others_usd == 39,
        "32 USD on the bill and a run that may cost 9 and has 2 of them on the bill "
        f"count as {others_usd} USD",
    )
    try:
        reserve(ledger, "one too many", reservation_of(2), billed)
        sentence = "NOT REFUSED"
    except BudgetError as error:
        sentence = str(error)
    checks.expect("could pass 50" in sentence, sentence)

    ledger.clear()

    def try_to_reserve(run: str) -> bool:
        try:
            reserve(ledger, run, reservation_of(9), {"finished": Decimal(35)})
        except BudgetError:
            return False
        return True

    with ThreadPoolExecutor(2) as pool:
        allowed = sum(pool.map(try_to_reserve, ("first", "second")))
    checks.expect(
        allowed <= 1,
        "two runs of 9 USD that start at the same moment when 35 are spent: "
        f"{allowed} of them may start",
    )
    ledger.clear()


def check_run_limit(checks: Checks) -> None:
    job = Job("too-dear", WORK, "", 60, 600, gpu="H200")
    try:
        run_job(job, wait_and_name_container, [(0,)])
        sentence = "NOT REFUSED"
    except BudgetError as error:
        sentence = str(error)
    checks.expect("The limit is 10 USD" in sentence, sentence)


def run_at(moment: float) -> None:
    time.sleep(max(moment - time.time(), 0))
    job = Job("check-same-second", WORK, "one of two runs that start together", 1, 5)
    run_job(job, wait_and_name_container, [(3,)])


def check_same_second(checks: Checks) -> None:
    moment = int(time.time()) + 10
    with ProcessPoolExecutor(2, get_context("spawn")) as pool:
        list(pool.map(run_at, [moment, moment]))
    runs = [
        run
        for run, reservation in open_ledger().items()
        if run.startswith(f"{PROJECT}-check-same-second-")
        and int(reservation.started.timestamp()) == moment
    ]
    checks.expect(
        len(runs) == 2,
        f"two runs started in the same second, and money is reserved for each: {runs}",
    )


def check_resume(checks: Checks) -> None:
    folder = f"{datetime.now(UTC):%m%d-%H%M%S}"
    job = Job("check-resume", WORK, "a container that dies once", 1, 5, retries=2)
    ((start, count),) = run_job(job, count_through_crash, [(folder, 6, 3)])
    volume.remove_file(folder, recursive=True)
    checks.expect(
        (start, count) == (3, 6),
        f"a container died after step 3, the next one went on from step {start} and "
        f"finished step {count}",
    )


def check_container_limit(checks: Checks) -> None:
    job = Job(
        "check-containers", WORK, "six inputs on two containers", 1, 5, containers=2
    )
    names = run_job(job, wait_and_name_container, [(3,)] * 6)
    checks.expect(
        len(set(names)) <= 2,
        f"six inputs ran on {len(set(names))} containers, 2 allowed",
    )


def check_failed_input(checks: Checks) -> None:
    job = Job("check-failure", WORK, "three inputs, and the second one fails", 1, 5)
    answers, reason = {}, "NOTHING"
    try:
        run_job(job, invert, [(1,), (0,), (2,)])
    except FailedInputsError as error:
        answers, reason = error.answers, repr(error.exceptions[0])
    checks.expect(
        answers == {0: 1.0, 2: 0.5},
        f"one of three inputs failed with {reason}, and the error still holds the "
        f"answers of the others: {answers}",
    )


def check_time_limit(checks: Checks) -> None:
    job = Job("check-time", WORK, "a run that never ends", 0.5, 0.5, retries=5)
    started = time.monotonic()
    try:
        run_job(job, wait_and_name_container, [(3600,)])
        ending = "NOT ENDED"
    except ExceptionGroup as error:
        ending = type(error.exceptions[0]).__name__
    minutes = (time.monotonic() - started) / 60
    checks.expect(
        ending != "NOT ENDED" and minutes < 5,
        f"a function that sleeps for an hour, with half a minute reserved and five "
        f"retries allowed, was over after {minutes:.1f} minutes ({ending})",
    )


def logged_costs() -> dict[str, str]:
    with LOG.open(newline="") as log:
        return {
            row["note"]: row["actual_usd"]
            for row in csv.DictReader(log)
            if row["note"].startswith(RUNS)
        }


def main() -> None:
    checks = Checks()
    check_month_limit(checks)
    check_run_limit(checks)
    earlier = logged_costs()
    check_same_second(checks)
    check_resume(checks)
    check_container_limit(checks)
    check_failed_input(checks)
    check_time_limit(checks)
    costs = [usd for note, usd in logged_costs().items() if note not in earlier]
    checks.expect(
        len(costs) == 6 and all(costs),
        "the six runs are in the run log with a forecast and an actual cost",
    )
    left = [app for app in running_apps() if app["description"].startswith(RUNS)]
    checks.expect(not left, "none of the six apps is still there")
    checks.finish()
