import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

from modal.workspace import Workspace

from models.fill_and_repair import on_modal
from shared.modal_jobs import Job, run_job

SHEETS = Path("research/fill_and_repair")


def plan_job(name: str, note: str, minutes: float, gpu: str = "CPU") -> Job:
    return Job(
        name=name,
        work="fill and repair model",
        note=note,
        expected_minutes=minutes,
        max_minutes=9,
        gpu=gpu,
        cores=4,
        memory_gib=16,
    )


def find_usd_per_second(job: Job) -> float:
    return float(job.hourly_usd(Workspace.from_context().billing.rates())) / 3600


def write_sheets(sheets: dict[str, bytes]) -> None:
    SHEETS.mkdir(parents=True, exist_ok=True)
    for name, content in sheets.items():
        path = SHEETS / f"{name}.jpg"
        path.write_bytes(content)
        print(f"{path}, {len(content) / 1000:.0f} KB")


def finish(failed: int) -> None:
    if failed:
        sys.exit(f"{failed} checks failed.")
    print("All checks hold.")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m models.fill_and_repair")
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, text: str, gpu: str = "") -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=text, description=text)
        if gpu:
            command.add_argument("--gpu", default=gpu, help=f"default: {gpu}")
        return command

    add("weights", "download the published weights to our volume")
    add("examples", "make ten pairs per job from real photos")
    add("check-measuring", "measure shifts, zooms and colours that we planted")
    add("speed", "seconds, memory and USD per picture", "L40S")
    add("first-look", "sheets of what the untrained model does", "A10")
    add("check-step", "our training step against the stock pipeline", "L40S")
    add("check-resume", "a training run that is killed twice", "L40S")
    add("overfit", "train on one pair per job until the model knows it", "L40S")
    saved = add("check-saved", "saved weights in the stock pipeline and here", "L40S")
    saved.add_argument("trained", help="the name that overfit or train printed")
    add("first-steps", "the first 260 samples: seconds, memory, forecast", "L40S")
    training = add("train", "train, or go on with a run that has stopped", "L40S")
    training.add_argument("run", help="the name of the run")
    training.add_argument("pairs", help="the folder with the pairs on our volume")
    training.add_argument("--samples", type=int, default=9000)
    training.add_argument("--minutes", type=float, required=True, help="the forecast")
    options = parser.parse_args()
    started = f"{datetime.now(UTC):%m%d-%H%M%S}"

    match options.command:
        case "weights":
            job = plan_job("weights", "the published weights", 4)
            run_job(job, on_modal.download_weights, [()])
        case "examples":
            job = plan_job("examples", "ten made-up pairs per job", 1.5)
            run_job(job, on_modal.make_examples, [()])
        case "check-measuring":
            job = plan_job("check-measuring", "planted shifts, zooms and colours", 2)
            finish(sum(run_job(job, on_modal.run_measuring_check, [()])))
        case "speed":
            job = plan_job("speed", "seconds, memory and USD", 3, options.gpu)
            run_job(job, on_modal.run_speed_test, [(find_usd_per_second(job),)])
        case "first-look":
            job = plan_job("first-look", "the untrained model", 4, options.gpu)
            write_sheets(run_job(job, on_modal.run_first_look, [()])[0])
        case "check-step":
            job = plan_job("check-step", "our step, stock step", 2, options.gpu)
            finish(sum(run_job(job, on_modal.run_step_check, [()])))
        case "check-resume":
            job = plan_job("check-resume", "a run killed twice", 5, options.gpu)
            finish(sum(run_job(job, on_modal.run_resume_check, [(started,)])))
        case "overfit":
            job = plan_job("overfit", "one made-up pair per job", 6, options.gpu)
            inputs = [(f"overfit-{started}",)]
            ((failed, sheets),) = run_job(job, on_modal.run_overfit, inputs)
            write_sheets(sheets)
            finish(failed)
        case "check-saved":
            job = plan_job("check-saved", "saved weights load", 3, options.gpu)
            finish(sum(run_job(job, on_modal.run_saved_check, [(options.trained,)])))
        case "first-steps":
            job = plan_job("first-steps", "seconds and memory", 5, options.gpu)
            inputs = [(f"first-steps-{started}", find_usd_per_second(job))]
            run_job(job, on_modal.run_first_steps, inputs)
        case "train":
            job = Job(
                name="train",
                work="fill and repair model",
                note=f"{options.run}, {options.samples} samples of {options.pairs}",
                expected_minutes=options.minutes,
                max_minutes=1.5 * options.minutes + 10,
                gpu=options.gpu,
                cores=4,
                memory_gib=16,
                retries=3,
            )
            inputs = [(options.run, options.pairs, options.samples)]
            print(run_job(job, on_modal.run_training, inputs)[0])


if __name__ == "__main__":
    main()
