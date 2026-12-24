from pathlib import Path

from models.fill_and_repair.infer import Answer, FillAndRepair
from models.fill_and_repair.jobs import JOBS
from models.fill_and_repair.lpips import Lpips
from models.fill_and_repair.pairs import Pair, fill_slots, list_pairs, read_pair
from models.fill_and_repair.sheets import draw_sheet


def look(weights: Path, root: Path) -> dict[str, bytes]:
    """Shows what the untrained model does with the made-up examples.

    Prints numbers and returns the sheets. The repairs run three times: with the right
    clean pictures, with those of another place, and with the right ones and another
    seed. The last one shows how much two answers differ by chance alone.
    """
    model = FillAndRepair(weights)
    lpips = Lpips(weights)
    pairs: dict[str, list[Pair]] = {job: [] for job in JOBS}
    for path, facts in list_pairs(root):
        pairs[facts["job"]].append(read_pair(path, facts))

    def describe(answer: Answer) -> str:
        drift = answer.drift
        if drift.zoom is None or drift.shift is None or drift.colour_change is None:
            return f"not measured | | | | {drift.do_not_use}"
        right, down = drift.shift
        colours = ", ".join(f"{change:+.0f}" for change in drift.colour_change)
        left = "" if drift.shift_left is None else f"{drift.shift_left:.2f}"
        return (
            f"{100 * drift.zoom - 100:+.2f}% | {right:+.1f}, {down:+.1f} | {colours} | "
            f"{left} | {drift.do_not_use or ''}"
        )

    sheets = {}
    for job, examples in pairs.items():
        print(
            f"\n{job}\n\n| Place | Damage | Error inside | LPIPS inside | Zoom | "
            "Shift (px) | Colour change | Shift left (px) | Do not use |\n"
            "|---|---|---|---|---|---|---|---|---|"
        )
        rows = []
        for pair in examples:
            answer = model(job, pair.pictures, pair.mask, seed=0)
            error, distance = lpips.compare_inside(
                answer.picture, pair.target, pair.mask
            )
            print(
                f"| {pair.scene[:8]} | {pair.damage} | {error:.1f} | {distance:.3f} | "
                f"{describe(answer)} |",
                flush=True,
            )
            slots = fill_slots(job, pair.pictures, pair.mask)
            rows.append([*slots, answer.picture, pair.target])
        headings = [*JOBS[job].slots, "RESULT, untrained", "truth"]
        for part in (0, 5):
            sheets[f"{job}_{part // 5 + 1}"] = draw_sheet(
                f"First look at the untrained model: {job.replace('_', ' ')}",
                headings,
                rows[part : part + 5],
                200 if job == "repair" else 260,
            )

        if job != "repair":
            continue
        print(
            "\nThe same repairs with clean pictures of a wrong place\n\n"
            "| Place | LPIPS inside: broken | right place | wrong place | other seed | "
            "Right against wrong place | Against other seed |\n|---|---|---|---|---|---|---|"
        )
        compared = []
        for number, pair in enumerate(examples):
            other = examples[(number + 5) % len(examples)]
            strange = [pair.pictures[0], *other.pictures[1:]]
            right = rows[number][-2]
            wrong = model(job, strange, pair.mask, seed=0).picture
            again = model(job, pair.pictures, pair.mask, seed=1).picture
            against_truth = [
                lpips.compare_inside(picture, pair.target, pair.mask)[1]
                for picture in (pair.pictures[0], right, wrong, again)
                if picture
            ]
            against_each_other = [
                lpips.compare_inside(right, picture, pair.mask)[1]
                for picture in (wrong, again)
            ]
            numbers = [*against_truth, *against_each_other]
            print(
                f"| {pair.scene[:8]} | {' | '.join(f'{n:.3f}' for n in numbers)} |",
                flush=True,
            )
            slots = fill_slots(job, strange, pair.mask)
            compared.append([*slots, wrong, right, pair.target])
        headings = [
            *(
                slot if slot in ("broken render", "mask") else f"WRONG {slot}"
                for slot in JOBS[job].slots
            ),
            "result, wrong place",
            "result, right place",
            "truth",
        ]
        for part in (0, 5):
            sheets[f"wrong_place_{part // 5 + 1}"] = draw_sheet(
                "First look at the untrained model: clean pictures of a wrong place",
                headings,
                compared[part : part + 5],
                180,
            )
    return sheets
