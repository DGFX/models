import gc
import math
import os
import shutil
import signal
import threading
import time
from itertools import cycle, islice
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import modal
import torch
from diffusers import Flux2KleinPipeline
from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoTokenizer, Qwen3ForCausalLM

from models.fill_and_repair.infer import FillAndRepair, encode, load_klein
from models.fill_and_repair.jobs import JOBS, KLEIN
from models.fill_and_repair.lpips import Lpips
from models.fill_and_repair.pairs import (
    Draw,
    Pair,
    fill_slots,
    list_pairs,
    read_pair,
    shrink_pair,
)
from models.fill_and_repair.sheets import draw_sheet
from models.fill_and_repair.texts import Texts
from models.fill_and_repair.train import STAGES, Learner, decode, predict, train
from shared.checks import Checks


def read_examples(pairs: Path) -> dict[str, Pair]:
    first = {facts["job"]: (path, facts) for path, facts in reversed(list_pairs(pairs))}
    return {job: read_pair(*first[job]) for job in JOBS}


def check_step(weights: Path, pairs: Path) -> int:
    """Compares our step with the stock pipeline while the LoRA is still zero."""
    checks = Checks()
    texts = Texts(weights, "cuda").fixed
    for number, stage in STAGES.items():
        stock = load_klein(weights, stage.variant, "cuda")
        learner = Learner(number, weights, seed=0)
        checks.expect(
            not any(w.any() for name, w in learner.lora.items() if "lora_B" in name),
            f"stage {number}: {len(learner.lora)} LoRA tensors, the LoRA adds zero",
        )
        seen: list[tuple[dict[str, Any], torch.Tensor]] = []

        def remember(
            _module: object,
            _inputs: object,
            named: dict[str, Any],
            output: Any,  # noqa: ANN401
            seen: list[tuple[dict[str, Any], torch.Tensor]] = seen,
        ) -> None:
            tensors = {name: t for name, t in named.items() if torch.is_tensor(t)}
            seen.append((tensors, output[0]))

        for pipe in (stock, learner.pipe):
            pipe.transformer.register_forward_hook(remember, with_kwargs=True)

        for job, pair in read_examples(pairs).items():
            slots = fill_slots(job, pair.pictures, pair.mask)
            encoded = [encode(learner.pipe, slot) for slot in slots]
            clean = encode(learner.pipe, pair.target).float()
            noise = torch.randn(clean.shape, device="cuda")
            shift = math.exp(compute_empirical_mu(clean.shape[2] * clean.shape[3], 1))
            same_inputs, same_answers, picture_misses = [], [], []
            for level in (1, 0.8, 0.5, 0.2, 0.05):
                noisy = (1 - level) * clean + level * noise
                seen.clear()
                picture = stock(
                    image=slots,
                    prompt_embeds=texts[job],
                    latents=noisy,
                    num_inference_steps=1,
                    # The pipeline shifts what it gets. This one ends up at `level`.
                    sigmas=[1 / (1 + shift * (1 / level - 1))],
                    guidance_scale=1.0,
                    output_type="pt",
                ).images
                with torch.no_grad():
                    made = predict(learner.pipe, noisy, encoded, texts[job], level)
                    ours = decode(learner.pipe, learner.pipe.vae, noisy - level * made)
                (stock_inputs, stock_answer), (our_inputs, our_answer) = seen
                same_inputs.append(
                    stock_inputs.keys() == our_inputs.keys()
                    and all(
                        torch.equal(stock_inputs[name], our_inputs[name])
                        for name in stock_inputs
                    )
                )
                same_answers.append(torch.equal(stock_answer, our_answer))
                ours = (ours / 2 + 0.5).clamp(0, 1)
                picture_misses.append(255 * (picture - ours).abs().mean().item())
            checks.expect(
                all(same_inputs) and all(same_answers),
                f"stage {number}, {job}, {len(slots)} pictures of {pair.mask.width} px: "
                f"{sum(same_inputs)} of 5 noise levels have the same inputs "
                f"({', '.join(our_inputs)}) and {sum(same_answers)} of 5 the same "
                "prediction, bit for bit",
            )
            checks.expect(
                max(picture_misses) < 1,
                f"stage {number}, {job}: the picture after one step differs by at most "
                f"{max(picture_misses):.3f} of 255 on average",
            )
        del stock, learner, pipe
        gc.collect()
    return checks.failed


def kill_in_each_stage(run: Path, volume: modal.Volume) -> None:
    """Kills this container once per stage, while samples are done but not saved."""
    while True:
        time.sleep(0.02)
        if not (run / "state.safetensors").exists():
            continue
        with safe_open(run / "state.safetensors", "pt") as saved:
            facts = saved.metadata()
        logged = len((run / "log.jsonl").read_text().splitlines())
        killed = run / f"killed-in-stage-{facts['stage']}"
        if logged > int(facts["done"]) and not killed.exists():
            killed.touch()
            volume.commit()
            print(f"Killed after sample {logged}, saved were {facts['done']}.")
            os.kill(os.getpid(), signal.SIGKILL)


def check_resume(weights: Path, pairs: Path, runs: Path, volume: modal.Volume) -> int:
    """Trains the same 16 samples three times. The third run dies twice on its way."""
    draws = [
        Draw(1 if number < 10 else 2, job, 512)
        for number, job in enumerate(islice(cycle(JOBS), 16))
    ]
    trained = {}
    for name in ("whole", "whole-again", "stopped"):
        run = runs / name
        is_stopped = name == "stopped"
        if is_stopped:
            threading.Thread(
                target=kill_in_each_stage, args=(run, volume), daemon=True
            ).start()
        save_seconds = 0 if is_stopped else 180
        train(run, draws, pairs, weights, volume, 0, save_seconds, repeatable=True)
        trained[name] = load_file(run / "state.safetensors", "cuda")

    def largest_difference(name: str) -> float:
        return max(
            (trained["whole"][part] - trained[name][part]).abs().max().item()
            for part in trained["whole"]
        )

    checks = Checks()
    kills = len(list((runs / "stopped").glob("killed-*")))
    checks.expect(kills == 2, f"the run was killed {kills} times, once in each stage")
    moved = max(
        tensor.abs().max().item()
        for part, tensor in trained["whole"].items()
        if part.endswith("lora_B.default.weight")
    )
    checks.expect(moved > 0, f"16 samples move the LoRA by up to {moved:.2g}")
    for name, text in (
        ("whole-again", "a second run that was never stopped"),
        ("stopped", "the run that was killed"),
    ):
        difference = largest_difference(name)
        checks.expect(
            difference == 0,
            f"the weights and moments of {text} differ from those of the first run by "
            f"at most {difference:.2g}",
        )
    shutil.rmtree(runs)
    for name in trained:
        for folder in (weights / "trained").glob(f"{name}-000*"):
            shutil.rmtree(folder)
    volume.commit()
    return checks.failed


def check_overfit(
    weights: Path, pairs: Path, run: Path, volume: modal.Volume
) -> tuple[int, dict[str, bytes]]:
    """Trains on one made-up pair per job until the model knows these three."""
    size = 256
    draws = [
        Draw(1 if number < 1140 else 2, job, size)
        for number, job in enumerate(islice(cycle(JOBS), 1200))
    ]
    with TemporaryDirectory() as folder:
        one_place = Path(folder)
        first = min(facts["scene"] for _, facts in list_pairs(pairs))
        for place in pairs.glob(f"*/*/{first}"):
            link = one_place / place.relative_to(pairs)
            link.parent.mkdir(parents=True)
            link.symlink_to(place)
        examples = [shrink_pair(read_pair(*p), size) for p in list_pairs(one_place)]
        model = FillAndRepair(weights)
        before = [model(p.job, p.pictures, p.mask, 0).picture for p in examples]
        # A pipeline that was used refers to itself, so `del` alone does not free it.
        del model
        gc.collect()
        trained = train(run, draws, one_place, weights, volume)

    model = FillAndRepair(weights, trained=trained)
    lpips = Lpips(weights)
    checks = Checks()
    rows = []
    for pair, untrained in zip(examples, before, strict=True):
        after = model(pair.job, pair.pictures, pair.mask, 0).picture
        first_error, first_distance = lpips.compare_inside(
            untrained, pair.target, pair.mask
        )
        error, distance = lpips.compare_inside(after, pair.target, pair.mask)
        checks.expect(
            distance < first_distance / 2,
            f"{pair.job}: LPIPS inside the mask went from {first_distance:.3f} to "
            f"{distance:.3f}, the error from {first_error:.1f} to {error:.1f} of 255",
        )
        slot = fill_slots(pair.job, pair.pictures, pair.mask)[0]
        rows.append([slot, untrained, after, pair.target])
    headings = ["first picture", "untrained", f"after {len(draws)} samples", "truth"]
    title = "Overfit on purpose: one made-up pair per job. Not a trained model."
    return checks.failed, {"overfit": draw_sheet(title, headings, rows, size)}


def check_saved(weights: Path, pairs: Path, trained: str) -> int:
    """Loads a saved LoRA into the stock pipeline and into our call and compares."""
    checks = Checks()
    encoder = Qwen3ForCausalLM.from_pretrained(
        weights / "4-step" / "text_encoder", dtype=torch.bfloat16
    )
    tokenizer = AutoTokenizer.from_pretrained(weights / "4-step" / "tokenizer")
    examples = read_examples(pairs)
    for variant, jobs in (("4-step", tuple(JOBS)), ("base", ("inpainting",))):
        stock = Flux2KleinPipeline.from_pretrained(
            weights / variant,
            text_encoder=encoder,
            tokenizer=tokenizer,
            dtype=torch.bfloat16,
        ).to("cuda")
        stock.set_progress_bar_config(disable=True)
        stock.load_lora_weights(weights / "trained" / trained)
        ours = FillAndRepair(weights, variant, trained)
        for job in jobs:
            pair = examples[job]
            slots = fill_slots(job, pair.pictures, pair.mask)
            # With this mask nothing is put back, as in the stock pipeline.
            all_white = Image.new("L", pair.mask.size, 255)
            made = ours.paint(job, slots, all_white, seed=3)
            expected = stock(
                image=slots,
                prompt=JOBS[job].text,
                num_inference_steps=KLEIN[variant].steps,
                guidance_scale=KLEIN[variant].guidance,
                generator=torch.Generator().manual_seed(3),
                output_type="pt",
            ).images.float()
            ours.pipe.disable_lora()
            untrained = ours.paint(job, slots, all_white, seed=3)
            ours.pipe.enable_lora()
            changed = 255 * (made - untrained).abs().mean().item()
            checks.expect(
                torch.equal(made, expected),
                f"{variant}, {job}: the stock pipeline and our call give the same "
                f"picture, the largest difference is "
                f"{255 * (made - expected).abs().max().item():.3f} of 255",
            )
            checks.expect(
                changed > 1,
                f"{variant}, {job}: the LoRA changes the picture by {changed:.1f} of 255",
            )
        del stock, ours
        gc.collect()
    return checks.failed
