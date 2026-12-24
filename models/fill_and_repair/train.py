import json
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import modal
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline
from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
from diffusers.training_utils import _collate_lora_metadata
from peft import LoraConfig, get_peft_model_state_dict
from safetensors import safe_open
from safetensors.torch import save_file

from models.fill_and_repair.infer import encode, load_klein
from models.fill_and_repair.lpips import Lpips
from models.fill_and_repair.pairs import Draw, PairLoader, Sample, to_tensor
from models.fill_and_repair.texts import Texts
from shared.modal_jobs import Checkpoint

SAMPLES_PER_UPDATE = 2
KEEP_EVERY = 500


@dataclass(frozen=True)
class Stage:
    variant: str
    learning_rate: float


# Stage 1 learns on the noisy latents of the base model, stage 2 against blur on the
# finished picture of the 4-step model. Section 5.5 of research/fill_and_repair.md.
STAGES = {1: Stage("base", 1e-4), 2: Stage("4-step", 2e-5)}


def plan_draws(seed: int = 0) -> list[Draw]:
    """The 9,000 samples of the whole run.

    The first 2,400 are balanced, so that a test after them shows which job learns.
    Over the whole run half of the samples are repair.
    """
    luck = random.Random(seed)
    jobs = []
    for repair, others in ((800, 800), (3700, 1450)):
        part = repair * ["repair"] + others * ["inpainting", "hidden_areas"]
        jobs += luck.sample(part, len(part))
    draws = []
    with_two_pictures = 0
    for number, job in enumerate(jobs):
        with_two_pictures += job != "repair"
        large = job != "repair" and with_two_pictures > 2250
        draws.append(Draw(1 if number < 6750 else 2, job, 768 if large else 512))
    return draws


def predict(
    pipe: Flux2KleinPipeline,
    noisy: torch.Tensor,
    slots: list[torch.Tensor],
    text: torch.Tensor,
    level: float,
) -> torch.Tensor:
    """One pass of the model with exactly the input that the stock pipeline builds."""
    dtype = pipe.transformer.dtype
    height, width = noisy.shape[2:]
    tokens = [pipe._pack_latents(latents) for latents in (noisy.to(dtype), *slots)]
    places = [pipe._prepare_latent_ids(noisy), pipe._prepare_image_ids(slots)]
    made = pipe.transformer(
        hidden_states=torch.cat(tokens, dim=1),
        # The pipeline rounds this number to bf16 before it divides by 1000.
        timestep=torch.tensor([1000 * level], device=pipe.device).to(dtype) / 1000,
        guidance=None,
        encoder_hidden_states=text,
        txt_ids=pipe._prepare_text_ids(text).to(pipe.device),
        img_ids=torch.cat(places, dim=1).to(pipe.device),
        return_dict=False,
    )[0]
    return made[:, : height * width].mT.reshape(noisy.shape).float()


def decode(
    pipe: Flux2KleinPipeline, vae: AutoencoderKLFlux2, latents: torch.Tensor
) -> torch.Tensor:
    spread = (vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).sqrt()
    latents = latents * spread + vae.bn.running_mean.view(1, -1, 1, 1)
    latents = pipe._unpatchify_latents(latents).to(vae.dtype)
    return vae.decode(latents, return_dict=False)[0].float()


class Learner:
    """The frozen model of one stage, the LoRA on top of it and its optimiser."""

    def __init__(self, number: int, weights: Path, seed: int) -> None:
        self.number = number
        self.pipe = load_klein(weights, STAGES[number].variant, "cuda")
        self.pipe.vae.requires_grad_(False)
        transformer = self.pipe.transformer.requires_grad_(False)
        torch.manual_seed(seed)
        transformer.add_adapter(
            LoraConfig(
                r=64,
                lora_alpha=64,
                init_lora_weights="gaussian",
                target_modules=[
                    *("to_k", "to_q", "to_v", "to_out.0", "to_qkv_mlp_proj"),
                    *(
                        f"single_transformer_blocks.{block}.attn.to_out"
                        for block in range(len(transformer.single_transformer_blocks))
                    ),
                ],
            )
        )
        self.lora = {
            name: weight
            for name, weight in transformer.named_parameters()
            if weight.requires_grad
        }
        # The model computes in bf16, as it does in use. A small step would get lost in
        # bf16, so the optimiser works on exact copies.
        self.exact = {name: w.detach().float() for name, w in self.lora.items()}
        self.optimiser = torch.optim.AdamW(
            self.exact.values(), STAGES[number].learning_rate, weight_decay=1e-4
        )
        if number == 2:
            self.small_vae = AutoencoderKLFlux2.from_pretrained(
                weights / "small-decoder", dtype=torch.bfloat16
            ).to("cuda")
            self.small_vae.requires_grad_(False)
            self.lpips = Lpips(weights)

    def choose_level(self, tokens: int, luck: torch.Generator) -> float:
        if self.number == 1:
            return 1 - torch.randint(1000, (), generator=luck).item() / 1000
        steps = np.linspace(1, 1 / 4, 4)
        self.pipe.scheduler.set_timesteps(
            sigmas=steps, mu=compute_empirical_mu(tokens, len(steps))
        )
        return self.pipe.scheduler.sigmas[torch.randint(4, (), generator=luck)].item()

    def find_loss(
        self, sample: Sample, text: torch.Tensor, luck: torch.Generator
    ) -> tuple[torch.Tensor, float]:
        """What is inside the mask counts three times as much as the rest."""
        slots = [encode(self.pipe, picture) for picture in sample.slots]
        clean = encode(self.pipe, sample.target).float()
        noise = torch.randn(clean.shape, generator=luck).to(clean.device)
        level = self.choose_level(clean.shape[2] * clean.shape[3], luck)
        noisy = (1 - level) * clean + level * noise
        made = predict(self.pipe, noisy, slots, text, level)
        weight = 1 + 2 * (to_tensor(sample.mask, clean.device) > 0).float()
        if self.number == 1:
            miss = made - (noise - clean)
            return (F.avg_pool2d(weight, 16) * miss**2).mean(), level
        picture = decode(self.pipe, self.small_vae, noisy - level * made)
        truth = to_tensor(sample.target, clean.device) / 127.5 - 1
        distance = (weight * (picture - truth).abs()).mean()
        return distance + 2 * self.lpips(picture, truth, weight), level

    def update(self) -> None:
        for name, weight in self.lora.items():
            self.exact[name].grad = weight.grad.float()
            weight.grad = None
        torch.nn.utils.clip_grad_norm_(self.exact.values(), 1.0)
        self.optimiser.step()
        self.use_exact()

    def use_exact(self) -> None:
        with torch.no_grad():
            for name, weight in self.lora.items():
                weight.copy_(self.exact[name])

    def save(self, path: Path, done: int) -> None:
        tensors = dict(self.exact)
        for name, weight in self.exact.items():
            for moment in ("exp_avg", "exp_avg_sq"):
                tensors[f"{name} {moment}"] = self.optimiser.state[weight][moment]
        updates = self.optimiser.state[weight]["step"].item()
        facts = {"done": done, "stage": self.number, "updates": updates}
        save_file(tensors, path, {name: str(fact) for name, fact in facts.items()})

    def load(self, path: Path) -> None:
        """Stage 2 takes over only the weights of stage 1, its own moments start new."""
        with safe_open(path, "pt", "cuda") as saved:
            facts = saved.metadata()
            for name, weight in self.exact.items():
                weight.copy_(saved.get_tensor(name))
                if int(facts["stage"]) == self.number:
                    self.optimiser.state[weight] = {
                        "step": torch.tensor(float(facts["updates"])),
                        "exp_avg": saved.get_tensor(f"{name} exp_avg"),
                        "exp_avg_sq": saved.get_tensor(f"{name} exp_avg_sq"),
                    }
        self.use_exact()

    def save_for_use(self, folder: Path) -> None:
        transformer = self.pipe.transformer
        Flux2KleinPipeline.save_lora_weights(
            folder,
            transformer_lora_layers=get_peft_model_state_dict(transformer),
            **_collate_lora_metadata({"transformer": transformer}),
        )


def train(
    run: Path,
    draws: Sequence[Draw],
    pairs: Path,
    weights: Path,
    volume: modal.Volume,
    seed: int = 0,
    save_seconds: float = 180,
    repeatable: bool = False,
) -> str:
    """Trains one LoRA for all jobs on these draws and returns the name of its weights.

    `run` keeps two files. `log.jsonl` has one line per sample, and `state.safetensors`
    has all that is needed to go on. A run that finds a state goes on behind it, so
    a run that was stopped, or one that gets more draws later, starts where it was.
    Every 500 samples and at the end the LoRA goes to `weights/trained`, and there
    FillAndRepair finds it by its name.

    `repeatable` gives the same weights bit for bit when the same samples are trained
    again. It takes a fifth more time on an A100 and three fifths more on an L40S.
    """
    torch.use_deterministic_algorithms(repeatable)
    loader = PairLoader(pairs, draws, seed)
    texts = Texts(weights, "cuda")
    state = Checkpoint(run / "state.safetensors", volume, save_seconds)
    log = run / "log.jsonl"
    run.mkdir(parents=True, exist_ok=True)
    done = 0
    if state.path.exists():
        with safe_open(state.path, "pt") as saved:
            done = int(saved.metadata()["done"])
        log.write_text("".join(log.read_text().splitlines(keepends=True)[:done]))
        print(f"{run.name} has {done} of {len(draws)} samples.", flush=True)

    while done < len(draws):
        stage = draws[done].stage
        learner = Learner(stage, weights, seed)
        if state.path.exists():
            learner.load(state.path)
        samples = loader.load_from(done)
        while done < len(draws) and draws[done].stage == stage:
            started = time.perf_counter()
            sample = next(samples)
            waited = time.perf_counter() - started
            torch.cuda.reset_peak_memory_stats()
            luck = torch.Generator().manual_seed(1_000_000 * seed + done)
            text = texts.for_job(sample.draw.job, sample.description)
            loss, level = learner.find_loss(sample, text, luck)
            (loss / SAMPLES_PER_UPDATE).backward()
            done += 1
            is_last = done == len(draws) or draws[done].stage != stage
            if done % SAMPLES_PER_UPDATE == 0 or is_last:
                learner.update()
            facts = {
                "sample": done,
                "stage": stage,
                "job": sample.draw.job,
                "size": sample.draw.size,
                "level": round(level, 3),
                "loss": loss.item(),
                "seconds": round(time.perf_counter() - started, 3),
                "waited": round(waited, 3),
                "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            }
            with log.open("a") as lines:
                lines.write(json.dumps(facts) + "\n")
            if done % 50 == 0:
                print(json.dumps(facts), flush=True)

            if done % KEEP_EVERY == 0 or is_last:
                learner.save_for_use(weights / "trained" / f"{run.name}-{done:05d}")
                state.save(partial(learner.save, done=done))
            elif done % SAMPLES_PER_UPDATE == 0:
                state.save_when_due(partial(learner.save, done=done))
        del learner, samples
        torch.cuda.empty_cache()
    return f"{run.name}-{done:05d}"
