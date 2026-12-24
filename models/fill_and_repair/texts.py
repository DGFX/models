from pathlib import Path

import torch
from diffusers import Flux2KleinPipeline
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer, Qwen3ForCausalLM

from models.fill_and_repair.jobs import JOBS


class Texts:
    """Turns the text of a job into what the model reads.

    The fixed texts are encoded once and stored, always filled up to 512 words the
    same way. Only a description needs the text encoder, which takes 8 GB.
    """

    def __init__(self, weights: Path, device: str) -> None:
        self.folder = weights / "4-step"
        self.stored = weights / "texts.safetensors"
        self.device = device
        self.encoder: Flux2KleinPipeline | None = None
        if not self.stored.exists():
            texts = {name: job.text for name, job in JOBS.items()}
            encoded = {name: self.encode(text) for name, text in texts.items()}
            save_file(encoded | {"empty": self.encode("")}, self.stored)
        self.fixed = load_file(self.stored, device)

    def encode(self, text: str) -> torch.Tensor:
        if self.encoder is None:
            self.encoder = Flux2KleinPipeline(
                scheduler=None,
                vae=None,
                transformer=None,
                tokenizer=AutoTokenizer.from_pretrained(self.folder / "tokenizer"),
                text_encoder=Qwen3ForCausalLM.from_pretrained(
                    self.folder / "text_encoder", dtype=torch.bfloat16
                ).to(self.device),
            )
        with torch.no_grad():
            return self.encoder.encode_prompt(text, device=self.device)[0]

    def for_job(self, job: str, description: str | None = None) -> torch.Tensor:
        if not description:
            return self.fixed[job]
        return self.encode(f"{JOBS[job].text} {description}")
