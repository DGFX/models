from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from diffusers import Flux2KleinPipeline
from PIL import Image

from models.fill_and_repair.jobs import KLEIN
from models.fill_and_repair.pairs import (
    check_pictures,
    fill_slots,
    to_picture,
    to_tensor,
)
from models.fill_and_repair.protect import Drift, fill_smoothly, protect
from models.fill_and_repair.texts import Texts


@dataclass(frozen=True)
class Answer:
    picture: Image.Image
    drift: Drift


def load_klein(weights: Path, variant: str, device: str) -> Flux2KleinPipeline:
    pipe = Flux2KleinPipeline.from_pretrained(
        weights / variant, text_encoder=None, tokenizer=None, dtype=torch.bfloat16
    )
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


@torch.no_grad()
def encode(pipe: Flux2KleinPipeline, picture: Image.Image) -> torch.Tensor:
    values = pipe.image_processor.preprocess(picture)
    return pipe._encode_vae_image(values.to(pipe.device, pipe.vae.dtype), None)


class FillAndRepair:
    """One call for repair, inpainting and hidden areas.

    The model stays on the card between two calls. `trained` is the name of a folder
    in `weights/trained`. Without it the model is the one that was published.
    """

    def __init__(
        self,
        weights: Path,
        variant: str = "4-step",
        trained: str | None = None,
        device: str = "cuda",
    ) -> None:
        self.klein = KLEIN[variant]
        self.pipe = load_klein(weights, variant, device)
        if trained:
            self.pipe.load_lora_weights(weights / "trained" / trained)
        self.texts = Texts(weights, device)

    def __call__(
        self,
        job: str,
        pictures: Sequence[Image.Image | None],
        mask: Image.Image,
        seed: int,
        # Only our own code may write this, never a visitor: the model card asks for a
        # content filter wherever people type free text, and we have none yet.
        description: str | None = None,
    ) -> Answer:
        """`pictures` follow the slots of the job in jobs.py without the mask.

        `mask` is white where the picture may change. Everywhere else the answer is
        exactly the first picture.
        """
        mask = mask.convert("L").point(lambda value: 255 * (value >= 128))
        check_pictures(job, pictures, mask)
        slots = fill_slots(job, pictures, mask)
        made = self.paint(job, slots, mask, seed, description)
        original = to_tensor(slots[0], self.pipe.device)
        picture, drift = protect(made, original, to_tensor(mask, self.pipe.device) > 0)
        return Answer(to_picture(picture), drift)

    @torch.inference_mode()
    def paint(
        self,
        job: str,
        slots: list[Image.Image],
        mask: Image.Image,
        seed: int,
        description: str | None = None,
    ) -> torch.Tensor:
        """Returns the picture as the model made it, with values from 0 to 1."""
        width, height = mask.size
        # The stock pipeline draws the same noise when it gets a CPU generator.
        noise = torch.randn(
            (1, 128, height // 16, width // 16),
            generator=torch.Generator().manual_seed(seed),
            dtype=torch.bfloat16,
        ).to(self.pipe.device)
        start = self.pipe._pack_latents(noise)
        in_mask = (to_tensor(mask, self.pipe.device) > 0).float()
        # A token covers 16 x 16 px. It is known only when none of them is in the mask.
        may_change = F.max_pool2d(in_mask, 16).flatten(2).mT > 0
        # Encoded as it is, a green hole would colour the known part next to it.
        first = to_tensor(slots[0], self.pipe.device).float()
        without_hole = to_picture(fill_smoothly(first, 1 - in_mask))
        known = self.pipe._pack_latents(encode(self.pipe, without_hole))

        def put_known_back(
            pipe: Flux2KleinPipeline, step: int, time: torch.Tensor, now: dict[str, Any]
        ) -> dict[str, Any]:
            # After the last step nothing is put back. Otherwise the part outside the
            # mask would be our own input, and measuring the drift there proves nothing.
            if step + 1 < pipe.num_timesteps:
                level = pipe.scheduler.sigmas[step + 1]
                as_noisy = (1 - level) * known + level * start
                latents = now["latents"]
                now["latents"] = torch.where(
                    may_change, latents, as_noisy.to(latents.dtype)
                )
            return now

        return self.pipe(
            image=slots,
            prompt_embeds=self.texts.for_job(job, description),
            negative_prompt_embeds=self.texts.fixed["empty"],
            height=height,
            width=width,
            num_inference_steps=self.klein.steps,
            guidance_scale=self.klein.guidance,
            latents=noise,
            output_type="pt",
            callback_on_step_end=put_known_back,
        ).images.float()
