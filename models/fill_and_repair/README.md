# Fill and repair

Takes a view of a splat that is broken or has holes, together with a few clean pictures of the same place, and returns the finished view. The brush fixer, inpainting, image to splat and the style changer will all use it.

**Nothing is trained yet.** Today the call runs the published model as it is. All pictures and numbers on this page come from made-up examples, which only test the code.

| | |
|---|---|
| State | in progress |
| Commercial use | yes. FLUX.2 [klein] 4B decides it: Apache-2.0 on its model page and in the repo of its authors |
| Input | the job, its pictures in a fixed order, a mask and a seed. Both sides are multiples of 16 px, together at most 1024 x 1024 px |
| Output | the finished picture, what the model changed outside the mask, and a reason if the view must not be used |
| Runs on | L40S: 0.9 to 4.4 s, 0.0006 to 0.0028 USD and 9 to 10 GB per picture (measured on 2026-12-24) |
| Weights | only the published ones so far, 7.9 GB for a call. They are on the Modal volume `dgfx-models-fill-and-repair`, and `jobs.py` and `on_modal.py` pin their revisions |

## Call it

The call needs a GPU and the weights, so it runs inside a function on Modal with the image and the volume of [on_modal.py](on_modal.py).

```python
from models.fill_and_repair.infer import FillAndRepair

model = FillAndRepair(WEIGHTS)
answer = model("repair", [broken, clean_a, moved, None], mask, seed=0)
if answer.drift.do_not_use:
    print(answer.drift.do_not_use)
else:
    answer.picture.save("repaired.png")
```

| Job | Pictures, in this order | White in the mask |
|---|---|---|
| `repair` | the broken render, a clean view, a clean photo moved into this camera by depth, a second clean view | what may be repaired |
| `inpainting` | the view, a finished picture of the same place | the hole |
| `hidden_areas` | the render, the photo of the user | what the photo does not show |

- All pictures are as large as the mask.
- `None` stands for a picture that does not exist. Only the first one must be there.
- Pure green (0, 255, 0) means that nothing is known. For `repair`, paint the empty pixels of the broken render and of the moved photo in this green. For the other two jobs the call paints the mask green itself.
- Outside the mask the answer is exactly the first picture.
- For `hidden_areas`, `look_from` turns the photo into the render, and the mask is white where its `known` is false ([how](../../shared/README.md#one-photo-to-a-thin-splat)).
- `trained` takes our weights by name, once they exist. `variant="base"` takes the model with 50 steps.
- `description` is a short text such as "worn oak floor". **Only our own code may write it, never a visitor.** The model card of FLUX.2 asks for a content filter wherever people type free text, and we have none yet.

`answer.drift` says what the model did outside the mask, where nothing should change:

| Field | Meaning |
|---|---|
| `zoom`, `shift`, `colour_change` | measured and already taken out of the picture |
| `shift_left` | the shift in px that is left after that, for the worst tenth of the blocks |
| `do_not_use` | `None`, or the reason: more than 1 px is left, the model repainted the outside, or there is too little to measure |

**It does not look inside the mask.** A green hole or a wrong object in there gives no warning.

## Speed and price

The whole call, median of five, with the whole model on the card. The price is for the card, 4 cores and 16 GiB of memory on 2026-12-24.

| Pictures | Size | L40S | A10 | Memory used |
|---|---|---|---|---|
| 2 | 512 px | 0.86 s, 0.00055 USD | 2.24 s, 0.00081 USD | 8.6 GB |
| 5 | 512 px | 1.63 s, 0.00104 USD | 4.25 s, 0.00154 USD | 8.9 GB |
| 2 | 768 px | 2.00 s, 0.00128 USD | 5.17 s, 0.00188 USD | 9.4 GB |
| 5 | 768 px | 4.40 s, 0.00282 USD | 11.27 s, 0.00409 USD | 9.9 GB |

**Take the L40S.** It is 2.6 times faster, and a picture costs a third less. The mask counts as a picture, so `repair` has five. Loading the model takes 3 to 4 s. A description needs 8 GB more, and 0.06 s on the L40S or 0.18 s on the A10.

## Result

There is no result yet, because there is no trained model and no test on real splats. [Section 6 of the note](../../research/fill_and_repair.md#6-evaluation) says what we will compare and when a job counts as won.

A first look at the published model, ten made-up examples per job, by eye. LPIPS says how different two pictures look, and lower is better. It comes from the code of our training loss, so do not compare it with the numbers of `uv run evaluate`, which will measure the trained model.

| Job | LPIPS inside the mask | What it does | Sheets |
|---|---|---|---|
| Repair | 0.27, broken 0.53 | 7 of 10 are close to the truth. Damage stays where the moved photo is empty | [1](../../research/fill_and_repair/repair_1.jpg), [2](../../research/fill_and_repair/repair_2.jpg) |
| Repair with clean pictures of a wrong place | 0.64 | Paints pieces of the wrong place, so it does use its clean pictures | [1](../../research/fill_and_repair/wrong_place_1.jpg), [2](../../research/fill_and_repair/wrong_place_2.jpg) |
| Inpainting | 0.69 | 4 of 10 are filled well. In 6 at least one hole stays green | [1](../../research/fill_and_repair/inpainting_1.jpg), [2](../../research/fill_and_repair/inpainting_2.jpg) |
| Hidden areas | 0.59 | 2 of 10 are good. The others show the right material in the wrong place | [1](../../research/fill_and_repair/hidden_areas_1.jpg), [2](../../research/fill_and_repair/hidden_areas_2.jpg) |

Outside the mask the model moved nothing by more than 0.1 px in these 30 calls, and no view was refused.

## Method

The model is FLUX.2 [klein] 4B. It turns noise into a picture in four steps and reads the other pictures as extra input. All its weights stay frozen. We will train one LoRA of rank 64 on top, a small set of extra weights, for all three jobs together.

- **Stage 1** teaches the jobs: the base model learns to remove noise from the right answer (flow matching).
- **Stage 2** fights blur: the 4-step model is judged by its finished picture, with L1 and two times LPIPS.
- **What is inside the mask counts three times as much** in both stages.

It won against larger editors because all its parts have a clean licence, it takes several pictures and it needs only four steps. The one rival, GLD, could only win at repairs with the user's own photos and was not tested. [The note](../../research/fill_and_repair.md) has the comparison, the sources and the plan.

Papers this builds on:

- [RobotDLSS](https://arxiv.org/abs/2612.14021), 10 December 2026: several clean pictures as input of the same model, the second stage and its loss.
- [LoRA that empties rooms](https://arxiv.org/abs/2610.34597), 25 October 2026: what a small LoRA on this model can gain.
- [Diffusion Templates](https://arxiv.org/abs/2604.24351), April 2026: putting the known part back between the steps.
- [LPIPS](https://arxiv.org/abs/1801.03924), Zhang et al., January 2018: a part of the loss in stage 2, and the numbers of the first look.

## Data

No training pairs exist yet. The examples on this page are made from ten places:

| Dataset | Licence | Used for | Scenes or pairs |
|---|---|---|---|
| BlendedMVS | CC BY 4.0 | testing the code | 10 places, 30 pairs |

Split: nine belong to `train`, `5c34529873a8df509ae57b58` to `val`. None is a test scene.

### Training pairs

`write_pairs` in [pairs.py](pairs.py) writes the pairs of one job and one place to the folder `<job>/<source>/<scene>`, for example `repair/blendedmvs/5abc2506b53b042ead637d86`:

| File | What it holds |
|---|---|
| `pairs.jsonl` | one line of facts per pair. It is written last, so a place that is not finished is not found |
| `00000.zip`, `00001.zip` and so on | the pictures of one pair each |

| Picture in the zip | What it is |
|---|---|
| `1.png`, `2.png` and so on | the pictures in the order of the job. A missing one has no file |
| `mask.png` | white where the picture may change |
| `target.png` | the right answer |

The facts do not lie in the zip files, because Modal volumes fetched our files whole even when we read only a few bytes of them. A start would first download all pictures.

| Fact | Meaning |
|---|---|
| `job`, `source`, `scene` | the same as in the path |
| `licence` | the licence of the photos |
| `split` | `train`, `val` or `locked`, always the one of the place |
| `damage` | one or two words, for example `needles`, or `none` if the right answer is to change nothing |
| `description` | may be empty |

If you build pairs:

1. Store the first picture without the green for `inpainting` and `hidden_areas`. The mask says where it goes.
2. Outside the mask, make the target equal to the first picture. For a lifted photo this means: the lift outside the mask, the true photo inside it ([how and why](../../research/image_to_splat.md#training-pairs)).
3. Store at least 512 px for `repair` and 768 px for the other two. The loader makes pictures smaller, never larger.
4. Store all the pictures you have. The loader leaves out the third and the fourth picture of a repair in 15% of the samples each, and the description in half of them.

The loader trains on `train` only. It stops with an error at a `locked` place and at a test scene. In 80% of the samples it recolours all pictures of a pair together. We store pictures and not encoded pictures, because encoded ones could not be recoloured. Encoding takes 7 to 9% of a training step.

**Not built yet:** a way to say that some pixels must not count, for example people and number plates.

## Training

No model is trained yet. These are the seconds per sample of the first steps, and the forecast for the plan in section 5.5 of the note:

| Stage | Pictures | Size | L40S | A100 40 GB | H100 | Peak memory |
|---|---|---|---|---|---|---|
| 1 | 5 | 512 px | 1.22 s | 1.03 s | 0.46 s | 30.8 GB |
| 1 | 2 | 512 px | 0.58 s | 0.52 s | 0.23 s | 20.9 GB |
| 1 | 2 | 768 px | 1.42 s | 1.17 s | 0.49 s | 33.2 GB |
| 2 | 5 | 512 px | 1.29 s | 1.09 s | 0.47 s | 33.8 GB |
| 2 | 2 | 768 px | 1.62 s | 1.32 s | 0.58 s | 40.4 GB |
| **Balanced start** | | 2,400 samples | 0.53 h, 1.22 USD | 0.46 h, 1.15 USD | 0.20 h, 0.94 USD | |
| **Whole run** | | 9,000 samples | 2.86 h, 6.59 USD | 2.40 h, 6.02 USD | 1.05 h, 4.85 USD | |

**Take the H100 for training.** It is the cheapest per sample and has room for the text encoder. Its numbers come from only five samples per kind, so compare them with the first 100 steps of the real run.

**The GPU should not wait for data.** One container fetched 6 to 18 new pairs per second from the volume, and it prepares 23 to 37 per second. The training needs at most 4.3 per second on an H100. Both were measured one after the other and on CPU containers, never in one run with new pairs. One L40S container was much slower: it took 40 s for 30 files and 60 samples, and an A100 container 2.3 s. We do not know why. So look at `waited` in `log.jsonl` after the first 100 steps.

Start a run, or go on with one that has stopped:

```sh
uv run python -m models.fill_and_repair train <run> <folder with pairs> --gpu H100 --samples 2400 --minutes 15
```

The run saves its state every three minutes. If Modal stops the container, the next one goes on from there. The same command with more samples continues the run. Every 500 samples the LoRA goes to `weights/trained/<run>-<samples>`, and `trained` in the call takes that name.

## Repeat the proofs

All commands start with `uv run python -m models.fill_and_repair`. Run `weights` and `examples` once before the others. `examples` takes its photos from the volume `dgfx-models-training-scenes`. Each command prints its forecast first and costs less than 0.25 USD.

| Command | What it shows | Result on 2026-12-24 |
|---|---|---|
| `check-measuring` | we plant zooms, shifts and colours in photos and compare them with what the call measures | 16 of 16 hold. Our position is off by 0.01 px, with noise and JPEG 0.06 px. Bent, turned and wrong pictures are refused |
| `speed --gpu A10` | seconds, memory and USD | the table above |
| `first-look` | sheets of the untrained model | the sheets above |
| `check-step` | our training step against the stock pipeline while the LoRA is zero | 14 of 14 hold. Same inputs and same prediction, bit for bit |
| `overfit` | training on one pair per job until the model knows it | 3 of 3 hold. LPIPS in the mask: repair 0.54 to 0.07, inpainting 1.00 to 0.07, hidden areas 1.03 to 0.13. [Sheet](../../research/fill_and_repair/overfit.jpg) |
| `check-saved <name>` | the saved LoRA in the stock pipeline and in our call | 8 of 8 hold. Same picture on the 4-step model for all jobs, and on the base model for inpainting |
| `check-resume` | a run that is killed once in each stage | 4 of 4 hold. It ends with the same weights as a run that was not killed, bit for bit |
| `first-steps --gpu A100-40GB` | seconds and memory of the first 260 samples | the table in Training |

`check-resume` makes the GPU round the same way every time. A normal run does not, because that takes 18% more time on an A100 and 62% more on an L40S. Two normal runs therefore end with slightly different weights.

## Limits

- **Green can stay in a hole,** and `do_not_use` does not notice it.
- **Hidden areas are copied from the same place on the screen,** not from the place where they belong. Training has to fix that.
- **Each view is made alone.** Nothing makes two views of a splat agree yet.

The three worst of the 30 examples by LPIPS, not picked by hand:

1. [Cauldron, inpainting](../../research/fill_and_repair/inpainting_1.jpg), 0.99: both holes stay green.
2. [Bread, inpainting](../../research/fill_and_repair/inpainting_2.jpg), 0.97: the hole stays green.
3. [Succulent, inpainting](../../research/fill_and_repair/inpainting_2.jpg), 0.83: a part of the hole stays green.

## Licences

Each was read on 2026-12-24 on the model page and in the repo of the authors. The repo does not name the small decoder, so for that one there is only the model page.

| Part | Licence | Commercial use |
|---|---|---|
| FLUX.2 [klein] 4B, base and 4-step, with its VAE | Apache-2.0 | yes |
| Qwen3-4B, the text encoder in it | Apache-2.0 | yes |
| FLUX.2 small decoder, only used in training | Apache-2.0 | yes |
| LPIPS weights, only used in training and measuring | BSD-2-Clause by the authors, Apache-2.0 in the copy we load | yes |
| VGG16 weights, only used in training and measuring | BSD-3-Clause | yes |
| Photos of BlendedMVS in the sheets | CC BY 4.0 | yes, with credit |

## Checked by eye

2026-12-24, Claude Opus 5.6, all eight sheets of the first look and the sheet of the overfit. All show the camera of the input, because no splat is involved yet. What I saw stands in the table above and, place by place, in [section 5.10 of the note](../../research/fill_and_repair.md#510-first-look-at-the-untrained-model). No sheet shows people or number plates.
