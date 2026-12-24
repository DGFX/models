# Splat reader

Reads a finished Gaussian splat and answers four questions about every single splat in it: from where it was photographed, how much it matters, whether it is broken, and which way its surface faces. Splat to dataset, the compressor and the fixer will all use it.

**Nothing is trained yet, and there are no weights.** The network, its input, its losses and its training loop work. All labels on this page are stand-ins, which means simple rules that need no photos. They test the code and teach nothing useful.

| | |
|---|---|
| State | in progress |
| Commercial use | yes. The code is ours and the network starts from random numbers. Its layout follows LitePT, which is MIT |
| Input | position, logarithm of the size, rotation as (w, x, y, z), opacity from 0 to 1, colour terms of degree 0 to 4. Up to 4 million splats are read at once, a larger file in overlapping tiles |
| Output | one row per splat in the order of the file, with directions in the axes of the file, and a state that says which splats have no answer |
| Runs on | A10: 1 million splats take 0.58 s, 0.0002 USD and 2 GiB (measured on 2026-12-24) |
| Weights | none |

## Call it

The call needs a GPU, so it runs inside a function on Modal with `plain_image` of [jobs.py](jobs.py).

```python
from pathlib import Path

import torch

from models.splat_reader.infer import answer_splats
from models.splat_reader.network import READER, SplatReader
from shared.splats import POSITION, ROTATION, SIZE, read_ply

splat = read_ply(Path("room.ply"))
arrays = (
    splat.columns(POSITION),
    splat.columns(SIZE),
    splat.columns(ROTATION),
    splat.opacities(),
    splat.harmonics(),
)
model = SplatReader(READER).cuda().eval()
answers, states = answer_splats(
    model, READER, *(torch.from_numpy(array).cuda() for array in arrays)
)
```

| Answer | Numbers | Meaning |
|---|---|---|
| `answers["seen"]` | 66 | first how much of the training photos the splat filled, as log(1 + amount / median of the scene). Then 64 directions from which it was seen, which become shares with `softmax`. Last the logarithm of the distance to the nearest camera |
| `answers["importance"]` | 3 | its rank in the scene from 0 to 1, by three measures that [the note](../../research/splat_reader.md#54-heads-labels-and-losses) defines |
| `answers["broken"]` | 4 | floater, spike, blob, next to a hole. Above 0 means yes |
| `answers["normal"]` | 3 | the direction in which the surface faces, not yet of length 1 |
| `states` | 1 | 0 is answered. 1 lies far outside of the scene and 2 has broken numbers, for example NaN. The answers of both are NaN |

The distance is in units of the scene. One unit is the typical distance from a splat to its 8th neighbour, so the scale of a file does not matter.

## Speed and price

One call from main memory to the GPU and back, without reading the file. It is the better of two runs with the untrained network. The prices are for the card, 4 cores and 16 GiB of memory on 2026-12-24.

| Splats | T4 | L4 | A10 | GPU memory |
|---|---|---|---|---|
| 1 million | 0.95 s, 0.00023 USD | 0.77 s, 0.00023 USD | 0.58 s, 0.00021 USD | 2.0 GiB |
| 3 million | 2.28 s, 0.00054 USD | 1.84 s, 0.00054 USD | 1.21 s, 0.00044 USD | 5.2 GiB |
| 8 million | not measured | 6.88 s, 0.00202 USD | 4.67 s, 0.00170 USD | 7.6 GiB |

The files with 3 and 8 million splats are copies of the middle of our test scene, side by side. The 8 million on the L4 ran with an earlier version of the code.

## Result

There is no result yet, because there is no trained model. [Section 6 of the note](../../research/splat_reader.md#6-evaluation) says what we will compare and when a head counts as won.

What exists is a test of the code: the network learns stand-in labels by heart. First it gets two small pieces of a scene, then the whole scene thinned to a tenth. An error that falls to almost zero shows that labels, losses and network fit together. It says nothing about any other scene.

| Error | Two pieces, 7,141 splats, 1,000 steps | Limit | Whole scene, 181,684 splats, 1,100 steps | Limit |
|---|---|---|---|---|
| Seen: amount, logarithm | 0.78 to 0.023 | 0.05 | 0.88 to 0.086 | 0.1 |
| Seen: directions | 26.5 to **7.0** degrees | 5 | 48.5 to **14.7** degrees | 5 |
| Seen: distance | 26.9 to 2.5% | 5 | 62.2 to **6.8**% | 5 |
| Importance: rank in the scene | 21.7 to 0.2% | 3 | 25.0 to 0.5% | 3 |
| Surface | 41.9 to 2.2 degrees | 5 | 72.8 to **19.0** degrees | 10 |
| Broken splats that it missed | 100 to 0% | 5 | 100 to 0.8% | 10 |
| Good splats that it called broken | 0 to 0% | 1 | 0 to 0.001% | 1 |

The first number is the error of the best constant answer, the second one the error after training. The limits are our own, and bold misses them.

**One error misses its limit in the two pieces, and three miss it in the whole scene.**

- **What the network can work out from the splats is almost solved:** the rank and the broken splats.
- **What is left depends on the invented cameras.** Directions, distance and the side of a surface change with the place of the cameras, and the input does not say where that is. So the network has to remember the answer place by place, and a whole scene has many more places than two small pieces. The surface labels also come from the neighbours in the full scene, of which the network sees only a tenth. This is our reading of the numbers and not a measured cause. The losses were still falling slowly after 1,100 steps, which was all that the money for this part allowed.
- **The labels and the loss of the directions are fine.** A small network that learns nothing but these directions gets to 3.3 degrees. Without any network the loss finds them to 1 degree.
- **Solved answers cost the directions 1.5 degrees,** in a test with a small network and one run per rule. An answer that is already right keeps pulling on the shared layers, because its loss is divided by its own small mean. No real training gets this close to zero, so we keep the rule and look at it again in the pilot.

Whether a real splat shows where its cameras stood is the question that the pilot answers.

The stand-in labels:

| Answer | Stand-in |
|---|---|
| `seen` | 60 invented cameras in a ring around the scene. A splat counts with its opacity times its shadow towards the camera, divided by the squared distance. Nothing hides anything |
| `importance` | the rule of PointSplat: 0.3 times opacity plus 0.7 times volume. All three numbers are the same rank |
| `broken` | only the damage that we add ourselves |
| `normal` | the plane through the 64 nearest splats. No label where the nearest camera sees this plane almost from its edge, because its side is then a coin toss |

## Method

One network of 6.9 million weights in plain PyTorch. All weights start from random numbers.

1. **Splat to numbers.** Every splat becomes 32 numbers. They stay the same when the scene is moved or scaled.
2. **Splats to voxels.** All splats in a cube with the edge of one unit are joined by their mean and maximum.
3. **Trunk.** Three fine stages look at the neighbours with sparse convolution, two coarse stages look farther with attention. A decoder brings both back to the finest voxels. This is the layout of LitePT.
4. **Voxels to splats.** The answer of a voxel is joined with the splat's own numbers, so two splats in one voxel can get different answers.
5. **Heads.** Two layers for each of the four answers. A new head is one more entry in `Settings.answers`, with its loss in [losses.py](losses.py).

LitePT won because it is the smallest network at the top of the tables, its code is MIT, and it holds up best with few training scenes. [The note](../../research/splat_reader.md) has the comparison, the sources and the plan. `LITEPT` and `BROWSER` in [network.py](network.py) are the same network with other widths: the original, and 3.9 million weights for a browser.

| Answer | Loss |
|---|---|
| `seen` | the difference in amount and distance, plus the angle by which the directions would have to turn (optimal transport) |
| `importance` | the difference in rank, plus the order within pairs of splats |
| `broken` | focal loss, in which splats that are already right hardly count |
| `normal` | 1 minus the cosine of the angle |

Each loss is divided by its own running mean, so that no head wins by its scale, but never by less than 0.01.

Papers this builds on:

- [LitePT](https://arxiv.org/abs/2512.13689), December 2025: the layout of the network.
- [Splat2View](https://arxiv.org/abs/2612.16209), December 2026: the losses for `seen`.
- [PointSplat](https://arxiv.org/abs/2604.09903), April 2026: the stand-in for `importance`.

## Data

There are no real labels yet. The tests use one scene:

| Dataset | Licence | Used for | Scenes |
|---|---|---|---|
| Wanderland | Apache-2.0 | testing the code | 1, `10T6pHE4lTzb8CxretC33lWF3PLiHGmod` with 1,805,368 splats |

Split: it is in the `train` part of [data/scenes.csv](../../data/scenes.csv). **It must never move to `val` or `locked`**, because we chose our settings while looking at it. The speed tests use 160 made-up scenes: turned copies of it with random labels.

### Scenes and labels on the volume

`write_scene` in [store.py](store.py) writes one folder per scene, and the training reads only this form:

| File | What it holds |
|---|---|
| `splats.bin` | 123 bytes per splat: position, size, axes, opacity, colour and all labels, in numbers of 8, 16 and 32 bits |
| `index.npz` | the boxes around every 256 rows, the units, the cameras and the direction that is up |

The rows lie in ten random tenths, each sorted along a curve through space. So a piece of a thinned scene takes a few reads and not the whole file. 160 scenes like ours need 35 GB. As 32-bit numbers the labels alone would need 88 GB.

Labels are made once, for the full scene. A thinned scene keeps them.

## Training

No model is trained yet. One step reads up to 800,000 splats: 8 pieces in half of the steps, 4 pieces in 30%, and a whole thinned scene in 20%. Measured with batches from memory, 4 cores and 16 GiB on 2026-12-24:

| GPU | Convolution | Usual step | GPU memory used, held | Pilot, 5,000 steps | 3 times 3,000 steps | Full, 25,000 steps |
|---|---|---|---|---|---|---|
| T4 | ours | 0.752 s | 8.0, 10.3 GiB | 0.90 USD | 1.61 USD | 5.2 h, 4.48 USD |
| T4 | spconv | 0.661 s | 8.0, 12.8 GiB | 0.79 USD | 1.42 USD | 4.6 h, 3.94 USD |
| L4 | ours | 0.489 s | 8.1, 10.1 GiB | 0.72 USD | 1.29 USD | 3.4 h, 3.59 USD |
| L4 | spconv | 0.424 s | 8.0, 12.8 GiB | 0.62 USD | 1.12 USD | 2.9 h, 3.12 USD |
| **A10** | **ours** | 0.366 s | 8.1, 10.3 GiB | 0.66 USD | 1.20 USD | 2.5 h, 3.32 USD |
| A10 | spconv | 0.318 s | 8.0, 12.8 GiB | 0.58 USD | 1.04 USD | 2.2 h, 2.88 USD |

The forecasts leave out the start of the container, the saves and the tests in between.

**Take the A10 with our own convolution.** It is the cheapest and the fastest of the three. Our convolution alone is 1.6 to 2.3 times slower than spconv, but the whole step only 1.14 to 1.15 times. spconv would save 0.44 USD per full training, but its last wheels are from December 2024 and tie us to CUDA 12.6. Both use the same weights, so the choice is one argument.

**The GPU hardly waits for data.** We timed 300 steps on an A10 with 160 made-up scenes at full size. Carried on to a whole run, the GPU waits 4.4% of the time in 3,000 steps, 3.6% in 5,000 and 2.4% in 25,000. That was an earlier version of the reader, and most of the wait came at the start, where 50 steps took 2.0 s each. The present version starts with 4 scenes and works 16 batches in advance. It has not run on a GPU yet. On a machine without one, which took a batch every 0.33 s, it kept the first 15 steps waiting for 3.8 s in total and the next 60 for 0.9 s.

Nobody has measured a run of several hours. It reads the same 35 GB many times, and we do not know whether Modal keeps them close to the container. So the pilot should print how long each step waits.

`Recipe` in [train.py](train.py) holds the settings: AdamW with a learning rate of 0.001, 5% warm-up, cosine decay, weight decay 0.05, gradient clip 5, and averaged weights. The network computes in 16 bits. A run saves its state every three minutes, and after an interruption the next container goes on from there.

There is no command for a real training yet, because there are no real labels.

## Repeat the proofs

All commands start with `uv run python -m models.splat_reader.jobs`. Run `scene`, `store` and `made-up-scenes` once before the others, in this order. Each command prints its forecast first and costs less than 0.15 USD.

| Command | What it shows | Result on 2026-12-24 |
|---|---|---|
| `network-litept` | our network against the code of LitePT with the same random weights, layer by layer | 64 of 64 hold. The outputs of each layer differ by at most 1.3e-6, the gradients by at most 8.3e-6 |
| `network-slowly` | the parts that LitePT does not have against slow loops: splats to numbers, splats to voxels, voxels to splats | 5 of 5 hold, at most 1.2e-14 apart |
| `inputs` | the 32 numbers of a copy that is moved, turned, mirrored and scaled | all hold. 0.8% of the splats change their voxel by rounding |
| `labels` | labels turn and mirror with the scene. Losses against slow loops and an exact solver | all hold. A turned scene agrees with labels computed anew: the surface to 0.02 degrees, the directions to 5.9, because they are shares of 64 fixed directions |
| `store` | what comes back from the files, and that a piece holds exactly the nearest splats | all hold |
| `speed-t4`, `speed-l4`, `speed-a10` | seconds, memory and USD per step and per file | the tables above |
| `largest-file-l4`, `largest-file-a10` | a file with 8 million splats | the table above |
| `waiting` | how long an A10 waits for data from 160 scenes at full size | an earlier version of the reader held 3 of 3: 4.4%, 3.6% and 2.4%, with a limit of 5%. The present one has not run on a GPU yet |
| `interruption-cpu` | a run whose container dies against a run without interruption, with a tiny network | 2 of 2 hold. Weights, averaged weights and optimizer are the same bit for bit |
| `interruption-gpu` | the same with the full network in 16 bits on a T4 | 2 of 2 hold. The weights end 42.9% of their way apart, and so do two runs without interruption |
| `tiny-batch` | two small pieces learned by heart | **fails**: the directions miss their limit, the other six hold |
| `one-scene` | a whole scene, thinned to a tenth, learned by heart | **fails**: directions, distance and surface miss their limits, the other four hold |

- **Two parts of LitePT are replaced for the comparison.** Its attention package has to be compiled, so exact attention in plain PyTorch takes that one place. It also rounds its attention to 16 bits, which we switch off. With the rounding on, the layers differ by up to 1.5e-4.
- **`network-litept` and `interruption-gpu` ran before the last changes.** Since then the trunk is the same, but the way data is read and the smallest divisor of the losses are not.
- **`interruption-cpu` fixes the instruction set of the processor.** Without it the last bits depend on the processor that Modal happens to give, and the weights ended 0.05% of their way apart.

## Limits

- **The 8th neighbour is approximate.** The search takes 35 ms, a tenth of a step on an A10. It finds the exact distance for 65% of the splats of a full scene and is 3.1% too far on average. One unit then comes out 3.4% too large. In a turned copy it finds partly other neighbours, and the distance changes by 4% on average.
- **The direction loss reads low.** It shows 10 to 21% less than the true angle for clearly different directions and about half for nearly equal ones. Every direction error on this page comes from an exact solver.
- **Splats far outside of the scene get no answer.** They lie outside of the box around 99.8% of the splats in each axis, made 5% wider. In our scene these are 5,086 of 1,805,368.
- **Nobody knows yet how good the answers are on a real scan.** There are no bad examples to show, because an untrained network answers 0 for every splat.

## Licences

The packages are only installed on Modal and never shipped.

| Part | Licence | Commercial use |
|---|---|---|
| Layout of LitePT, written again. Its code runs only in `network-litept` | MIT | yes |
| `torch` | BSD-3-Clause, parts under Apache-2.0, MIT and similar | yes |
| `numpy`, `scipy` | BSD-3-Clause | yes |
| `spconv`, only for the comparison | Apache-2.0 | yes |
| Scene of Wanderland | Apache-2.0. Its paper says that a tool with a non-commercial licence helped to make the splats, so they are only input and never a target | yes, see [DATASETS.md](../../data/DATASETS.md) |

## Checked by eye

Nobody has looked at answers yet, because an untrained network gives none worth looking at. The first look belongs to the pilot.
