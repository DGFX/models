# Compressor

Makes the file of a finished Gaussian splat much smaller, so that it looks almost the same. What comes out is a standard file for web viewers. It can also remove floaters.

**Nothing is trained, and there are no weights.** The chain renders the splat from its own cameras, merges its splats in pairs, corrects the result against these pictures and writes a standard file.

| | |
|---|---|
| State | in progress |
| Commercial use | yes. There are no weights. gsplat (Apache-2.0) draws and splat-transform (MIT) reads and writes |
| Input | `.ply`, `.compressed.ply`, `.sog`, `.spz`, `.splat` or `.ksplat`, at most 4 GiB, and how many splats should stay. Run so far: only `.ply` with 0.25M to 2.5M splats |
| Output | `v3.sog` for new viewers, `v2.sog` for older ones, `v4.spz`. Read back with splat-transform they have the place, the size and the axes of the input |
| Runs on | L4: 62 s, 0.018 USD and 3.5 GiB for 2M splats with 500 correction steps, about 80 s and 0.022 USD with the normal 1,000. Reading the file and finding the floaters take 12 to 23 s more (measured on 2026-12-24) |
| Weights | none |

## Call it

The call needs a GPU, so it runs inside a function on Modal with `gpu_image` of [image.py](image.py).

```python
from pathlib import Path

from models.compressor.infer import Settings, compress

report = compress(Path("room.ply"), Path("small"), Settings(splats=500_000))
print(report.files, report.scores)
```

Or let [run.py](run.py) do it with a file on our volume:

```sh
uv run modal volume put dgfx-models-compressor-scenes room.ply room/room.ply
uv run python -m models.compressor.run room/room.ply room/small --splats 500000
uv run modal volume get dgfx-models-compressor-scenes room/small
```

| Setting | Option of the command | Meaning |
|---|---|---|
| `splats` | `--splats 500000` | how many splats stay. Without it all of them |
| `steps` | `--steps 0` | correction steps, 1,000 if you say nothing. 0 is the fast mode |
| `is_dropping_floaters` | `--keep-floaters` | floaters go unless you say so |

One splat takes 11.7 to 12.8 bytes in `v3.sog`. So 1M splats are about 12 to 13 MB, 500,000 about 6 MB and 250,000 about 3 MB. `v4.spz` is 1.7 times as large. `report.scores` compares each file, after reading it back, with renders of the input in 8 views that neither the merging nor the correction used.

## Result

Four outdoor scenes with 1.8M to 2.5M splats, 8 real cameras each that no file was made with, equal bytes, and pictures drawn as the web viewer draws them (`web-viewer`). The truth is a render of the input. Ours ran with 500 correction steps.

| Method | PSNR at 14 MB | at 7.4 MB | at 4 MB | LPIPS (vgg) at 7.4 MB | Seconds and USD at 7.4 MB |
|---|---|---|---|---|---|
| Strongest public baseline: splat-transform 3.13.1, MIT, with our floater rule | 26.62 | 23.65 | 21.18 | 0.329 | 123 s, 0.007 |
| Ours, fast | 28.17 | 24.48 | 21.86 | 0.299 | 46 s, 0.013 |
| Ours | **28.74** | **25.54** | **23.08** | **0.285** | 62 s, 0.018 |

- **Difference to the baseline at 7.4 MB:** +1.9 dB on average, but -0.8 to +4.2 dB by scene. It loses on one scene of four.
- **Against the real photos no file is better than another.** All reach 17.7 to 18.0 dB at 7.4 MB, because the input itself has only 18.4 dB.
- **These are not the test scenes.** We chose settings on them, so none of them may ever become one. The 15 test scenes of the repo are still closed.
- One run per row. A second run of `10T6` moved ours by at most 0.07 dB. [Section 5.9 of the note](../../research/compressor.md#59-first-runs) has all tables, the pictures, the file formats and the price of each step.

## Method

1. **Read** the file and flag floaters: faint splats that touch nothing solid.
2. **Place 768 cameras** in the scene. They stand at free random places above the ground and look at surfaces, or form rings around things. None is placed because something is detailed or shiny.
3. **Keep a flagged splat** if a picture would get a hole without it.
4. **Merge neighbours in pairs,** the cheapest first. The price is how much the pictures change. In rounds, because the views look again after every shrinking by 1.6 times.
5. **Make the colour palette** of the file format, one entry for 32 splats.
6. **Correct** position, size, turn, opacity and base colour against renders of the input.
7. **Write** the three files and read them back.

It won against learned compressors because those need photos or cameras, forbid commercial use or have no code, and because a standard file opens in viewers that exist. [The note](../../research/compressor.md) has the comparison, the sources and the plan for the trained step.

Papers this builds on:

- [KISS-GS](https://arxiv.org/abs/2608.26948), August 2026, and its clean copy [KissGsVanilla](https://github.com/OpsiClear/KissGsVanilla): fewer levels, cheaper forms of a turn and a sorted palette, all inside a normal SOG file.
- [SplatQ](https://arxiv.org/abs/2610.13503), October 2026: a thinned splat can be corrected against renders of its input, without photos.
- [VanishGS](https://arxiv.org/abs/2612.30187), December 2026: the score by removal damage, written anew from the formula. We only compare with it.

The idea to merge neighbours, the cheapest first, is the one of [splat-transform](https://github.com/playcanvas/splat-transform). Our price adds what the views see.

| File | What it does |
|---|---|
| [infer.py](infer.py) | all steps behind one function, `compress` |
| [views.py](views.py), [floaters.py](floaters.py) | the room, the cameras and the check of the floaters |
| [thin.py](thin.py), [pairs.py](pairs.py) | the merging, and the simpler rules we compare it with |
| [palette.py](palette.py), [correct.py](correct.py), [sog.py](sog.py) | the palette, the correction and the SOG files |
| [image.py](image.py), [tool.py](tool.py) | the images for Modal and the calls of splat-transform |
| [job.py](job.py), [page.json](page.json), [prepare.mjs](prepare.mjs), [floaters.mjs](floaters.mjs) | the page of the test app. It still runs the public tool. The floater rule is shared |

## Data

Nothing is trained, so there is no training data. We chose the settings on four scenes:

| Dataset | Licence | Used for | Scenes |
|---|---|---|---|
| Wanderland | Apache-2.0 | choosing settings and the table above | `10T6pHE4lTzb8CxretC33lWF3PLiHGmod`, `1160-uaebkLWzoBR7OBT-N-GgzY25LvBl`, `1SgXNp5ImRjkyo83kXPT6lju6aJJ-79Em`, `1sGqN9LMZ4kiA3DQ-qN8XX5E1ZkxEFOGq` |

Only `10T6` is in [data/scenes.csv](../../data/scenes.csv), as `train`. The other three have faults: `1160` has wrong cameras, and the source tags `1SgX` with bad masks and `1sGq` with a wrong scale. **None of the four may ever move to `val` or `locked`.**

## Repeat the tables

All commands start with `uv run python -m models.compressor`, print their forecast first and go through `run_job`. Run them in this order, because later ones read what earlier ones wrote to the volume.

| Command | What it does | USD on 2026-12-24 |
|---|---|---|
| `.scenes` | fetches the four scenes and flags their floaters | 0.014 |
| `.block_limit` | a scene below the limit, one above it and one of 3M splats through splat-transform | 0.059 |
| `.thin_with_tool` | writes the splats that our chain starts from, then splat-transform thins them to three sizes | 0.056, and 0.011 for the first step on 2026-12-26 |
| `.compare outputs/compressor 1SgX --closer 1SgX` | one scene at equal bytes, and the same with one step changed at a time | 0.158 |
| `.compare outputs/compressor 10T6 1160 1sGq` | the other three scenes | 0.214 |
| `.compare outputs/compressor` | writes the tables again from the results in the folder, without a GPU | 0 |
| `.formats` | one splat in every file format, compared splat by splat | 0.060 |
| `.writing_time` | how long splat-transform writes SOG without a GPU | 0.063 |

## Limits

- **A wall that our cameras hardly see gets holes.** It happened in two of 32 views. This is the reason for the one lost scene.
- **The ground near the camera gets blurry.** Joints and single leaves vanish. That is so in every file of this size.
- **Not run yet:** keeping all splats, `--keep-floaters`, more than 2.5M splats, other formats than `.ply` as input, objects, rooms. All four scenes are outdoors.
- **No file was opened in a web viewer yet.** splat-transform reads every file back, and our pictures follow the rule of the web viewer. Spark 2.4.0 draws SOG v3 wrongly, so give it `v2.sog` ([section 2.2 of the note](../../research/compressor.md#22-what-changed-in-spz-v4-and-sog-v3)).
- **The normal 1,000 steps** ran on one scene of the table, where they add 0.4 dB to 500.

The three worst of the 32 views at 7.4 MB by PSNR, not picked by hand, all of `1sGq`:

1. [View 0](../../research/compressor/brick_wall.jpg), 19.6 dB, baseline 25.3: holes in the brick wall, white stars at its foot and a dark ground.
2. [View 1](../../research/compressor/brick_wall.jpg), 21.1 dB, baseline 25.2: holes in the same wall, and the window frame is soft.
3. View 4, 21.3 dB, baseline 21.3: a house front with boxes and bags close to the camera. The boards and the bags are blurred, in the baseline as much.

## Licences

Checked on 2026-12-24.

| Part | Licence | Commercial use |
|---|---|---|
| splat-transform 3.13.1 | MIT | yes |
| gsplat, through [shared/renderer.py](../../shared/README.md) | Apache-2.0 | yes |
| KissGsVanilla, only for comparing | Apache-2.0 | yes |
| LPIPS with the weights of AlexNet and VGG16, only for measuring | BSD-2-Clause, the two networks BSD-3-Clause | yes |
| Pictures of Wanderland in the note | Apache-2.0 | yes |

## Checked by eye

2026-12-24 and 2026-12-26, Claude Opus 5.6: all 8 views of every scene at 7.4 MB, whole and close up, and 32 pictures of our own cameras per scene. What I saw stands in [section 5.9 of the note](../../research/compressor.md#what-the-pictures-show). The pictures in the repo show no people and no number plates.
