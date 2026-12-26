# Image to splat: one photo to a real 3D Gaussian splat

One photo in. A real 3D Gaussian splat out.
Status: design of 2026-12-24. The first two steps, depth and lift, are built and measured (section 5, "Depth and lift, measured"). The side cameras, the step that puts a finished picture back into the splat, the training pairs and the LoRA are still a plan. [shared/README.md](../shared/README.md#one-photo-to-a-thin-splat) shows how to use what exists.

How to read the claims: numbers with a link were read in that source on 2026-12-24. "(measured)" marks what we ran ourselves on 2026-12-24 and 2026-12-26. "(inferred)" marks our own conclusion or estimate. Do not compare numbers from two different papers.

The note `inpainting.md`, which this one mentions, comes into this folder with its model. [fill_and_repair.md](fill_and_repair.md) is here.

## 1. Decision

- **We build on:** Depth Anything 3 Large for depth (the shape from `DA3MONO-LARGE`, the metres from `DA3METRIC-LARGE`, both Apache-2.0), FLUX.2 [klein] 4B (Apache-2.0) for the hidden areas, and gsplat (Apache-2.0) for the splat.
- **We train ourselves:** one LoRA on FLUX.2 [klein] base 4B. It sees a render of our own splat from a side camera with marked holes, plus the original photo. It returns the complete side view. Only the holes are then added to the splat.
- **Why:** our own render sets the camera, so the path is exact. One photo should take 50 to 110 seconds and 0.03 to 0.06 USD, and the LoRA costs a few dollars (inferred). The closest published test favours this recipe over video: on seven real scenes, starting from one panorama, [Panode](https://arxiv.org/abs/2612.28675) reaches LPIPS 0.253 in 2.6 minutes. The two rivals make a panorama video first: OmniRoam reaches 0.504 in 20.4 minutes, Matrix-3D 0.507 in 36.3 minutes.

Klein itself is only proven on near tasks, so a test of about 30 GPU minutes comes first (section 6). Plan B is [NeoVerse](https://github.com/IamCreateAI/NeoVerse), a video model with Apache-2.0 code, weights and training scripts. After a small code change it takes the same kind of input (section 5).

### What the first runs showed

Depth and lift ran on one photo from each of 28 places. The tables are in section 5.

- **The depth decides how right a view from the side is, not the lift.** With exact depth the visible part is 0.5 px off, with our depth 6.2 px (measured, 12 places with exact cameras, three side views each).
- **`DA3MONO-LARGE` gives the shape and `DA3METRIC-LARGE` the metres.** After one scale per photo this depth is 4.1% off. METRIC alone is 5.0% off and MONO alone 9.5% (measured, mean over the 28 places of the median error). On the 16 places that no network saw in training, as far as we know, it is only level with METRIC.
- **2.6% of the pixels that a side view shows as known are in truth covered by something nearer.** A rule brings this down to 1.7%. In return it turns 0.9% of the right pixels into holes (measured with exact depth).
- **Depth, lift and one view take 0.5 to 0.9 s per photo** on a T4 (measured).
- **The untrained image model fills narrow holes well and pastes objects of the photo into large ones.** Of ten pictures four look good, two have faults and four are bad (one look, not an evaluation).

## 2. Candidates

| Method | Date | Link | Key numbers | Code and weights | Licence (quoted) | GPU memory and time |
|---|---|---|---|---|---|---|
| **Own LoRA on FLUX.2 [klein] 4B** (winner) | Model 2026-01-14 | [distilled](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), [base](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) | No public number for this exact task. Near task, emptying a photo of a room: LPIPS 0.170 untrained, 0.166 with a LoRA, error of the room lines 2.03 to 1.41 px ([2610.34597](https://arxiv.org/abs/2610.34597)) | Weights yes, LoRA training code yes | "This model is licensed under the Apache 2.0" | About 13 GB. 4 steps about 1.2 s, base 50 steps about 17 s on an RTX 5090 |
| **NeoVerse** (plan B) | v2 2026-03-26, training code 2026-04-14, last commit 2026-05-12 | [2601.00393](https://arxiv.org/abs/2601.00393) | WorldScore camera control 90.81 after one step, 65.09 after three (GEN3C 92.89 and 80.16). No splat score from one photo found | [Code with training scripts](https://github.com/IamCreateAI/NeoVerse), [weights](https://huggingface.co/Yuppie1204/NeoVerse) | [LICENSE.txt](https://github.com/IamCreateAI/NeoVerse/blob/main/LICENSE.txt) is Apache License 2.0, card "license: apache-2.0". Its two reconstructors are not free for us: the default is "WorldMirror-based", and the option for Depth Anything 3 loads only the Giant weights ("cc-by-nc-4.0"). We need neither, the pipeline also takes our own renders | 81 frames at 336 x 560 in "under 30 seconds" on an A800 with 4 steps. Peak "~74 GB", low-memory mode "~38 GB". A user still ran out of memory with that mode on a 40 GB card ([issue 7](https://github.com/IamCreateAI/NeoVerse/issues/7)) |
| InSpatio-World 1.5 (1.3B) | Weights 2026-09-24 | [2604.07209](https://arxiv.org/abs/2604.07209) (paper of version 1.0) | None published for 1.5. Version 1.0, own paper: camera control 81.51, 3D consistency 84.18 | [Code](https://github.com/inspatio/inspatio-world-v1.5), [weights](https://huggingface.co/inspatio/world-1.5), no training code seen | Code Apache-2.0, but "this license only applies to code in our library". The 1.5 weights page shows no licence. The [1.0 weights](https://huggingface.co/inspatio/world) say "license: apache-2.0" | 832 x 480. Version 1.0: 24 frames per second on an H-series GPU, 22.5 GB for the video model ([issue 1](https://github.com/inspatio/inspatio-world/issues/1)) |
| PixWorld (5B) | Weights 2026-08-23, licence file 2026-12-04 | [2607.05373](https://arxiv.org/abs/2607.05373) | One photo and a camera path in, a splat file out, in 4 steps. DL3DV from one photo: LPIPS 0.650 (ArgsWorld table, version not named). The paper's own numbers are for another model | [Code with training](https://github.com/SensenGao/PixWorld), [weights](https://www.modelscope.cn/models/SensenGao/PixWorld) | Code MIT. The weights page shows no licence, only "please observe that model's license terms" (Wan 2.2 5B, Apache-2.0) | 480 x 832, 16 views. Tested by its authors on an A100 80GB. 1.4 s on an RTX 6000D. Memory not stated |
| FlashWorld | 2025-10, ICLR 2026 | [2510.13678](https://arxiv.org/abs/2510.13678) | One photo to a full splat. DL3DV from one photo: LPIPS 0.583, the best of six in the ArgsWorld table | [Code](https://github.com/imlixinyang/FlashWorld) and [weights](https://huggingface.co/imlixinyang/FlashWorld) yes, training code on request | **Contradiction.** The repo is Apache-2.0 since 2026-01-08 and its owner writes "we welcome usage from the community and industry". The weights card, unchanged since 2025-10-15, says "cc-by-nc-sa-4.0" | 480 x 704. 8.5 s with 51 GB, 20 s with 24 GB, on an A800 |
| Panode | 2026-12-17 | [2612.28675](https://arxiv.org/abs/2612.28675) | From one panorama. LPIPS on real scenes (OverMaps360): 0.253, OmniRoam 0.504, Matrix-3D 0.507. On InteriorGS: 0.186, Matrix-3D 0.267, OmniRoam 0.319 | No code link in the paper | None found | 2.6 minutes per path. Trained on 8x RTX PRO 6000 |
| Lyra 2.0 | 2026-04-14 | [2604.13036](https://arxiv.org/abs/2604.13036) | Splats made from its video, LPIPS: DL3DV 0.579, Tanks and Temples 0.629. GEN3C 0.649 and 0.694 | [Weights](https://huggingface.co/nvidia/Lyra-2.0) yes | "NVIDIA Internal Scientific Research and Development Model License" | 14B parameters, 480 x 832, H100 class |
| Apple SHARP | 2025-12 | [2512.10685](https://arxiv.org/abs/2512.10685) | Average LPIPS 0.299 over four sets (InfiniSplat table). Hole ratio 0.279 on Tanks and Temples at a large move | [Code](https://github.com/apple/ml-sharp) and [weights](https://huggingface.co/apple/Sharp) yes | Weights "exclusively for Research Purposes" | 1.4 s |

**Public proof for this recipe**

- **Klein, near task 1.** A [LoRA that empties rooms](https://arxiv.org/abs/2610.34597) (2026-10-25) gets a photo with painted-over areas, much like our render with holes. It was trained on 2,500 pairs at 768 px on one 24 GB card and runs on the 4-step model. Untrained klein is already good there: LPIPS 0.170, an older Stable Diffusion method 0.249. The LoRA adds little in LPIPS (0.166) but a lot in geometry. The error of the room lines falls from 2.03 to 1.41 px. The paper does not name the klein size and links no code or weights.
- **Klein, near task 2.** [RobotDLSS](https://arxiv.org/abs/2612.14021) (v2 2026-12-10) puts a LoRA of rank 64 and a 1.1B feature network on klein 4B. It turns a rough render and reference photos into a real looking frame. Background filled from another camera: LPIPS 0.289, untrained Qwen-Image-Edit 0.595. It works at 448 x 256 px, was trained on 109 million frames, and fills only what some reference photo shows. [Code](https://github.com/allenai/RobotDLSS) and [weights](https://huggingface.co/allenai/RobotDLSS) are public (last change 2026-12-20), training code is not. The code has "license pending" and is open "for research and evaluation only", the weights are under the DINOv3 licence, and the card says that several of its training sets "allow non-commercial use only". So it is proof, not a base for us.
- Panode fine-tunes a larger image editing model ([Qwen-Image-Edit-2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509), Apache-2.0, LoRA rank 64) to fill holes and adds Gaussians only there.
- The [splat-repair LoRA](https://github.com/aaljman/splat-repair-lora) (2026-10-28, 38 pairs, five test scenes) goes from LPIPS 0.482 (raw SHARP render) to 0.397. The same base without LoRA has 0.510. It has no licence file, and its base Qwen-Image-2.1 is research only.
- [WorldForge V2](https://arxiv.org/abs/2610.31640) (2026-10-22) trains a LoRA on a video model with only 50 clips: LPIPS 0.364 to 0.282.

### How each family fills hidden areas, and how far the camera can move

| Family | How it fills hidden areas | Where it breaks |
|---|---|---|
| Feed-forward Gaussians (SHARP, InfiniSplat) | It does not. One surface layer, so hidden areas stay empty or get stretched | First of all. SHARP leaves 14.6%, 21.8% and 27.9% holes at three growing side moves on Tanks and Temples. A trained extra layer cuts this to 3.7%, 5.7% and 6.2% ([Spackle](https://arxiv.org/abs/2609.30941)) |
| Direct splat generators (PixWorld, FlashWorld, ArgsWorld, DiffusionGS) | They draw the full scene in seconds. All views agree, because the output is a splat | No hard limit found, but at most 480p to 512 px. On DL3DV from one photo LPIPS stays at 0.58 to 0.65 ([ArgsWorld](https://arxiv.org/abs/2611.28792) table, scored at 256 px). None takes our depth |
| Warp plus a network that paints the holes (video: NeoVerse, UniView, GEN3C, PPMem. Small network: PRISM) | Paints the holes of a warped view, frame by frame. A splat is fitted afterwards, PRISM gives one directly | No sharp edge, quality falls step by step as the photo covers less of the view. [PRISM](https://arxiv.org/abs/2606.25430) on DL3DV: LPIPS 0.321 above 90% coverage, 0.429 at 75% to 85%, 0.587 below 75% (only 5 of 140 scenes). After three moves in a row the camera score of GEN3C falls from 92.89 to 80.16, of NeoVerse from 90.81 to 65.09 |
| Warp plus image editing (Panode, our route) | The same with a few key views. New Gaussians are added directly | Wrong depth is the weak point. Panode fills a panorama with 50% missing at LPIPS 0.034, the untrained image model reaches 0.651. Its finished splats still show 7.6% holes in its own ablation |
| Panorama expansion (HY-World 2.0, WorldExpand) | Gives all directions from one point, not what is behind objects | When the camera leaves that point. [HY-World 2.0](https://arxiv.org/abs/2604.14268): training "solely on panoramic views" gives "massive geometric voids" |

**All warp methods fail on a large orbit around one near object.** The back side was never seen. [WarpHammer](https://arxiv.org/abs/2606.31258) tests turns of 100 to 190 degrees from one photo and scores LPIPS on the object only. Its baselines get clearly worse beyond about 110 degrees. On Mip-NeRF 360 TrajectoryCrafter ends at 0.894 and GEN3C at 0.878. SEVA, which gets the camera as numbers, is no better (0.850). The same paper shows a way out without training: build a 3D model of the object first and put its shape into the scene. With this, GEN3C falls to 0.421. On average over five test sets it falls from 0.767 to 0.444. No code was found. Section 5 has this as an optional extra.

A useful scale from [OVIE](https://arxiv.org/abs/2603.23488): on DL3DV a move of 21.5 degrees and 13% of the scene depth leaves only half of the target view visible in the photo.

### Which generator fills the hidden areas?

Three rules decide: exact camera, agreement between views, and cost per photo under 0.10 USD.

| Generator | Licence | How the camera gets in | Camera control, one and three steps | 3D consistency, one and three steps | Splat score | Cost per photo (inferred) |
|---|---|---|---|---|---|---|
| FLUX.2 [klein] 4B with our LoRA | Apache-2.0 | render of our splat with holes | not tested, one still per camera | not tested | none for klein | 0.01 to 0.06 USD |
| NeoVerse | Apache-2.0 | splat render, mask, depth, camera rays | 90.81, 65.09 | 83.67, 66.48 | not found | 0.05 USD (4-step mode) |
| InSpatio-World 1.3B | 1.0 weights Apache-2.0, 1.5 weights unclear | warped view with mask | 81.51 (version 1.0, own paper) | 84.18 (version 1.0, own paper) | not found | 0.01 USD |
| UniView | Apache-2.0 | point cloud render | 94.57, 71.21 | 89.53, 75.02 | not found | 0.19 USD |
| PPMem | Apache-2.0 | render of stored planes | 84.41, 62.80 | 87.79, 74.85 | not found | 0.31 USD |
| GEN3C | NVIDIA Open Model License: "Models are commercially usable." | point cloud render | 92.89, 80.16 | 79.34, 72.34 | LPIPS 0.649 on DL3DV, 0.694 on Tanks and Temples | 1.40 USD or more |
| Wan 2.2 5B with camera input | Apache-2.0 | camera as numbers | 75.83, 49.38 | 78.19, 64.73 | not found | not found |
| Cosmos3-Edge 4B | OpenMDW-1.1 | camera as numbers, 60 steps of 9 values | not found | not found | not found | 0.01 to 0.07 USD |

Scores come from Tables 1 and 2 of [GSExplorer](https://arxiv.org/abs/2611.01543) (WorldScore, photo-like part) unless the cell says otherwise. Scores from different papers cannot be compared. GSExplorer lists UniView under its older name UniWorld-View. It does not name the Wan 2.2 checkpoint, we assume the [Fun 5B Control Camera](https://huggingface.co/alibaba-pai/Wan2.2-Fun-5B-Control-Camera) one. The GEN3C splat scores come from Table 2 of Lyra 2.0 (splat renders against real frames). Cost counts two side sweeps, or six stills for klein. Depth and splat fit add 0.02 to 0.05 USD.

**The scores and the costs do not come from the same settings.** GSExplorer (Table 8) also measured time and peak memory for one step on a single H20 card, a slow one, without offloading: UniView 6.3 minutes and 70.8 GiB, PPMem 8.6 and 38.7, NeoVerse 10.8 and 57.4, GEN3C 19.1 and 58.9. For NeoVerse this is far above the 30 seconds in its README. So its good camera score most likely comes from the full 50 steps, not from the cheap 4-step mode (inferred). Stage A in section 6 tests the cheap mode.

**GEN3C as a common yardstick.** LPIPS on DL3DV from one photo, both models in the same test: PPMem 0.335 against 0.474, UniView 0.392 against 0.484, FlashWorld 0.583 against 0.711 and 0.461 against 0.479, PixWorld 0.650 against 0.711.

**PixWorld and FlashWorld would win by the three rules alone.** Their output is a splat, so the camera is exact, all views agree, and one photo costs under 0.01 USD (inferred). The PixWorld paper measures the camera from one photo on DL3DV. Score AUC@5, higher is better: PixWorld 0.485 (the paper's own model, not the released one), FlashWorld 0.420, GEN3C 0.128, Gen3R 0.117. They are still not our base. They take no depth map, so Depth Anything 3 would play no part. They stop at 480p. Against the yardstick they match the true views no better than the warp models. The licence of both weights is not clear. So they enter the test in section 6 as rivals.

**Cosmos3-Edge, what is known**

- The licence is fine. [OpenMDW-1.1](https://openmdw.ai/license/1-1/) lets us "deal in the Model Materials without restriction" and sets no limits on outputs. When we pass the model on, we keep the licence text and the notices.
- **No paper or benchmark was found that measures how exactly it follows a camera path, or how good splats made from its videos are.** The [card](https://huggingface.co/nvidia/Cosmos3-Edge) names only PAIBench, RBench, PhysicsIQ and RoboLab. It is not on the WorldScore leaderboard (34 entries).
- Only the larger siblings have camera numbers. They come from NVIDIA, after extra training, on 100 internal clips ([Cosmos 3 paper](https://arxiv.org/abs/2606.02800), Table 18): Nano 0.147 degrees and 0.029 m per step, 1.24 m over the path. HY-World 1.5 has 0.377 degrees, 0.042 m and 1.39 m.
- One outside probe is a warning. In [ViewNeXt](https://arxiv.org/abs/2612.06207), Cosmos 3 follows 3% to 4% of a sudden 3 degree turn of one frame, and 29% when four frames turn together. SEVA follows 94% to 96%. The model size is not named, and a smooth side sweep was not tested.
- We found no input for a warped view. Control videos such as depth need Cosmos3-Nano (16B). NVIDIA writes that the base Edge FP8 checkpoint "does not support video-to-video transfer".

**Reading.** Among video models, seeing a render from the new camera beats getting the camera as numbers. The cleanest pair shares one base model, Wan 2.2 5B: 99.07 and 85.17 with a splat render as input (GSExplorer, no code), 75.83 and 49.38 with camera numbers. A second test ([DreamTour](https://arxiv.org/abs/2611.33378), eight moves on 93 prompts) measures how far the travel direction is off: GEN3C 5.2 degrees, Lyra 2.0 56.0, SANA-WM 70.0, plain Wan 2.2 5B with a text command 93.8. A render alone is no guarantee: TrajectoryCrafter sees one and is still 37.6 degrees off. Cosmos3-Edge passes on licence and price. It has no proof for the other two rules, and it stops at 832 x 480. So it is a test candidate. Klein stays first, NeoVerse second.

**Do not trust small gaps in the WorldScore camera score.** FlashWorld renders a real splat with an exact camera and still gets only 84.43. Its README says "Identical results can yield different numerical values across evaluation runs". A user who ran the public UniView demo got 73.53 instead of the 97.72 its team reports ([issue 6](https://github.com/PKU-YuanGroup/UniView/issues/6), open since 2026-09-08, no answer). This is why section 6 measures the camera in pixels on our own scenes.

## 3. Why the others lost

**Routes**

- **(b) Video model with a clean licence, fine-tuned: close second.** NeoVerse takes the same input and has training scripts. It loses for now for three reasons. It works at 336 x 560, about a third of the pixels of a 768 px square, so new areas would look soft next to the photo. It needs a card with more than 40 GB. A fine-tune of 1,000 steps would take about 1.8 hours on an A100 80GB, about 4.80 USD (inferred from [Warp-as-History](https://arxiv.org/abs/2605.15182), where 1,000 steps of a 14B model take "about one hour on a single A800 GPU" with fewer frames). WorldForge V2 on LongCat-Video (MIT) beats UniView on newly exposed areas (LPIPS 0.364 against 0.443), but only its LoRA for MiniMax-H3 is public, and an own run at 480 x 832 would cost about 8 to 14 USD (inferred).
- **(c) Small feed-forward decoder with hidden Gaussians.** Our own earlier try reached LPIPS 0.427 against 0.311 for SHARP. InfiniSplat used 8 GPUs and about 100,000 steps, Spackle about 96 GPU hours. PRISM is the cheap public version and gets weaker as coverage falls. Regression also averages unknown content into blur.
- **(d) Panorama expansion.** Good for the area outside the photo frame. It leaves voids behind objects, so it cannot be the main step.
- **(e) Direct splat generator, fine-tuned.** PixWorld has public training code, but its authors used 32 H100 GPUs for 3 to 4 days for the first stage. Teaching it to use our depth is far above our budget. We use it as it is, as a rival.

**Single methods**

- **PixWorld:** see above. Its authors plan to publish numbers for the released model, so look again before the final run.
- **FlashWorld:** comparison only until the owner fixes the licence on the weights page. One question could settle it.
- **DiffusionGS** ([2411.14384](https://arxiv.org/abs/2411.14384), v8 2026-12-14): [code](https://github.com/caiyuanhao1998/Open-DiffusionGS) MIT, [weights](https://huggingface.co/CaiYuanhao/DiffusionGS) "license: apache-2.0", one photo to a scene splat. The public scene model is prepared and scored only on RealEstate10K house videos, with a score only at 256 px (LPIPS 0.257). No depth input. Possible extra baseline.
- **UniView** ([2608.04701](https://arxiv.org/abs/2608.04701)): "licensed under Apache-2.0", DL3DV from one photo LPIPS 0.392 (SEVA 0.444, GEN3C 0.484). It needs "VRAM ≥ 60GB" and about 125 s per clip on an A100, so it misses the price rule. No training code. Its default speed adapter [CausVid](https://huggingface.co/tianweiy/CausVid) is "cc-by-nc-4.0" and must be swapped. A user could not reproduce its camera score.
- **Uni3C** ([2504.14899](https://arxiv.org/abs/2504.14899)): [code](https://github.com/alibaba-damo-academy/Uni3C) and [weights](https://huggingface.co/ewrfcas/Uni3C) (2025-05) Apache-2.0, a control network on Wan 2.1 14B. In the UniView table it is almost equal (LPIPS 0.393). But it takes 21.2 minutes and 71.1 GiB per step on the H20 card, and its camera score falls from 89.29 to 59.01 after three steps. It misses the price rule.
- **InSpatio-World 1.5:** takes our depth and our camera matrices directly and is the cheapest video option. No numbers, and no licence on the weights page yet. Its script loads a Depth Anything 3 Giant model (CC BY-NC) by default, so we feed our own depth. We test it in stage A.
- **GLD** ([2603.22275](https://arxiv.org/abs/2603.22275)): multi-view model on Depth Anything 3 Base features, with exact cameras as input. From one photo it is weak: DL3DV PSNR 13.03 and LPIPS 0.543, with four photos 17.09 and 0.378. It takes no render of our splat, stops at 504 px and needs 66 s per scene. [Weights](https://huggingface.co/SeonghuJeon/GLD) "license: apache-2.0". The [code](https://github.com/cvlab-kaist/GLD) is MIT, but 10 of the 15 files in `src/cut3r_data` say "CC BY-NC-SA 4.0 (non-commercial use only)". A user could not reproduce it ([issue 9](https://github.com/cvlab-kaist/GLD/issues/9), open since 2026-05-18, no answer). The note [fill_and_repair.md](fill_and_repair.md) weighs it for repair with several photos.
- **SANA-WM** ([2605.15178](https://arxiv.org/abs/2605.15178)): 2.6B, 704 x 1280, one photo plus one camera matrix per frame. [Code](https://github.com/NVlabs/Sana) with training scripts. It is fast: its streaming version runs at about real time on an H100 with 47 GB. It loses on our first rule, because it gets the camera as numbers. In the DreamTour test its travel direction is 70.0 degrees off (GEN3C 5.2), and its WorldScore camera control is 45.88. The [weights](https://huggingface.co/Efficient-Large-Model/SANA-WM_bidirectional) say "license: apache-2.0", but the VAE and the refiner "inherit the LTX-2 upstream license". [That licence](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2) makes "Entities with annual revenues of at least $10,000,000" pay.
- **Matrix-3D** ([2508.08086](https://arxiv.org/abs/2508.08086)): one photo to a splat through a panorama video, [code](https://github.com/SkyworkAI/Matrix-3D) and [weights](https://huggingface.co/Skywork/Matrix-3D) MIT. Far too slow (36.3 minutes in the Panode test). Its photo to panorama step loads [FLUX.1-Fill-dev](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev), which has a non-commercial licence.
- **Lyra 2.0:** the card forbids it: the model and derivatives "may not be distributed, deployed, sublicensed, publicly displayed". Its training data is marked research use only. 14B parameters. Comparison only, never our base.
- **Gen3R** ([2601.04090](https://arxiv.org/abs/2601.04090)): MIT weights, but LPIPS 0.656 on DL3DV against 0.583 for FlashWorld. It ships a VGGT part whose licence we did not check.
- **PPMem** ([2610.23795](https://arxiv.org/abs/2610.23795)): clean licence, DL3DV LPIPS 0.335 against 0.474 for GEN3C. About 128 s per 25 frames, so it misses the price rule.
- **PRISM** ([2606.25430](https://arxiv.org/abs/2606.25430)): Apache-2.0, a splat in 36 s, DL3DV LPIPS 0.347. Softer the less the photo covers. It needs the Lyra 1 decoder under the NVIDIA Open Model License.
- **GenRec** ([2608.17832](https://arxiv.org/abs/2608.17832)): Mip-NeRF 360 from one photo LPIPS 0.490, GEN3C 0.580. Weights "cc-by-nc-4.0". Comparison only.
- **GSExplorer** ([2611.01543](https://arxiv.org/abs/2611.01543)): best camera scores here. No code: "Code Coming soon".
- **GEN3C and Lyra 1:** usable licence, but about 43 GB and 20 minutes to 2.8 hours.
- **ViewNeXt** ([2612.06207](https://arxiv.org/abs/2612.06207)): best perceptual scores from one photo today (Mip-NeRF 360 LPIPS 0.523, SEVA 0.581). Its base MiniMax-H3 excludes "the European Union, the United Kingdom, the Republic of Korea and the United States of America".
- **HY-World 2.0** ([2604.14268](https://arxiv.org/abs/2604.14268)): 712 s per scene. The licence "DOES NOT APPLY IN THE EUROPEAN UNION, UNITED KINGDOM AND SOUTH KOREA".
- **HunyuanWorld-Mirror:** turns photos, given together with any known depth and cameras, into a splat in one pass. It is a reconstruction model: it rebuilds what the photos show and is not made to invent hidden areas. Its [licence](https://huggingface.co/tencent/HunyuanWorld-Mirror/blob/main/License.txt) also excludes the EU, the UK and South Korea.
- **FLUX 3 Image Klein** (2026-10-13): newer than our base, but commercial use is free only while "gross annualized revenue is less than US$5,000,000" ([public copy of the licence](https://huggingface.co/unsloth/flux-3-image-klein/raw/main/LICENSE.md), the original page needs a login).
- **InSpatio-WorldFM** ([2603.11911](https://arxiv.org/abs/2603.11911)): Apache-2.0 image model, 512 px, no quality numbers. Its base PixArt-Sigma is under "openrail++".
- **Warp-as-History** ([2605.15182](https://arxiv.org/abs/2605.15182)): LoRA weights under CC BY-NC 4.0.
- **MetaView** ([2607.12000](https://arxiv.org/abs/2607.12000)): Apache card, but it needs Depth Anything 3 Giant weights under CC BY-NC 4.0.
- **InfiniSplat** ([2608.02437](https://arxiv.org/abs/2608.02437)): beats SHARP (LPIPS 0.277 against 0.299 on average), but adds nothing hidden and needs a project registration. Its first version uses Depth Pro weights from Apple.
- **Spackle** ([2609.30941](https://arxiv.org/abs/2609.30941)): the right idea (freeze the visible Gaussians, add only hidden ones), but it sits on SHARP and no code was found.
- **ORCA** ([2609.17450](https://arxiv.org/abs/2609.17450)): SD 1.5 inpainting at 512 px, no code found. **NeoMap** ([2607.01962](https://arxiv.org/abs/2607.01962)): CC BY-NC-SA. **VidSplat** ([2605.11424](https://arxiv.org/abs/2605.11424)): code not confirmed.
- **QuerySplat** ([2608.01186](https://arxiv.org/abs/2608.01186)): needs several photos and the VGGT-Omega weights under the "FAIR Noncommercial Research License".
- **GSCompleter** ([2604.20155](https://arxiv.org/abs/2604.20155)), **GaMO** ([2512.25073](https://arxiv.org/abs/2512.25073)), **OGGSplat** ([2506.05204](https://arxiv.org/abs/2506.05204)) and [2611.35287](https://arxiv.org/abs/2611.35287): made for several input photos (abstracts read). GSCompleter uses the same generate, lift and register idea as our plan.
- **GSComplete** ([2609.08449](https://arxiv.org/abs/2609.08449)): completes single objects. Code only "upon acceptance". **WorldExpand** ([2611.34810](https://arxiv.org/abs/2611.34810)): starts from a panorama (abstracts read).
- **ArgsWorld, WorldWithin, LucidLyra, DreamTour, Martel:** no weights found.
- **OVIE** (MIT card, the code repo has no licence file): one fast pass per view, but soft, 512 px, and no splat. Good cheap baseline.
- **Named here only as yardsticks, not free for us:** SEVA ("[Stability AI Non-Commercial License Agreement](https://github.com/Stability-AI/stable-virtual-camera/blob/main/LICENSE)"), TrajectoryCrafter ("[refrain from using it for any commercial or production purposes](https://huggingface.co/TrajectoryCrafter/TrajectoryCrafter/blob/main/LICENSE_MODEL)"), LagerNVS ("[fair-noncommercial-research-license](https://huggingface.co/facebook/lagernvs_general_512)"), HY-World 1.5 ([licence](https://github.com/Tencent-Hunyuan/HY-WorldPlay/blob/main/License.txt) excludes the EU, the UK and South Korea), OmniRoam ([card](https://huggingface.co/Yuheng02/OmniRoam) says "license: other" and names no terms).
- **Object models** (Idol, TripoSplat, [NVIDIA Asset Harvester](https://huggingface.co/nvidia/asset-harvester) for road objects, NVIDIA Open Model License): a strong answer for one object, not for a scene. We can call one of them for pure object photos.
- **NVIDIA Harmonizer:** cleans splat renders, does not fill holes. Optional polish, see step 7 in section 5.
- **DA3-LARGE-1.1:** card Apache-2.0, README CC BY-NC 4.0. Comparison only.

## 4. Search to beat the winner

Done on 2026-12-24, newest first.

- arXiv listing, "single image 3D Gaussian scene", 50 newest. arXiv abstracts: "single image" with "3D Gaussian Splatting" and "generative" and "scene" (22 hits), "novel view synthesis" with "single image", "diffusion" and "camera control" (12), "single image" with "explorable" and "3D scene" (41), one-step diffusion novel view synthesis (16), "RGB-D" inpainting Gaussian "single image" (1), "image editing model" Gaussian scene (2), "single photo" Gaussian (2), "single photograph" 3D scene (8), "single image" "novel view synthesis" LoRA (0), "warp" "LoRA" "single image" 3D (0), "3DGS" "world state" (0), "image editing" "novel view" LoRA warped (0), "frame model" in the title (11, one relevant), "single-view" occluded Gaussian completion (1, not relevant).
- arXiv on camera accuracy: "camera control" "Wan2.2" benchmark (0), "camera-controlled" video benchmark reconstruction (0), camera pose accuracy benchmark for video world models (2, not relevant), "Cosmos3-Edge" (6, none on camera), "Cosmos 3" camera control (0).
- WorldScore leaderboard, 34 entries.
- Hugging Face, newest 100 models each for the tags gaussian-splatting, 3dgs, novel-view-synthesis and image-to-3d, all public LoRAs on FLUX.2 [klein] 4B, the newest 200 Apache-2.0 image editors, and name searches for the rivals above.
- Web search for Apache-2.0 single image to splat models from December 2026, and for camera accuracy of Cosmos3-Edge and Wan2.2-Fun (nothing).
- GitHub issue lists of NeoVerse, UniView, InSpatio-World 1.0, PixWorld, FlashWorld, PRISM, GenRec and ai-toolkit, to find failed reproductions. The list of InSpatio-World 1.5 could not be read.
- The notes [fill_and_repair.md](fill_and_repair.md) and `inpainting.md` of this project pointed us to the two klein papers (room LoRA and RobotDLSS) and to GLD. We then read all three.
- A last pass over every model that this note quotes, to check its licence. It added SANA-WM and Matrix-3D to section 3, the object step from WarpHammer to section 5, and the licence state of RobotDLSS to section 2.

**Result:** two groups of challengers. NeoVerse, UniView, InSpatio-World and PPMem have public Apache-2.0 releases, but they make videos or views, not a finished splat, and none has a splat score from one photo. NeoVerse is the strongest because weights and training scripts are public. GLD and SANA-WM are weaker: one is poor from a single photo, the other misses the camera. PixWorld, FlashWorld and DiffusionGS make a finished splat from one photo in seconds. They stop at 480p to 512 px, do not use our depth, and only DiffusionGS has a clear licence on its weights page. No public LoRA for FLUX.2 [klein] 4B does this job yet. Larger clean image editors exist (Qwen-Image-Edit-2511 with 20B parameters, SenseNova-U1.6, Boogu-Image-0.1-Edit with 10B). They are an upgrade for the image model later, not for a 5 USD run.

## 5. Plan for our own version

### Inputs and outputs

- Input: one RGB photo. Focal length from EXIF when present. The two shipped depth models do not estimate it. Without EXIF `DA3-BASE` (Apache-2.0) guesses it. The guess is weak: 7 to 11% off on photos of a normal width, and 32 to 81% too long on photos 90 degrees wide (measured).
- Output: one splat file. The lift has at most one disc per pixel of the photo, so 0.4 million for 768 x 576 px and 0.8 million for 1,024 x 768 px. The side views add more. The splat should hold for a sideways camera move up to about half of the median scene depth (target, not proven).

### Pipeline

1. **Depth (frozen). Built.** `DA3MONO-LARGE` gives the shape. One scale and one shift per photo bring it to `DA3METRIC-LARGE`, which gives the metres and the sky mask. This fit needs no truth. The README formula for the metres is `metric_depth = focal * net_output / 300.` The focal length counts in pixels of the picture that goes into the network, which is 504 px long, and not in pixels of the photo. Without this step the photos of SplatPipe come out 1.1 to 1.7 times too small (measured). Most likely this is why an earlier test of ours found depth too small by 1.25 to 1.94 times (inferred).
2. **Lift (no training). Built.** One thin disc per pixel, lying in the surface. Its spread (one sigma) is 0.75 px, and more up a slope, and its opacity is 0.99. Discs on depth edges are taken out, so nothing stretches between front and back. The sky goes on a dome ten times as far away as the farthest thing. These base Gaussians stay frozen.
3. **Side cameras.** Six anchors: left and right at a middle and a far distance, one above, one pulled back. Each looks at the scene centre.
4. **Repair (our LoRA).** Render the current splat at the anchor. Paint every pixel with rendered opacity below 0.95 pure green (GSExplorer uses the same limit). Also paint a pixel green when its ray passes close behind something in the photo, because the unseen side of that thing can be in the way. `look_from` does both (built). Image 1 is this render, image 2 is the photo. The model returns the full view.
5. **Add only the hidden part.** Run Depth Anything 3 on the completed view. Fit scale and shift on known pixels, with more weight on the background side of each hole. Blend the depth at the hole border. Add discs only inside the hole mask. Reject every new disc that would appear in front of the photo's own surface when seen from the photo camera. The open editor [splat-repair](https://github.com/NicolasDrum/splat-repair) (Apache-2.0) already lifts a filled view back into splats: one flat splat per pixel, turned to the surface, with a spread of 0.62 px and an opacity of 0.97 (code read, not run). We took this recipe and none of its code. `lift_photos` already adds a second photo only where the first one leaves a hole (built). The fit of the new depth and the blend at the border are still to do.
6. **Repeat** for the next anchor. Each render already contains what was added before, so views agree.
7. **Short fit with gsplat.** Panode uses 800 steps at the start and 100 per added view. We start there. The photo view has the highest weight. Completed views only count inside their hole masks. Optional polish: [NVIDIA Harmonizer](https://huggingface.co/nvidia/Harmonizer) (0.6B, NVIDIA Open Model License, 28 ms per 576 x 1024 image on an H100) cleans rendered views before a last short fit. It was trained on driving scenes only, and an open issue reports a gap between the public checkpoint and the paper demo. Test it, do not count on it.

**Optional extra for one dominant object** (a car, a statue, a table). Before step 3, cut the object out, build its 3D model, fit it to our depth, and add only the surface that the photo does not show. The gain in WarpHammer is large (section 2). That method uses only the shape, because the colour of such models "can deviate from the reference scene's illumination and appearance". Our LoRA has not seen shape-only input, so we would start with the colours of the object model and fit a colour gain on the visible part (inferred). TripoSplat (MIT card) and Idol (Apache-2.0 card) need an alignment step. SAM 3D, used in the paper, returns the object at the right place and scale. Its [SAM License](https://github.com/facebookresearch/sam-3d-objects/blob/main/LICENSE) shows no ban on commercial use, but it bans military and weapon uses, and the download is gated. Do this after the main run. Keep it only if LPIPS on the object falls by at least 15% on garden and bicycle (our own threshold).

Why frozen base Gaussians: Spackle shows that training the base on invented views damages the visible part. ORCA and Panode also only add.

### Depth and lift, measured

We took one photo from each of 28 places:

| Source | Places | What they are | What the truth is |
|---|---|---|---|
| Wanderland | 8 | real streets and one indoor place, 90 degrees wide | laser points |
| SplatPipe | 8 | real rooms and houses, phone and tablet | LiDAR of the phone, coarse |
| BlendedMVS | 8 | real photos drawn again from a 3D model | exact depth and cameras |
| TartanAir | 4 | synthetic, 90 degrees wide | exact depth and cameras |

None of the places is `locked`. The truth gets one scale per photo and no shift, because in use nobody could correct a shift. The sky is left out of every number. The comparison of the networks ran once, on 2026-12-24. `uv run check-photo-lift` repeats the proofs of the lift.

**Which depth network** (measured). First the median error of the depth. Then a view from a second true camera after the lift: how far the visible part is off and its LPIPS (VGG), over 36 views of the 12 exact places. The longer side of the picture in the network is 504 px, unless the row says otherwise.

| Depth | Wanderland | SplatPipe | BlendedMVS | TartanAir | All 28 | Side view off | LPIPS |
|---|---|---|---|---|---|---|---|
| METRIC | 3.8% | 2.8% | 6.8% | 8.1% | 5.0% | 8.5 px | 0.330 |
| METRIC, 756 px | 3.8% | 2.6% | 7.8% | 8.2% | 5.2% | 9.5 px | 0.336 |
| METRIC, 1,008 px | 4.2% | 2.3% | 6.7% | 8.1% | 4.9% | 8.6 px | 0.335 |
| MONO | 5.3% | 10.9% | 12.1% | 10.2% | 9.5% | 12.9 px | 0.378 |
| MONO, 1,008 px | 6.2% | 12.3% | 10.8% | 13.3% | 10.3% | 12.6 px | 0.380 |
| **MONO fitted to METRIC (taken)** | 4.6% | 2.3% | 5.5% | 3.5% | 4.1% | 6.2 px | 0.310 |
| MONO fitted to METRIC, 1,008 px | 4.3% | 2.4% | 5.1% | 5.4% | 4.1% | 6.4 px | 0.314 |
| DA3-LARGE-1.1 (only compared) | 6.2% | 2.4% | 3.3% | 5.0% | 4.1% | 5.3 px | 0.291 |

**How sharp the edges are** (measured). First BlendedMVS, then TartanAir. An edge is a place where the true depth jumps by more than 15% from one pixel to the next while both sides are calm for 12 px. It is found when our depth has at least a third of the jump there.

| Depth | Edges found | Width of an edge | Distance from the true edge |
|---|---|---|---|
| METRIC | 86%, 66% | 3.4 px, 2.8 px | 0.84 px, 0.87 px |
| METRIC, 1,008 px | 86%, 67% | 2.4 px, 1.8 px | 0.47 px, 0.55 px |
| MONO | 96%, 69% | 3.5 px, 3.0 px | 0.84 px, 0.73 px |
| MONO, 1,008 px | 97%, 69% | 2.4 px, 1.8 px | 0.64 px, 0.55 px |
| **MONO fitted to METRIC (taken)** | 92%, 68% | 3.1 px, 3.0 px | 0.78 px, 0.71 px |
| MONO fitted to METRIC, 1,008 px | 95%, 69% | 2.0 px, 1.5 px | 0.55 px, 0.55 px |
| DA3-LARGE-1.1 (only compared) | 83%, 56% | 4.1 px, 4.5 px | 0.87 px, 1.07 px |

- **Why we take MONO fitted to METRIC:** of the networks we may ship it is the best one in the second view. It is closer than METRIC in 31 of 36 views, and it finds more edges.
- **What speaks against it:** on Wanderland and SplatPipe it is a draw. METRIC is a little better on the first, the fitted depth on the second. It also needs one more network, which costs 1.3 GB and 0.12 s.
- **What the networks have seen:** the [paper](https://arxiv.org/abs/2511.10647) names BlendedMVS and TartanAir as training data of the teacher and of the networks for many views, which are DA3-BASE and DA3-LARGE-1.1. METRIC and MONO learned from the depth that the teacher found on other photos. So their numbers on these two sources are fairer than we first thought, but an influence through the teacher is possible. The numbers of DA3-LARGE-1.1 there look better than they are. Wanderland is not named, and SplatPipe was recorded after the networks came out.
- **Why not 1,008 px:** the edges are sharper, but the second view is not better, and the two networks need 1.2 s instead of 0.24 s. The photos of BlendedMVS and TartanAir are only 768 and 640 px wide. We had to enlarge them for this row, so photos with more pixels could gain more.
- **Metres:** in 19 of the 20 places with a known size, the true size is 0.9 to 1.4 times ours. The last one is a synthetic cave, which is 10.6 times as large. Nothing in it tells a network how large its rocks are (inferred).

**The focal length without EXIF** (measured). DA3-BASE guesses it. On photos 90 degrees wide it is always too long.

| Source | Error of the guess, mean size | Range | Always 0.8 times the longer side |
|---|---|---|---|
| Wanderland, 90 degrees wide | 60% | +51 to +81% | 60% |
| SplatPipe | 11% | -27 to +3% | 5% |
| BlendedMVS | 7% | -2 to +15% | 8% |
| TartanAir, 90 degrees wide | 37% | +32 to +45% | 60% |

So the network is hardly better than a fixed guess. Take the EXIF data or let the person say it whenever possible.

**What a wrong focal length does to a view from the side** (measured). Medians over the 12 exact places. The ranges cover three views, and a focal length that is too short or too long.

| Focal length | We choose the side camera | The same without a common shift and zoom | The side camera is a true one |
|---|---|---|---|
| 5% off | 3.6 to 6.7 px | 0.4 to 0.9 px | 10 to 13 px |
| 10% off | 7.2 to 13.4 px | 0.8 to 1.7 px | 19 to 27 px |

In the product the middle column counts. We choose the camera ourselves, so nobody misses a common shift. In training pairs the last column counts: the truth comes from a real second camera, so a pair always needs the true focal length. Errors above 10%, like those of the guess on wide photos, are not measured.

**The lift with exact depth** (measured)

| What | `classic` | `web-viewer` |
|---|---|---|
| Second true camera, 36 views: how far the visible part is off | 0.50 px | 0.62 px |
| The worst view | 2.15 px | 1.97 px |
| Holes in closed surfaces | 0.27% of their pixels | 0.79% |
| Flat walls, a floor and a roof known by hand: holes | none | none |
| The same: most px off, for a wall that faces the photo | 2.1 px | 1.5 px |

- **From its own camera the lift gives the photo back** with 33.7 dB, at least 26.9 dB.
- **Two of the 36 views are more than 1 px off in `classic`** (1.35 and 2.15 px). In these two the order of neighbouring discs from front to back changes most, so this is most likely the reason (inferred).
- **Why anything moves:** neighbouring discs overlap and the nearer one is drawn first, so the picture leans to its side by about 1 px. Smaller discs do not help. At 0.6 px `web-viewer` covers every pixel by less than 95%, even from the photo's own camera. So the discs stay large, and their colours are corrected in ten rounds until the photo comes back. This brings a view from the side from 1.2 to 0.5 px.
- **Two photos in one splat:** the second one adds only what the first one leaves unknown. Seen from a third camera, 57% of the picture is known instead of 47%. The added part is as good as the rest, 20.6 dB both, and the splat has 64% of the discs of two full lifts. Photos with different exposure need a colour gain first.

**Hidden things that are shown as known** (measured with exact depth). A view from the side can look past an object and show the wall behind it, although the unseen side of the object belongs there. So a ray that passes close behind something, through space the photo never saw, now counts as unknown. The table says how close.

| Close is up to this share of the depth | Known pixels that are in truth covered | Right pixels lost | New holes |
|---|---|---|---|
| no rule | 2.6% | none | none |
| 10% | 1.9% | 0.5% | 1.4% |
| **20% (taken)** | 1.7% | 0.9% | 2.0% |
| 40% | 1.5% | 1.5% | 2.8% |

- When the thing in the way lies in the view of the photo, the rule finds 48 to 73% of these pixels. Most of what is left is covered by things outside that view, which nobody can know. In one view of a harbour 19% of the known pixels stay wrong for this reason.
- Things narrower than 3 px are left out, because most of them are single wrong depths.
- With our own depth the rule adds 0.5 to 2.4% of holes. Its gain cannot be measured there, because the errors of the depth are larger than the distance the rule looks at.

**Time** (measured, warm, on a T4, the card uses 4.2 GB)

| Photo | Depth | Lift | One view | Together |
|---|---|---|---|---|
| 768 x 576 px | 0.22 s | 0.19 s | 0.13 s | 0.54 s |
| 1,024 x 768 px | 0.22 s | 0.33 s | 0.28 s | 0.83 s |

Three runs gave 0.52 to 0.59 s and 0.80 to 0.89 s.

**First look at the whole way** (measured, one seed, not an evaluation). Ten photos were lifted with our own depth and seen from a second true camera. Then the untrained 4-step model filled the green. Sheets: [1](image_to_splat/first_look_1.jpg), [2](image_to_splat/first_look_2.jpg). Between 3 and 65% of a picture was unknown. In all ten the known part stayed exactly as it was, and no view was refused.

- **Good, four of ten:** the columns, the car park, the hospital room with narrow holes, and the forest, which got one false piece of roof.
- **With faults, two of ten:** the fountain gets a false red stripe that comes from the photo. The cave gets a seam and dark rocks from the photo.
- **Bad, four of ten:** a second doll beside the doll, a second pair of boots, a first-aid bag with a stool and a pole twice, and a whole harbour street twice. In two of them some green stays, once as dark green inside a boot.
- **The pattern:** narrow holes beside objects are filled well, and wide borders are often continued well. When a large hole lies where the photo shows an object at the same place on the screen, the model paints that object again. The first look in [fill_and_repair.md](fill_and_repair.md#510-first-look-at-the-untrained-model) found the same, and training must fix it.

### Model to train

- **One LoRA or a shared one.** The note [fill_and_repair.md](fill_and_repair.md) plans one shared LoRA for repair, inpainting and this job, and names the test that decides. If the shared LoRA wins, that note sets the input pictures and the training run. This note still defines the pairs, the pipeline, the tests and the kill rule. The plan below is the stand-alone version with two input pictures.
- Base: FLUX.2 [klein] base 4B (3.88B parameters, multi-reference editing). Frozen: transformer, VAE, text encoder, depth model.
- LoRA rank 64, alpha 32, the same as the room LoRA, on attention and feed-forward layers. Two condition images. The [ai-toolkit](https://github.com/ostris/ai-toolkit) trainer (MIT) supports up to three for this model.
- Known trouble in ai-toolkit: with condition images, switch latent caching off (issues [652](https://github.com/ostris/ai-toolkit/issues/652) and [656](https://github.com/ostris/ai-toolkit/issues/656)). With a batch above 1, all condition images must have the same size, and flips must be made in the data, not by the trainer ([open pull request 1101](https://github.com/ostris/ai-toolkit/pull/1101)). Load the LoRA with a diffusers version that has the fix from [pull request 13030](https://github.com/huggingface/diffusers/pull/13030).
- Text: one fixed instruction, encoded once, so the text encoder is not needed at run time. In the splat-repair test a short human description was a little better than a constant prompt (LPIPS 0.397 against 0.432), but it needs a captioning model. Test it later.
- Loss: the normal flow-matching loss, with weight 1 on known pixels and 2 in the holes. Panode uses the same kind of extra hole loss.
- 1,500 steps, batch 2, learning rate 1e-4 (the vendor suggests 8e-5 to 1e-4, the room LoRA used 1e-4). First 1,000 steps at 512 px, last 500 at 768 px. Save every 250 steps.
- Run the result on the distilled 4-step model first. The vendor says it "typically gives better results than the base model", and the room LoRA runs on it. The author of a public [360 outpaint LoRA](https://huggingface.co/nomadoor/flux-2-klein-4B-360-erp-outpaint-lora) says "Distilled models do not produce good results in most cases". So test the base model too and keep the better one.

### Training pairs

One pair is: the lift of the source photo seen from the target camera, the source photo, the mask of the holes, the target, and one line of facts with source, scene, licence and split. The [model card](../models/fill_and_repair/README.md#training-pairs) of the fill and repair model describes the files. No pair is built yet.

1. Take a source and a target photo from the same scene.
2. Run the real Depth Anything 3 on the source, always with the true focal length. Bend its depth to the true depth by a smooth factor (see below). Its errors at object borders stay. This matters: the splat-repair author found that renders from true depth are "too clean" to replace real ones.
3. Lift and draw with exactly the code of the product, `lift_photos` and `look_from`, with the rule for hidden things.
4. Keep a pair if the hole ratio is 8% to 60%, at least 40% of the target is visible in the source, and the visible part matches after a colour fit. Drop it if the visible part as a whole is shifted by more than 4 px. Measure one shift per picture with ECC registration, away from the hole borders (GSExplorer does the same, with the same limit). This removes moving things and bad cameras. Pixels beside a hole that are still more than 4 px off, and pixels that are in truth covered, do not count in the loss (not built yet).
5. Fit a colour gain per channel on visible pixels, so the LoRA does not learn exposure jumps. On ten places the gain was 0.84 to 1.08 (measured). In a street with hard shadows a seam of brightness stays, because one gain per channel cannot follow it.
6. In 30% of the pairs, lift two source views instead of one. This copies the later anchors, where part of the hole is already filled. `lift_photos` takes both. Bring their colours together first.

**How a pair is stored.** Outside the mask the target must equal the first picture. But a lift from real depth never equals the second photo there. So we put the target together: outside the mask it is the lift itself, inside the mask it is the second photo, after one gain per colour channel that is measured on the known pixels.

We compared four depths for the lift on ten places and looked at all ten along the border of the holes (measured). The numbers are for the last 8 known pixels before a hole.

| Depth | Off, median | 90% are below | More than 4 px off |
|---|---|---|---|
| ours, one scale | 6.3 px | 19 px | 53% |
| ours, bent by a smooth factor over the picture | 1.9 px | 9.7 px | 28% |
| **ours, bent, and the factor may differ between near and far (taken)** | 1.3 px | 7.0 px | 20% |
| exact depth | 0.4 px | 1.0 px | 2% |

- With one scale, lines and outlines break at the border in at least five of the ten. The model would learn to break lines.
- With exact depth the pair is clean, but nothing in it looks like the ragged borders of our real depth. The model would meet those for the first time in use.
- With the bent depth the lines connect and the ragged borders stay. Its error is still 0.9%.
- How we bend: the logarithm of true depth over our depth goes into a grid with 12 cells along the longer side and 6 steps of depth. Every cell takes a middle value that ignores outliers. The grid is smoothed once, and our depth is multiplied by the factor that is read back from it.

The code for this is not in the repo yet. It comes with the code that builds the pairs.

Do not go for extreme moves in training. OVIE got worse when the typical shared area fell from 59% to 21% (LPIPS 0.280 to 0.310 on RealEstate10K).

| Source | Pairs | What it teaches |
|---|---|---|
| BlendedMVG (CC BY 4.0) | 700 | Buildings, streets from above, statues |
| Wanderland (Apache-2.0) | 500 | Real outdoor scenes |
| TartanAir V2 (CC BY 4.0) | 400 | Rooms, city and nature, exact depth, synthetic |
| uCO3D (CC BY 4.0) | 200 | Large moves around an object with a real background |
| Megalith-10M (CC0 rows) | 200 | People, streets, nature, single photos only |

That is 2,000 pairs (inferred target), with 200 kept for validation, split by scene. Start training with the first 300 to 500 good pairs. Small sets can work: 38 pairs (splat-repair), 50 clips from eight scenes (WorldForge V2), 50 to 200 (vendor advice for edit LoRAs), about 1,000 (360 outpaint LoRA). The room LoRA used 2,500. More variety beats more pairs of one scene: at most 8 pairs per scene.

**Pairs from single photos (Megalith).** We use the published recipe of [NeoVerse](https://arxiv.org/abs/2601.00393) (Apache-2.0 [code](https://github.com/IamCreateAI/NeoVerse/blob/main/diffsynth/pipelines/wan_video_neoverse.py)).

1. Lift the photo. Shift the camera sideways and keep it aimed at the scene centre.
2. Drop all Gaussians that are hidden from there. NeoVerse does this in every sample.
3. In 70% of the samples, also smooth the depth map seen from the shifted camera with an average filter, and move the Gaussians to the smoothed depth. This copies the flying pixels at object borders. The other 30% stay as they are.
4. Render the rest back into the photo camera. The photo is then the exact target.

- **The reference picture must not be the photo.** The photo is the target here, so the LoRA would only learn to copy it. Use a plain green picture as image 2. In [fill_and_repair.md](fill_and_repair.md) green means "nothing is known here". This also teaches the LoRA to trust the render: GSExplorer drops its reference in half of the training samples for this reason.
- **Size of the shift.** The [training config](https://github.com/IamCreateAI/NeoVerse/blob/main/training/configs/train.yaml) of NeoVerse uses 0.01 to 0.1, and a filter of 11 to 51 px at 336 x 560. The unit is not explained. Most likely this is 1% to 10% of the scene depth (inferred), which leaves small holes. So set our shift as a share of the median depth and raise it until the holes cover 8% to 60% of the picture. Scale the filter with the image size.
- The NeoVerse paper reports ghosting and "blurred outputs" when these simulated errors are missing. Test on 20 photos first.

**Augmentations, most important first**

1. Real errors of Depth Anything 3 in every pair with two photos, plus the average filter on depth in the single photo pairs.
2. Mask growth by 0 to 8 px, and extra random holes (blocks, stripes, bands), so the model also repairs dirty borders. Panode uses such shapes with 10% to 60% missing. NeoVerse and InSpatio-WorldFM also drop parts of the input at random.
3. Lower the depth resolution with bilinear sampling on half of the pairs, and blur it slightly on 10%. HY-World 2.0 does this to copy bleeding edges and floaters. It also warns that strong point cloud distortion is "not suitable".
4. Colour jitter, blur and JPEG on the reference photo only.

Do not add large scale or shift errors. In GenRec a scale and shift error costs 2.3 dB (17.35 to 15.08), a border error only 0.1 dB. The LoRA cannot repair wrong geometry. The alignment step must prevent it. Do not add errors of the focal length either. We had planned up to 5%. Seen from a true second camera, 5% moves the visible part by 10 to 13 px (measured), far more than the 4 px we allow.

### GPU, memory and cost

- These are the estimates for a LoRA of its own. The shared LoRA is measured: [fill_and_repair.md](fill_and_repair.md#57-gpu-and-cost) has the seconds, the memory and the price of its training and of one call.
- GPU: L40S 48 GB at 1.99 USD per hour. A 24 GB card can work too: the room LoRA was trained at 768 px with batch 4 on 24 GB, with one input picture. We take the L40S for speed and for room for the second picture. Expected peak about 18 to 24 GB (inferred).
- Time, first source: 1,500 steps at 512 px without condition images take 15 to 45 minutes on an A10G ([AWS](https://docs.aws.amazon.com/deadline-cloud/latest/developerguide/flux2-klein-lora.html), batch size not stated, we assume 1). Two condition images mean 2.3 times the tokens at 512 px and 4.8 times at 768 px. Batch 2 doubles the work. An L40S is about twice as fast. That gives 0.8 to 2.4 hours, or 1.60 to 4.80 USD (inferred).
- Time, second source: the room LoRA took 12 hours for 12,000 samples at 768 px on an A5000. An L40S is about two to three times as fast. That gives about 1 to 1.4 hours, or 1.90 to 2.90 USD for our run (inferred). Both sources agree.
- Measure the seconds per step in the first 50 steps. Stop the run at 5 USD in any case.

| Step | USD (inferred) |
|---|---|
| Stage A, camera test (section 6) | 1.70 |
| Training pairs | 1 |
| LoRA, 1,500 steps | 1.60 to 4.80 |
| Stage B and final evaluation | 2 to 3.50 |
| **Sum** | **6.30 to 11** |

No single run passes 5 USD, but the sum is above the 5 USD planned per model. A lean version costs about 5 to 6 USD: stage A without Cosmos3-Edge, 500 pairs, 1,000 steps at 512 px.

- Use at run time: depth, lift and one view take 0.5 to 0.9 s on a T4, and one filled view of 768 px takes 2.0 s on an L40S with the 4-step model (both measured). So six anchors take about 15 s (calculated). The fit takes 20 to 60 s (inferred). Total at most 50 to 110 s on an L40S, 0.03 to 0.06 USD (inferred). With the base model at 20 steps the anchors alone need about 100 s, and the cost reaches about 0.11 USD. So both limits depend on the distilled model.
- Plan B settings (NeoVerse config): 81 views at 336 x 560, batch 1, learning rate 1e-5. By default only the control branch is trained. A LoRA option with rank 32 exists.
- Plan B needs a small code change (code read, not run). The NeoVerse pipeline takes colour, depth, mask, camera poses and intrinsics of our own splat render (`target_rgb`, `target_depth`, `target_mask`, `target_poses`, `target_intrs`). When all five are given, it skips its reconstructor. But the loader still opens the reconstructor file, and `model_config.py` imports its code. Cut both out. Mark a pixel as known from opacity 0.95 up (the default of 1.0 repaints everything), and use the photo as the first frame. Scale our scene so that its centre is at a depth of about 1: the code normalises the depth but not the camera positions, and its own orbit has a radius of 1.0 (scale inferred). For a fine-tune, also add the five inputs to `train.py`, which does not pass them yet.

## 6. Evaluation

### Cheap test before training

It answers two questions: which generator follows our camera, and which one gives the best splat. Ten scenes, each with one source photo and one true side photo: kitchen, office1b, seating_area and workshop (Eyeful Tower), garden, bicycle, room and counter (Mip-NeRF 360), Alameda and Berlin (Zip-NeRF). Five pairs have 10% to 30% holes, five have 30% to 60%. Depth, scale and splat fit are the same for all. These scenes choose the generator, so leave them out of the final score.

- **Stage A, camera.** About 30 GPU minutes on an RTX PRO 6000, about 1.70 USD (inferred). Untrained klein 4B makes 20 images. NeoVerse (4-step mode), InSpatio-World 1.5 and Cosmos3-Edge (with its camera track) make 10 clips each, from the source camera to the side camera. Measure the median pixel shift on visible pixels between the last frame and our splat render at the true camera, with OpenCV optical flow. Pass: at most 4 px at 832 px width. Cosmos3-Edge may use its best matching frame, because a wrong speed can be fixed and a wrong path cannot. Untrained klein does not have to pass, the LoRA is meant to fix this. The code of InSpatio-World 1.0 changes the number of frames by itself, the option `--disable_adaptive_frame` stops it. We saw no such step in the inference script of 1.5. PixWorld and FlashWorld skip stage A, their output is a splat. UniView, Uni3C, PPMem and GEN3C stay out, they miss the price rule. Wan 2.2 with camera input and SANA-WM stay out on their camera scores.
- **Stage B, splats.** For those that pass, plus PixWorld, and FlashWorld as a research comparison. About 30 more GPU minutes, about 1.70 USD (inferred). Fit one splat per scene and generator. For the two direct models, fit one scale factor between their depth and ours in the photo view. Then test two versions: their splat as it is, and only the part that falls into our holes, added to our own lift. Measure LPIPS between the generated frames and the fitted splat, which shows if the frames agree (Lyra 2.0 reports the same: 0.381 for itself, 0.504 for GEN3C on DL3DV). Then DreamSim and LPIPS on hidden areas against the true photo, the agreement between views, and USD per photo. The cheapest generator within 3% of the best hidden-area DreamSim becomes the rival our LoRA has to beat.

### Final evaluation

**Test photos.** The other scenes of Eyeful Tower, Mip-NeRF 360 and Zip-NeRF. Never used for training. About 200 pairs of a source and a true target photo. They contain few people and streets, so add 30 held-out CC0 photos that are judged without a true target.

**Moves.** Sort by hole ratio of the plain depth lift, the same for all methods: small below 10%, medium 10% to 30%, large 30% to 60%. Report also the camera shift divided by the median depth. Use one scale factor per scene, the same rule for every method.

**Visible and hidden areas are scored apart, with one shared mask.** GenRec and WorldForge V2 also do this.

- Visible area: LPIPS on masked feature maps, PSNR, SSIM.
- Hidden area, look: LPIPS, DINOv2 and DreamSim similarity to the true photo. KID on crops around hidden areas (KID, because FID needs more images). MUSIQ or CLIP-IQA for sharpness.
- Hidden area, geometry: run the same depth model on the completed view and on the true photo, fit one scale, and report the relative depth error inside the holes. The room LoRA shows why: its gain sits in the geometry, not in LPIPS.
- Holes: share of pixels with rendered opacity below 0.5.
- Agreement between views: `Agreement` and `Conflicts` of `uv run evaluate` on a side path. We do not use MEt3R, because its default backbones are CC BY-NC-SA.
- `uv run evaluate` measures PSNR, SSIM, LPIPS (AlexNet and VGG), the same inside a mask, and the agreement. DreamSim, DINOv2, KID and MUSIQ are not part of it yet.
- Time and peak memory.
- Mean of three seeds for every method with random sampling.

Do not rank by full-frame PSNR. In the ViewNeXt table LagerNVS has the best PSNR on Mip-NeRF 360 (14.07) and the worst LPIPS (0.855).

**Baselines that can be run**

| Baseline | Links | Use |
|---|---|---|
| Plain depth lift, and the same with a simple colour fill | our own code | floor |
| **Untrained start:** FLUX.2 [klein] 4B, same two images, same text | [weights](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | the number to beat |
| Public outpaint LoRA for green areas | [weights, Apache-2.0](https://huggingface.co/fal/flux-2-klein-4B-outpaint-lora) | best free image option |
| NeoVerse with our depth, then the same splat fit | [code](https://github.com/IamCreateAI/NeoVerse), [weights](https://huggingface.co/Yuppie1204/NeoVerse) | plan B, main video rival |
| InSpatio-World 1.5 with our depth, then the same splat fit | [code](https://github.com/inspatio/inspatio-world-v1.5), [weights](https://huggingface.co/inspatio/world-1.5) | cheapest video option |
| PixWorld, 4-step model | [code](https://github.com/SensenGao/PixWorld), [weights](https://www.modelscope.cn/models/SensenGao/PixWorld) | one photo to a splat, rival once the licence of the weights is confirmed |
| FlashWorld | [code](https://github.com/imlixinyang/FlashWorld), [weights](https://huggingface.co/imlixinyang/FlashWorld) | one photo to a splat, research comparison until the licence is clear |
| PRISM | [code](https://github.com/microjie372/PRISM), [weights](https://huggingface.co/microjet378/PRISM) | feed-forward, commercial |
| Apple SHARP | [code](https://github.com/apple/ml-sharp), [weights](https://huggingface.co/apple/Sharp) | research comparison only |
| GenRec, with its Mip-NeRF 360 script and masks | [code](https://github.com/atcelen/GenRec) | research comparison only |

Optional: Cosmos3-Edge if it passes stage A, DiffusionGS, UniView, PPMem.

Also run our pipeline once with the true photos at the anchors. This shows the best score the splat part can reach, and separates its errors from the errors of the image model.

**Clear win** (our own thresholds)

- Hidden-area LPIPS at least 15% lower than the untrained start on medium and large moves, and DreamSim better too. For scale: the splat-repair LoRA lowered LPIPS by 22% against its untrained base, the room LoRA by only 2%. So a gain of 5% to 15% also counts if the depth error in the holes falls by at least 20% (room lines: 31%).
- Better than the rival from stage B on hidden-area LPIPS and DreamSim.
- Visible-area LPIPS at most 0.01 worse than the plain lift.
- Holes below 2% at medium moves.
- Better than SHARP on hidden areas at large moves.

**Kill rule**

- After 500 steps (0.40 to 1.20 USD of training, inferred): stop if on validation pairs neither the hidden-area LPIPS is at least 5% better nor the depth error in the holes at least 10% better than both the untrained start and the public outpaint LoRA.
- At the end: if the best untrained generator we may ship (NeoVerse or PixWorld first) beats the trained LoRA on hidden-area DreamSim, LPIPS and agreement between views at medium and large moves, ship that one without training. The money that is left goes into a fine-tune of NeoVerse. If untrained klein is as good as the trained LoRA, ship klein without the LoRA.

## 7. Risks and open questions

1. **Depth decides the result at large moves.** Panode drops from LPIPS 0.128 with true depth to 0.215 with predicted depth. Our own numbers say the same: with exact depth the visible part is 0.5 px off, with ours 6.2 px (measured). A LoRA does not fix a wall in the wrong place.
2. **Klein is only proven on near tasks.** The room LoRA has no second view. RobotDLSS works at 448 x 256 px with a large extra network. All proof for splat holes uses larger image models. If untrained klein is already good, the LoRA gain may be small. Then the kill rule stops us early.
3. **Distilled model.** If our LoRA only works on the base model, two minutes and 0.10 USD are not enough for six anchors.
4. **Anchors may disagree.** Each view invents its own details. Filling in sequence helps, but thin parts can still turn soft. The direct splat models do not have this problem.
5. **Large orbits around one near object** will fail, as for all warp methods. Limit the camera range there, or use the optional object step in section 5 (TripoSplat, MIT card, or Idol, Apache-2.0 card). WarpHammer warns that such a step is less reliable for "cluttered scenes, thin structures, or transparent materials". TripoSplat and Idol both load DINOv3, which has its own Meta licence. We only read its first part.
6. **Rooms and people are rare in the allowed training data.** Rooms come only from synthetic scenes. People come only from single photos.
7. **Image shift.** Edit models can move or recolour the known area by a few pixels. Measure the shift on known pixels and reject a view above one pixel. The call of the fill and repair model does this (built).
8. **Focal length** is a guess without EXIF, and a bad one for very wide photos (32 to 81% too long). An error of 10% bends a side view by 1 to 2 px. What a larger error does is not measured.
9. **Training time** is estimated from two public runs with other settings. The first 50 steps decide.
10. **Plan B is only cheap in its fast mode.** The good camera score of NeoVerse was most likely measured with 50 steps (inferred). Stage A shows if the 4-step mode keeps it. Its public training config also uses small camera shifts only, so watch the large holes in stage B.
11. **Licence questions of the rivals.** Three weights pages need one short question to their authors: FlashWorld (repo Apache-2.0, card non-commercial), PixWorld (no licence shown) and InSpatio-World 1.5 (no licence shown). We contacted nobody. NeoVerse weights are Apache-2.0, but its generator was trained on SpatialVID (card "cc-by-nc-sa-4.0") and one million web videos. Its reconstructor comes from HunyuanWorld-Mirror, whose licence "DOES NOT APPLY IN THE EUROPEAN UNION, UNITED KINGDOM AND SOUTH KOREA", so we must not ship that part. The code folder for it (`auxiliary_models/worldmirror`) has no licence file of its own, so leave out the weights and the folder. UniView, InSpatio-World, PixWorld and FlashWorld were trained on sets that are not on our list.
12. **Memory not published:** Cosmos3-Edge, PixWorld and InSpatio-World 1.5. Watch it in stage A.
13. The 38-pair result of the splat-repair LoRA has wide error bars (95% interval -0.11 to +2.98 dB against the SHARP render). It is a hint, not proof.
14. **Some pixels that count as known are wrong.** After our rule 1.7% of them are in truth covered by something nearer, in one harbour view 19%. The image model keeps them, because it must not change what is known. Most of these things lie outside the photo, so nothing in the photo can tell.

## 8. Sources

All read on 2026-12-24.

**Depth:** [Depth Anything 3 README](https://github.com/ByteDance-Seed/Depth-Anything-3), [paper](https://arxiv.org/abs/2511.10647), [DA3METRIC-LARGE](https://huggingface.co/depth-anything/DA3METRIC-LARGE), [DA3MONO-LARGE](https://huggingface.co/depth-anything/DA3MONO-LARGE), [DA3-BASE](https://huggingface.co/depth-anything/DA3-BASE), [DA3-LARGE-1.1](https://huggingface.co/depth-anything/DA3-LARGE-1.1), [DA3-GIANT-1.1](https://huggingface.co/depth-anything/DA3-GIANT-1.1)

**Image model and LoRA training:** [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), [klein base 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B), [vendor LoRA guide](https://huggingface.co/blog/black-forest-labs/flux-2-klein-lora), [vendor training docs](https://docs.bfl.ai/flux_2/flux2_klein_training), [ComfyUI docs with speed and memory](https://docs.comfy.org/tutorials/flux/flux-2-klein), [AWS timing](https://docs.aws.amazon.com/deadline-cloud/latest/developerguide/flux2-klein-lora.html), [ai-toolkit](https://github.com/ostris/ai-toolkit) with issues [652](https://github.com/ostris/ai-toolkit/issues/652), [656](https://github.com/ostris/ai-toolkit/issues/656), [667](https://github.com/ostris/ai-toolkit/issues/667), [700](https://github.com/ostris/ai-toolkit/issues/700) and [pull request 1101](https://github.com/ostris/ai-toolkit/pull/1101), [diffusers pull request 13030](https://github.com/huggingface/diffusers/pull/13030), [diffusers FLUX.2 LoRA guide](https://github.com/huggingface/diffusers/blob/main/examples/dreambooth/README_flux2.md), [outpaint LoRA](https://huggingface.co/fal/flux-2-klein-4B-outpaint-lora), [360 outpaint LoRA](https://huggingface.co/nomadoor/flux-2-klein-4B-360-erp-outpaint-lora), [splat-repair LoRA](https://github.com/aaljman/splat-repair-lora), [Qwen-Image-Edit-2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509), [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511), [SenseNova-U1.6](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT), [Boogu-Image-0.1-Edit](https://huggingface.co/Boogu/Boogu-Image-0.1-Edit), [FLUX 3 Image Klein](https://bfl.ai/blog/flux-3-image-klein) and [its licence, public copy](https://huggingface.co/unsloth/flux-3-image-klein/raw/main/LICENSE.md)

**Splat tools:** [gsplat](https://github.com/nerfstudio-project/gsplat), [splat-repair editor](https://github.com/NicolasDrum/splat-repair), [Harmonizer card](https://huggingface.co/nvidia/Harmonizer), [Harmonizer code](https://github.com/NVIDIA/harmonizer)

**Video and view models**

- NeoVerse: [code](https://github.com/IamCreateAI/NeoVerse), [licence](https://github.com/IamCreateAI/NeoVerse/blob/main/LICENSE.txt), [pipeline file](https://github.com/IamCreateAI/NeoVerse/blob/main/diffsynth/pipelines/wan_video_neoverse.py), [model_config.py](https://github.com/IamCreateAI/NeoVerse/blob/main/diffsynth/configs/model_config.py), [train.py](https://github.com/IamCreateAI/NeoVerse/blob/main/train.py), [training config](https://github.com/IamCreateAI/NeoVerse/blob/main/training/configs/train.yaml), [weights](https://huggingface.co/Yuppie1204/NeoVerse), issues [7](https://github.com/IamCreateAI/NeoVerse/issues/7), [17](https://github.com/IamCreateAI/NeoVerse/issues/17), [21](https://github.com/IamCreateAI/NeoVerse/issues/21), [29](https://github.com/IamCreateAI/NeoVerse/issues/29), [HunyuanWorld-Mirror](https://huggingface.co/tencent/HunyuanWorld-Mirror) and [its licence](https://huggingface.co/tencent/HunyuanWorld-Mirror/blob/main/License.txt), [SpatialVID](https://huggingface.co/datasets/SpatialVID/SpatialVID), [Lightx2v adapter](https://huggingface.co/lightx2v/Wan2.1-T2V-14B-StepDistill-CfgDistill-Lightx2v)
- UniView: [code](https://github.com/PKU-YuanGroup/UniView), [weights](https://huggingface.co/Drexubery/UniView), [issue 6](https://github.com/PKU-YuanGroup/UniView/issues/6), [CausVid](https://huggingface.co/tianweiy/CausVid), [Wan2.1-VACE-14B](https://huggingface.co/Wan-AI/Wan2.1-VACE-14B)
- Uni3C: [code](https://github.com/alibaba-damo-academy/Uni3C), [weights](https://huggingface.co/ewrfcas/Uni3C)
- InSpatio-World 1.0: [code](https://github.com/inspatio/inspatio-world), [weights](https://huggingface.co/inspatio/world), issues [1](https://github.com/inspatio/inspatio-world/issues/1), [6](https://github.com/inspatio/inspatio-world/issues/6), [15](https://github.com/inspatio/inspatio-world/issues/15). Version 1.5: [code](https://github.com/inspatio/inspatio-world-v1.5), [page](https://inspatio.github.io/inspatio-world-1.5/), [weights](https://huggingface.co/inspatio/world-1.5)
- InSpatio-WorldFM: [code](https://github.com/inspatio/worldfm), [weights](https://huggingface.co/inspatio/worldfm), [PixArt-Sigma](https://huggingface.co/PixArt-alpha/PixArt-Sigma-XL-2-512-MS)
- Cosmos 3: [Edge](https://huggingface.co/nvidia/Cosmos3-Edge), [Nano](https://huggingface.co/nvidia/Cosmos3-Nano), [OpenMDW-1.1](https://openmdw.ai/license/1-1/), [cosmos-framework](https://github.com/nvidia/cosmos-framework), [usage files](https://github.com/NVIDIA/cosmos/tree/main/skills)
- PPMem: [code](https://github.com/robbyant-research/PPMem), [weights](https://huggingface.co/Robbyant-Research/PPMem)
- GEN3C: [weights](https://huggingface.co/nvidia/GEN3C-Cosmos-7B), [code](https://github.com/nv-tlabs/GEN3C)
- GLD: [code](https://github.com/cvlab-kaist/GLD), [weights](https://huggingface.co/SeonghuJeon/GLD), [issue 9](https://github.com/cvlab-kaist/GLD/issues/9)
- SANA-WM: [code](https://github.com/NVlabs/Sana), [usage notes](https://github.com/NVlabs/Sana/blob/main/docs/sana_wm.md), [weights](https://huggingface.co/Efficient-Large-Model/SANA-WM_bidirectional), [LTX-2 licence](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2)
- RobotDLSS: [page](https://allenai.github.io/RobotDLSS), [code](https://github.com/allenai/RobotDLSS), [weights](https://huggingface.co/allenai/RobotDLSS)
- Yardsticks, licence only: [SEVA](https://github.com/Stability-AI/stable-virtual-camera/blob/main/LICENSE), [TrajectoryCrafter](https://huggingface.co/TrajectoryCrafter/TrajectoryCrafter/blob/main/LICENSE_MODEL), [LagerNVS](https://huggingface.co/facebook/lagernvs_general_512), [HY-World 1.5](https://github.com/Tencent-Hunyuan/HY-WorldPlay/blob/main/License.txt), [OmniRoam](https://huggingface.co/Yuheng02/OmniRoam)
- Others: [Lyra 2.0](https://huggingface.co/nvidia/Lyra-2.0), [Wan2.2-Fun-5B-Control-Camera](https://huggingface.co/alibaba-pai/Wan2.2-Fun-5B-Control-Camera), [WorldForge](https://github.com/Westlake-AGI-Lab/WorldForge), [LongCat-Video](https://huggingface.co/meituan-longcat/LongCat-Video), [Warp-as-History](https://github.com/yyfz/Warp-as-History), [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)

**Direct splat and feed-forward models**

- PixWorld: [code](https://github.com/SensenGao/PixWorld), [weights](https://www.modelscope.cn/models/SensenGao/PixWorld), [page](https://sensengao.github.io/PixWorld), issues [6](https://github.com/SensenGao/PixWorld/issues/6), [8](https://github.com/SensenGao/PixWorld/issues/8), [10](https://github.com/SensenGao/PixWorld/issues/10), [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)
- FlashWorld: [code](https://github.com/imlixinyang/FlashWorld), [weights](https://huggingface.co/imlixinyang/FlashWorld), [issue 25](https://github.com/imlixinyang/FlashWorld/issues/25)
- DiffusionGS: [code](https://github.com/caiyuanhao1998/Open-DiffusionGS), [weights](https://huggingface.co/CaiYuanhao/DiffusionGS)
- PRISM: [code](https://github.com/microjie372/PRISM), [weights](https://huggingface.co/microjet378/PRISM)
- QuerySplat: [code](https://github.com/inspatio/QuerySplat), [weights](https://huggingface.co/inspatio/querysplat)
- SHARP: [code](https://github.com/apple/ml-sharp), [weights](https://huggingface.co/apple/Sharp)
- OVIE: [code](https://github.com/kyutai-labs/ovie), [weights](https://huggingface.co/kyutai/ovie-512), [issue 4](https://github.com/kyutai-labs/ovie/issues/4)
- Matrix-3D: [code](https://github.com/SkyworkAI/Matrix-3D), [weights](https://huggingface.co/Skywork/Matrix-3D), [FLUX.1-Fill-dev](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev)
- Others: [Gen3R](https://huggingface.co/JaceyH919/Gen3R), [GenRec](https://github.com/atcelen/GenRec), [Idol](https://huggingface.co/speridlabs/idol), [TripoSplat](https://huggingface.co/VAST-AI/TripoSplat), [Asset Harvester](https://huggingface.co/nvidia/asset-harvester), [SAM 3D Objects](https://huggingface.co/facebook/sam-3d-objects) and [its licence](https://github.com/facebookresearch/sam-3d-objects/blob/main/LICENSE), [WarpHammer page](https://pihash2k.github.io/extreme_nvs/)

**Benchmarks and test data:** [GSExplorer page](https://3dagentworld.github.io/GSExplorer), [WorldScore leaderboard](https://huggingface.co/spaces/Howieeeee/WorldScore_Leaderboard), [Eyeful Tower](https://github.com/facebookresearch/EyefulTower), [Mip-NeRF 360](https://jonbarron.info/mipnerf360), [Zip-NeRF](https://jonbarron.info/zipnerf)

**Papers, results or full text read:** [2612.28675 Panode](https://arxiv.org/abs/2612.28675), [2612.14021 RobotDLSS](https://arxiv.org/abs/2612.14021), [2612.06207 ViewNeXt](https://arxiv.org/abs/2612.06207), [2611.33378 DreamTour](https://arxiv.org/abs/2611.33378), [2611.28792 ArgsWorld](https://arxiv.org/abs/2611.28792), [2611.01543 GSExplorer](https://arxiv.org/abs/2611.01543), [2610.34597 room LoRA](https://arxiv.org/abs/2610.34597), [2610.31640 WorldForge V2](https://arxiv.org/abs/2610.31640), [2610.23795 PPMem](https://arxiv.org/abs/2610.23795), [2609.30941 Spackle](https://arxiv.org/abs/2609.30941), [2609.17450 ORCA](https://arxiv.org/abs/2609.17450), [2608.17832 GenRec](https://arxiv.org/abs/2608.17832), [2608.04701 UniView](https://arxiv.org/abs/2608.04701), [2608.02437 InfiniSplat](https://arxiv.org/abs/2608.02437), [2608.01186 QuerySplat](https://arxiv.org/abs/2608.01186), [2607.12000 MetaView](https://arxiv.org/abs/2607.12000), [2607.05373 PixWorld](https://arxiv.org/abs/2607.05373), [2607.01962 NeoMap](https://arxiv.org/abs/2607.01962), [2606.31258 WarpHammer](https://arxiv.org/abs/2606.31258), [2606.25430 PRISM](https://arxiv.org/abs/2606.25430), [2606.02800 Cosmos 3](https://arxiv.org/abs/2606.02800), [2605.15182 Warp-as-History](https://arxiv.org/abs/2605.15182), [2605.15178 SANA-WM](https://arxiv.org/abs/2605.15178), [2604.14268 HY-World 2.0](https://arxiv.org/abs/2604.14268), [2604.13036 Lyra 2.0](https://arxiv.org/abs/2604.13036), [2604.07209 InSpatio-World](https://arxiv.org/abs/2604.07209), [2603.23488 OVIE](https://arxiv.org/abs/2603.23488), [2603.22275 GLD](https://arxiv.org/abs/2603.22275), [2603.11911 InSpatio-WorldFM](https://arxiv.org/abs/2603.11911), [2601.04090 Gen3R](https://arxiv.org/abs/2601.04090), [2601.00393 NeoVerse](https://arxiv.org/abs/2601.00393), [2512.10685 SHARP](https://arxiv.org/abs/2512.10685), [2510.22200 LongCat-Video](https://arxiv.org/abs/2510.22200), [2510.13678 FlashWorld](https://arxiv.org/abs/2510.13678), [2411.14384 DiffusionGS](https://arxiv.org/abs/2411.14384)

**Papers, abstract or first pages only:** [2612.35454 Martel](https://arxiv.org/abs/2612.35454), [2612.16406 WorldWithin](https://arxiv.org/abs/2612.16406), [2611.35287](https://arxiv.org/abs/2611.35287), [2611.34810 WorldExpand](https://arxiv.org/abs/2611.34810), [2610.40495 LucidLyra](https://arxiv.org/abs/2610.40495), [2609.08449 GSComplete](https://arxiv.org/abs/2609.08449), [2605.11424 VidSplat](https://arxiv.org/abs/2605.11424), [2604.20155 GSCompleter](https://arxiv.org/abs/2604.20155), [2512.25073 GaMO](https://arxiv.org/abs/2512.25073), [2506.05204 OGGSplat](https://arxiv.org/abs/2506.05204). Uni3C ([2504.14899](https://arxiv.org/abs/2504.14899)): repository and weights page only, its numbers come from the UniView and GSExplorer papers. Matrix-3D ([2508.08086](https://arxiv.org/abs/2508.08086)) and OmniRoam ([2603.30045](https://arxiv.org/abs/2603.30045)): titles only, their numbers come from the Panode paper.
