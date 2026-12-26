# Gaussian splatting compressor

One finished 3DGS file in. A much smaller file at several quality settings out, which opens in a web browser.

Status: research of 2026-12-24, first runs of 2026-12-24 and 2026-12-26. The chain of sections 5.1 to 5.3 is built and measured, without the network. The network of sections 5.4 to 5.7 is not built. The code is in [models/compressor](../models/compressor/README.md).

How to read: names link to their source, and section 8 lists every link. Triples are PSNR / SSIM / LPIPS, PSNR in dB. M360 is Mip-NeRF 360. "Kept" is the share of splats that stays. "(measured)" marks what we ran ourselves, and [section 5.9](#59-first-runs) holds those runs. "Inference" marks our own conclusion, "estimate" our own number. The rest was read in the source.

## 1. Decision

1. **Build on** the standard SOG file (v3 by default, v2 for older viewers, SPZ v4 as an option) and on our own GPU simplifier made with [gsplat] (Apache-2.0): virtual cameras from the picker of [splat_to_dataset.md](splat_to_dataset.md), merging in pairs by what these cameras see, and a short refinement against renders of the input splat. The first plan scored each splat as [VanishGS] does and merged the rest. Merging in pairs is better (5.9).
2. **Train** one small, separate network with 0.72M weights. It sits only in the encoder and corrects each merged splat. Floater flags and a fast importance score may come from the shared trunk of [splat_reader.md](splat_reader.md), but nothing depends on it. No neural decoder, no learned entropy model.
3. **Why:** fewer splats give most of the gain, the codec gives little (86% against 14% of the removed bytes in one measured chain, [REPRODUCTION.md]). Every stronger learned codec needs photos or cameras, forbids commercial use or has no code. A standard file opens in viewers that exist today.

### What the first runs showed

Measured on four outdoor scenes at equal bytes, with cameras that the chain never got, drawn as the web viewer draws. The tables are in [5.9](#59-first-runs).

1. **Without a network the chain beats the best public tool,** by 2.1, 1.9 and 1.9 dB at 1M, 500k and 250k splats, as the mean of the four scenes and against renders of the input. The fast mode is 0.8 dB ahead at 500k. So kill rule 1 is passed on these scenes.
2. **It loses on one of the four,** by 0.8 dB at 500k. The loss sits in two views of one brick wall that our cameras hardly see. The merged wall gets holes.
3. **The weak step is where our cameras stand.** With the real cameras of the scene instead of our own the chain gains another 2.2 dB on one scene. On a second one, judged beside the walk of its real cameras, those lose 4 dB.
4. **Against the real photos all files are about equal,** 17.7 to 18.0 dB at 500k, because the input itself reaches only 18.4 dB. So the clear win of section 6 is not shown yet.
5. **Two planned steps are out.** The rounding of the file inside the correction brought 0.01 dB, a palette that moves with the correction 0.03 dB.

## 2. Candidates

| Method | Date | Link | Key numbers | Code and weights | Licence | GPU memory and time |
|---|---|---|---|---|---|---|
| **splat-transform** with `--filter-floaters`, `--decimate-adaptive` and SOG v3. The bar to beat | 3.13.1, 2026-12-02 | [splat-transform] | 13 scenes, older SOG: 26.51 dB at 46.94 MB, input 26.83 at 722 MB ([PLEDGE]). The full chain has no published benchmark, ours is in 5.9 | Code yes, no weights needed | MIT: "Permission is hereby granted, free of charge, to any person" | Apple M4: 1.86M splats with SH 3 to SOG in 15 to 16 s. 35M splats to 50% in 4 min 8 s with 4.7 GB |
| **SPZ v4** | library 3.0.0, May 2026 | [SPZ] | Same 13 scenes, older SPZ: 26.25 dB at 67.41 MB. v4 rounds the same way and is about 2.5% smaller | Code yes, no weights needed | "MIT License Copyright (c) 2024 Niantic Labs" | CPU: 34M splats in 1 min 8 s |
| **KISS-GS** with the SOG-XT format, and its clean copy KissGsVanilla | 2026-08-27, code 2026-12-07 | [KISS-GS], [ffsplat], [KissGsVanilla] | M360: 27.75 dB at 7.17 MB, but with photos. Only the SOG-XT step works on the file alone | Code yes, no weights needed | ffsplat: Clear BSD, "permitted (subject to the limitations in the disclaimer below)". We do not use its code. KissGsVanilla: "Apache License 2.0" | A100, Bicycle, 512k splats: format 34 s, fine-tuning 441 s |
| **SplatTok** | v2, Nov 2026 | [SplatTok] | M360, no photos but with cameras: 27.21 dB at 6.99 MB, 27.35 at 9.93 MB. Input 27.49 at 749 MB | None: "Code (coming soon)" | Paper CC BY-NC-SA 4.0. Trained on DL3DV, not allowed for us | GH200: about 196 s for 1M splats, about 30 GB for 4M |
| **FCGS** and its successor LocoMoco | last push 2025-11-09, LocoMoco Dec 2025 | [FCGS], [LocoMoco] | M360: 27.05 dB at 36.24 MB, 27.39 at 64.05 MB ([SplatTok]). LocoMoco: 9.39% fewer bytes | FCGS yes, LocoMoco not found | FCGS: "Commercial use of this software is prohibited without explicit written permission." | 41.8 and 44.9 GB peak, 11 to 16 s each way |
| **CVT-GS** (learned merging) | 2026-09-08 | [CVT-GS] | M360, 10% kept, file only: 23.45/.665/.366 in 13.7 s. Input 27.43/.813/.221 | Not found | No code licence. Trained on LLFF, ShapeNet, ScanNet, not allowed for us | RTX 4090, memory not given |
| **VanishGS** (the score of our first plan) | 2026-12-18 | [VanishGS], [VanishGS code] | M360, 10% kept, needs cameras but no photos: 21.33/.642/.371. After 5,000 steps on photos 26.81/.776/.286 | Code yes, no weights needed | Inria licence: "for research and/or evaluation purposes only" | 27 s per scene, GPU not named |
| **SplatQ**, picture-free mode (evidence for our refinement) | v2, 2026-11-19 | [SplatQ] | M360, 10% kept, refined only on renders of the input: 26.69/.787/.272. With photos 27.07/.793/.255. Input 27.47/.812/.222 | Not found | Paper CC BY 4.0 | RTX 5090: 1,005 s plus 846 s for the selection, about 10 GB |

### 2.1 What is reached today

Inputs differ a little from paper to paper, so compare only inside one source.

| Needs | Method | MB | PSNR/SSIM/LPIPS | Read in |
|---|---|---|---|---|
| **File alone**, 13 scenes | Input | 722 | 26.83/.825/.259 | [PLEDGE] |
| | SOG, older version | 46.94 | 26.51/.816/.276 | PLEDGE |
| | SPZ, older version | 67.41 | 26.25/.813/.280 | PLEDGE |
| **File alone**, M360 | Input | 749 | 27.49/.813/.223 | [SplatTok] |
| | FCGS low, high | 36.24, 64.05 | 27.05/.798/.237, 27.39/.805/.226 | SplatTok |
| | GSICO, code only promised | 27.6 | 26.70/.798/.232 | [OGC] |
| **File and original cameras**, M360 | SplatTok low, high | 6.99, 9.93 | 27.21/.801/.237, 27.35/.805/.229 | SplatTok |
| | POTR | 26.0 | 27.08/.806/.226 | [POTR] |
| | OGC | 23.6 | 26.71/.796/.234 | OGC |
| **Photos, training per scene**, M360 | KISS-GS low, high | 7.17, 12.76 | 27.75/.809/.239, 27.94/.823/.208 | SplatTok, 3DGS-MCMC inputs |
| | COSA-GS | 4.20, 8.55 MiB | 27.61/.798/.263, 27.94/.812/.234 | [COSA-GS] |

### 2.2 What changed in SPZ v4 and SOG v3

**SPZ v4** ([SPZ], [SPZ blog]): one ZSTD stream per attribute instead of one gzip stream, SH degree 4, no limit of 10M points. "Old loaders cannot read SPZ 4 files." The rounding is the same as in v3. The vendor reports 1 min 8 s instead of 3 min 26 s for 34M splats, but no PSNR.

**SOG v3** ([SOG spec], [PR 370], [PR 383]). Numbers exist only in pull requests of the maintainer: PSNR against renders of the input, no SSIM, no LPIPS.

- Opacity is one byte with a square curve and may reach 1.5625. "On 13 trained Inria scenes it scores +1.9 dB over v2's linear byte, and +5.7 dB on a low-opacity object scan".
- The SH palette is sized by colour error: "At equal file size the new palette is better on every scene where that can be compared: +0.4 to +2.8 dB". The tool does so only with a graphics device. Without one it takes 65,536 entries for all our sizes and searches them on one thread, which needs hours for a real scene (5.9).

**Decimation** ([PR 296], [PR 302]). The adaptive mode is 9.6 to 11.6 dB above the uniform mode on one scene with 5.81M splats, and up to about 1 dB below it on two snow scenes. Values at 50, 25 and 10% are not published. Ours are in 5.9. `--filter-floaters` has no published numbers. It uses a voxel grid of 0.05 world units, so it depends on the scale of the scene (inference).

**Who reads SOG v3.** The file is a zip with lossless WebP images, so browsers have no problem. The viewer code decides. The PlayCanvas engine reads the final layout from 2.24.1 (2026-11-12), [supersplat-viewer] from 1.43.2. Spark reads it on the main branch since 2026-12-08 ([Spark PR 506]), but its last release 2.4.0 draws v3 wrongly ([Spark issue 520]). [Babylon.js] accepts v3 on the main branch. [LichtFeld Studio] writes v2. So we also write v2.

### 2.3 Can a browser decode a learned entropy model safely

Yes, if every step that touches the probabilities uses whole numbers. No paper we read shows a test in a browser or on WebGPU.

- **Integer network and tables:** [COSA-GS] trains with rounding in the loop, then runs 8-bit weights and activations, 32-bit sums, and tables for GELU and the Gaussian probabilities. All 45 M360 streams decoded identically on 3 GPU and CPU pairs. The streams are 1.5 to 12.7% larger at the same setting, with 0.01 to 0.16 dB more PSNR, so the two curves nearly overlap.
- **Tables only:** [SplatTok], [TSGL] and [3DGSComp] store fixed integer frequency tables. No network touches the entropy decoder. In SplatTok a neighbour context would save only 0.5%.
- **Image codecs:** SOG and SOG-XT use lossless WebP. Every browser decodes it to the same values.
- **Not solved:** [FCGS] and [LocoMoco] use float context models and do not discuss the problem.

### 2.4 Encoder only, or an own format

**For a standard file** (all from [REPRODUCTION.md]: one scene, Bicycle, one seed):

- "Pruning accounts for 86.23% of those removed bytes and the codec for 13.77%."
- 256k splats as SOG v2 with default settings: 5.77 MB at 24.30 dB. With a smaller palette, 100 levels, better quaternion forms and a sorted palette: 4.10 MB at 24.23 dB. That is 29% less, and still a normal SOG v2 file.
- SOG-XT, an own format, is only 11.6% smaller than that tuned file at equal quality.

**For an own format:** on M360, [SplatTok] needs 6.99 MB for 27.21 dB and FCGS 36.24 MB for 27.05 dB, a factor of 5. The price is a decoder network with 1.25M weights, about 6 days on 4 A100 cards, 9,101 DL3DV scenes, the original cameras and minutes of search per scene. A learned transform in the decoder without tuning per scene saved only 11.4% against plain HEVC ([CCT-GS], one scene).

So an own format pays only at the SplatTok level, far above our budget. SOG-XT saves too little to give up all existing viewers (inference).

### 2.5 Simplification without photos: what remains at 50, 25 and 10 percent

M360 means. The inputs score 27.35 to 27.49 dB. All columns except "file only" use the original cameras.

| Kept | Score, no refinement | File only | Score, then refined on photos | Score, then only renders of the input |
|---|---|---|---|---|
| 50% | 27.23/.810/.221 ([VanishGS]) | not found | 27.48/.816/.215 (VanishGS, 5,000 steps) | not found |
| 30% | 26.29/.785/.247 (VanishGS) | not found | 27.46/.814/.223 (VanishGS) | not found |
| 25% | No M360 mean. Room 32.56 to 29.48, bonsai 32.37 to 26.35, lego 36.85 to 22.96 dB ([Budgeted-GS]) | not found | not found | not found |
| 10% | 21.33/.642/.371 (VanishGS), 23.00/.715/.373 ([LMnOP]) | 21.97/.582/.432 ([NanoGS]), 23.45/.665/.366 ([CVT-GS]) | 26.81/.776/.286 (VanishGS), 27.01/.801/.304 (LMnOP) | 26.69/.787/.272 ([SplatQ]), 26.43/.784/.275 (EAGLES score, in SplatQ) |

- **At 50 and 30%** refinement on photos brings the loss to about zero. For refinement on renders nothing is published there.
- **At 10%** refinement on photos is worth 4 to 5.5 dB (VanishGS, LMnOP, and [GaussianPOP] with 22.55 to 26.97 dB, read in LMnOP). The choice of score matters less: VanishGS leads seven other scores by 1.4 to 6.0 dB before refinement and by 0.7 to 1.7 dB after it.
- **Renders instead of photos** cost 0.4 dB (SplatQ).
- **A learned merge** helps without refinement: CVT-GS falls from 23.45 to 21.47 dB without its network.
- **Rules that look only at the file** lose to rendered scores ([Camera-agnostic pruning], 10 and 20% removed). So we create cameras (inference).

## 3. Why the others lost

The links are in section 8.

For a finished splat:

- **VanishGS** (18 Dec 2026): best score at 30 to 70% kept. Its code is for research only. We wrote the score anew from the paper, and merging in pairs beat it (5.9).
- **NanoGS** (v3, 1 Sep 2026): classical merging, "Attribution-NonCommercial 4.0 International". So we do not run it.
- **LMnOP** (23 Nov 2026): best score at 10% kept, but 19.5 min per scene and no code link.
- **GaussianPOP:** 0.9 min per scene, but code "Coming Soon". The formula is public and simple.
- **AnyPrune:** learned, but trained on DL3DV, and says per-scene 3DGS "is yet to be explored".
- **POTR:** 27.08 dB at 26.0 MB, but needs cameras and has no code link.
- **OGC:** "free for research and other non-commercial use".
- **TSGL:** 26.74 dB at 29.32 MB, behind POTR, no code link, own decoder.
- **PLEDGE:** 26.56 dB at 46.56 MB, equal to older SOG, needs cameras, no code link.
- **FlexGaussian:** Inria licence, non-commercial. 26.78 dB at 38.42 MB.
- **MesonGS++:** needs cameras and minutes per scene. 27.20 dB from a 28.98 dB input. The repository says MIT, but files that it cannot run without carry the licence of Inria for research only. So we did not run it (5.9).
- **LightGaussian, EAGLES, RAP, REFINE:** 1.4 to 2.6 dB behind VanishGS at 10% kept, read there.
- **MPEG quantisation:** 28 to 48% fewer bytes than the MPEG anchor, but no browser opens it. We copy one lesson: weigh codebooks by importance.
- **AtlasLC:** objects only. **SH dictionary:** 3.95 times smaller, SOG reaches 15 times.
- **Morton order** in two phases: 1.3 to 3.2% fewer bytes than plain Morton order. A free extra.
- **3DGSComp:** a teaching codec without baselines, BSD 3-Clause.
- **Quaternion coding, GS-PQM:** a part for rotations and a quality metric, not compressors.

With photos or training per scene:

- **COSA-GS:** same Inria licence as VanishGS, over one hour per scene.
- **Completion-aware:** 27.76 dB at 7.28 MB, but about 98 min per scene.
- **RacerGS, RDCompGS, NRF-GS, CRP-GS, LinearMask-GS, TailorGS, HAC++, Smol-GS:** compression inside the training. The last two were read in SplatTok and OGC.
- **CCT-GS:** 22.7 of its 37.8 points of gain come from tuning per scene with views.
- **CleanGS:** removes floaters, but needs views and object masks.

With another input:

- **CodecSplat, FeCoSplat, ZipSplat, GenSplatCodec, MFGS, BudSplat:** start from images.
- **PhGS** (17 Sep 2026): learned pruning and refining, only for splats made from a single image.
- **ExGS (now called Zip-GS), NiFi:** need a diffusion model at view time.
- **InstantGS** (17 Dec 2026): trains from photos, M360 in 0.60 s at 27.32 dB on an RTX 5090. "Code is licensed under Apache-2.0", so it may become a fast engine for our refinement.

## 4. Search to beat the winner

All on 2026-12-24.

| Where | Query | Result |
|---|---|---|
| arXiv API | "Gaussian splatting" with pruning (60), training-free (40), simplification (19) | VanishGS, LMnOP, AnyPrune, SplatQ, CVT-GS. Only VanishGS has public code |
| arXiv, newest first | with compression, codec, post-training compression, floaters, virtual cameras pruning | No file-only codec newer than SplatTok. No compression paper creates its cameras from the splat alone |
| arXiv, newest first | with merging, level of detail, post-hoc, feed-forward compression, distillation pruning | MPEG quantisation, CleanGS, PhGS. None beats the plan for our input |
| Web | smaller than SOG v3, December 2026, SPZ, SOG, RAD, glTF | No public benchmark of SOG v3 |
| Web | learned splat decimation; reduce splat count, self-distillation, virtual cameras, open source | Only splat-transform, NanoGS and papers |
| GitHub | code of VanishGS, LMnOP, CVT-GS, SplatQ, POTR, TSGL, PLEDGE, LocoMoco, SplatTok | Only VanishGS, linked on its project page |

Result: nothing newer with code and a clean licence beats "simplify, refine on own renders, write SOG".

## 5. Plan for our own version

### 5.1 Input, output, settings

- **In:** PLY (standard and SuperSplat compressed), .splat, .ksplat, .sog or .spz with 50k to 5M splats and SH 0 to 3 (required). Run so far: PLY files with 0.25M to 2.5M splats and SH 3.
- **Out:** `.sog` v3, `.sog` v2 and `.spz` v4.
- **Settings:** Light (all splats, small palette), Web (1M splats, about 12 to 13 MB), Small (500k, about 6 MB), Tiny (250k, about 3 MB). Each has a floater switch. A splat takes 11.7 to 12.8 bytes as SOG v3 (measured, SH 3). The first estimate was 15 to 22.5 bytes, from [REPRODUCTION.md].

### 5.2 Steps at run time

Built and measured, except for the points under "Not built".

1. **Read** the file with splat-transform. Opacity above 1 becomes 1, because that is what the browser shows.
2. **Find floaters** with the rule of `--filter-floaters`, written anew for the CPU, because the tool needs a graphics device for it. It flags faint splats (opacity below about 0.1) that touch no solid cell of 0.05 units.
3. **Pick cameras** as in 5.3.
4. **Check the floaters** in 128 views. A flagged splat stays if the picture gets a hole without it: a pixel that was covered to at least 95% falls below 90%.
5. **Merge neighbours in pairs.** 256 views say how much of the pictures each splat fills. Then the cheapest pairs merge first. The price of a pair is the change of the picture: the squared difference of the two colour fields, seen from three sides, times what the views see of it. A splat disappears without a merge only where that changes the pictures less than any merge would. One that no view sees counts a tenth of a typical one, so it merges early but does not simply vanish. Counting it ten times more did not help (5.9). The new splat keeps the place, the spread and the light of both, counted by the rule of the web viewer, and its opacity stays at 1 or below. After each shrinking by 1.6 times the views look again.
6. **Palette** for the higher colour terms: one entry per 32 splats, found by k-means with the area in the views as weight. The base colour then takes over what the palette gets wrong in the directions from which the views see the splat.
7. **Correct** against renders of the input without its floaters: 1,000 steps with one view each. Position, size, turn, opacity and base colour move. Loss 0.8 L1 + 0.2 (1 - SSIM), random background, Adam, rates that fall to a tenth.
8. **Write.** Even steps for sizes and base colour, 34 steps for opacity, coarser codes for the place of large splats and the turn of round ones, the cheapest of 24 equal quaternion forms, Morton order, lossless WebP.
9. **Read back** with splat-transform. Every number comes from the file that was read back.

**Fast mode:** the same without step 7. It does use cameras, because merging without them loses 1.9 dB on one scene (5.9).

**What the first plan had and the runs threw out** (numbers in 5.9):

- **A score by removal damage, as in [VanishGS], then merging the rest into the best splats.** Merging in pairs is better, so there is no score per splat any more.
- **The rounding of the file inside the correction,** and **a palette that moves with it.** Each brought less than 0.1 dB and no bytes.

**Not built:** the scale unit of [splat_reader.md](splat_reader.md) (all sizes follow from the room of 5.3 instead), the flags of the trunk head, the ridge regression for the higher colour terms (step 6 does a simpler version of it), and our network (5.5).

### 5.3 Virtual cameras

The chain has a simple stand-in that keeps the two fixed rules below. It does not use the picker of [splat_to_dataset.md](splat_to_dataset.md) yet. The trace network joins after it has passed its own test.

| Setting | Value | Reason |
|---|---|---|
| Views | 768. Each round of merging sees 256 of them, each step of the correction one. 8 more only as a check | In the correction, 1,000 different views were worth 0.17 dB more than 256 (measured on `1SgX`) |
| Resolution, field of view | 800 x 800 px, 90 degrees | The size of the Wanderland photos. The plan had 1,024 px and 60 degrees |
| Room | The box around the middle 90% of the splats plus 10%, cut into 96 cells along its longest side | Single far splats cannot spoil it |
| Up | The shortest side of the room, and of its two directions the one with the smoother ground | Right on 4 of 4 scenes (measured) |
| Places | 256 random free places above the ground, low ones more often, and up to 64 rings of 8 cameras around random points on surfaces | Free places without this rule hung in the treetops |
| Never outside | A place counts only if the four level views from there are covered about as well as from the best places | Views from outside show the back of the scene |
| Direction | To a random point on a surface, 2 to 48 cells away, at most 44 degrees up or down | |

**Two fixed design rules**

1. Candidates are random free positions, plus rings around single objects. They are never placed along rays that start at the splats and end on a bounding volume. The trace network may only score them.
2. No region gets more cameras because it is detailed or shiny. The greedy choice (step 7 of the picker) therefore counts new pairs of surface cell and direction, with cells of equal size. It does not count splats, because a detailed region holds more of them. Shiny surfaces get no extra weight.

**What the rules cost, according to the papers.** Both tests train a new splat. For our job we measured only the picker as a whole: it loses 2.2 dB against the real cameras of one scene and wins 4.0 dB on another (5.9).

- **Cells instead of splats:** 0.47 dB (15.82 against 16.29, [ExploreGS], Table 2, extra views for Nerfbusters scenes). The paper blames cells in free space, and we count only surface cells.
- **No extra weight for shiny surfaces:** 0.5 to 0.9 dB in five of six tests, for example 28.59 against 29.47 dB. In the sixth it is 0.3 dB better ([Camera Splatting], Table 1, objects, 50 and 100 cameras).
- **No rays:** no quality number found. It needs more candidates, so more time (inference).

**The joint camera step** is left out at first, because its gain is not clear. With 50 cameras and no extra weight, [Camera Splatting] gets 26.49 dB on close, 28.59 on random and 31.25 on far views. Simple evenly spread cameras get 25.91, 28.61 and 32.29. Test 1 decides.

### 5.4 Own network or heads on the shared trunk

**Recommendation: the merge correction stays a small separate network. Floater flags and fast importance come from the trunk heads as a bonus, never as a need.**

- **Other output.** The trunk gives one answer per input splat. The merge needs one answer per group, and the groups change with every size setting. The trunk reads only the energy of the SH values, the merge must write all 45.
- **Proven form.** [CVT-GS] has this shape, with one set of weights for all scenes and ratios. Its network adds 2 dB (see 2.5).
- **Speed.** 5M members in 1M groups need about 1.3 trillion multiply-adds, under 1 s on an L4 (estimate). The trunk needs its own pass: 0.3 s per 1M splats on an RTX 4090, and about 4M splats fill 24 GB (estimates of [splat_reader.md](splat_reader.md)).
- **No trunk features as input.** Otherwise each new trunk forces a new training here.

**If the trunk fails its kill rule,** we lose only the learned flags and the learned importance of the fast mode. The main settings merge by what the views see, and nothing is trained again. **Fallback:** our floater rule plus the check of step 4. In the fast mode a fast importance could take the place of the views inside the merging: from the network of about 2,100 weights that [splat_reader.md](splat_reader.md) trains as its baseline, or by the rule 0.3 z(opacity) + 0.7 z(volume) of [PointSplat] (MIT). **If our own network fails:** the merge of 5.2 stays as it is.

### 5.5 Network

| Part | Layers (estimate) | Weights |
|---|---|---|
| Member encoder, shared: 59 attributes relative to the group centre, 3 extra | 62-256-256-256 | 147,712 |
| Mean, maximum and opacity-weighted pooling, plus 64 values of the classical merge | 832-512-256-59 | 572,987 |
| Sum | | 720,699, about 2.9 MB as float32 |

The last layer starts at zero, so the untrained network equals the classical merge. The sizes are our estimate, because CVT-GS gives none.

### 5.6 Training data and pairs

| Source | Licence | Use and amount (estimate) |
|---|---|---|
| [Wanderland], `3dgs.ply` | "This dataset is released under the **Apache 2.0 License**" | Outdoor scenes: 60 of the 100 training scenes of [splat_reader.md](splat_reader.md), about 29 GB at 487 MB each |
| [uCO3D], splats | CC BY 4.0 | Objects: the 300 pilot objects of [splat_reader.md](splat_reader.md) from 50 super-categories, about 2.2 GB |
| [SplatPipe], finished splats | CC BY 4.0, credit "Sablesync / Splatpipe" | Phone captures: the 11 training captures of [splat_reader.md](splat_reader.md), SH degree 1 only |
| Own fits of [splat_reader.md](splat_reader.md) | CC BY 4.0 | 40 BlendedMVS and 20 TartanAir V2 scenes, once they exist. Paid there |

**Pair.** Take one full splat without its flagged floaters. Pick a kept share between 10 and 60% (estimate) and merge. Render a 512 px crop (estimate) of the merged and of the full splat from the real cameras of the data set. The full splat is the target.

**uCO3D is good for merging, not for an entropy or attribute model.** Its splats are stored in the PNG format of gsplat 1.3.0 ([gsplat PNG code]): 16 bits for positions, 8 bits for sizes, rotation, opacity and base colour, a palette for the rest. A model would learn the rounding steps and the repeated palette entries, not the real spread of values (inference). For merging, the stored splat is its own reference, so the rounding does no harm. An entropy model would need raw float files: Wanderland and the own fits. This plan has none.

### 5.7 Training

- **Loss:** 0.8 L1 + 0.2 (1 - SSIM) + 0.2 gradient loss, as in [CVT-GS], plus a small penalty on the size of the correction.
- **Steps:** 30,000, as in CVT-GS. One scene per step, four crops, mixed precision, AdamW from 3e-4 to 1e-5 (estimates).
- **Frozen:** the input splat, the renderer and the file formats. We load no foreign weights.

### 5.8 GPU, time, cost

- **Card:** A10 with 24 GB for training, L4 with 24 GB for use ([Modal prices]: 0.99 and 0.74 USD per hour).
- **Memory (measured, scenes of 2.0M splats):** at most 3.5 GiB on the card and 6.3 GiB in the container. The first estimate was 12 GB. [SplatQ] reports about 10 GB.
- **Time per scene on an L4 (measured, 1.8M to 2.5M splats):** 58 to 67 s and 0.015 to 0.020 USD with 500 correction steps, 36 to 53 s and 0.011 to 0.016 USD in the fast mode. Reading the file and finding the floaters takes 12 to 23 s more. The first estimate was 3 to 4 min and 0.04 USD.

| Job (all numbers are estimates) | GPU | Hours | USD |
|---|---|---|---|
| Test 1: 3 scenes x (4 camera sets x 1.5 min + joint step 3 min + 4 sets x 2 sizes x 2 min) | L4 | 1.25 | 0.93 |
| Baselines: 27 runs x 1.5 min | L4 | 0.7 | 0.50 |
| Unpack the data, build the groups | A10 | 0.5 | 0.50 |
| Training: 30,000 steps x 0.24 s, hard stop | A10 | 2.0 | 1.98 |
| Final test: 9 M360 scenes x 1.5 min + 36 runs x 2 min | L4 | 1.4 | 1.05 |
| Other held-out data, fast mode: 38 scenes x 1 min | L4 | 0.6 | 0.47 |
| **Sum** | | **6.5** | **5.4** |

The table is older than the first runs. Those took 2.24 USD by the run log and 1.99 USD by the bill, and one run of the chain takes about 1.3 min on an L4. The limit for this model is 8 USD ([PLAN.md](../PLAN.md)). Not counted: the nine M360 input splats. gsplat needs 35 min 49 s per scene on a TITAN RTX ([gsplat speed table]). That is about 5.4 h or 5.3 USD on an A10 (estimate), once for all splat notes.

### 5.9 First runs

Measured on 2026-12-24, the last test on `1sGq` on 2026-12-26. One run per row. Only `10T6` ran a second time, on 2026-12-26: ours moved by 0.03, 0.00 and 0.07 dB at 1M, 500k and 250k, the fast mode by 0.02, 0.02 and 0.17 dB. The commands are in the [model card](../models/compressor/README.md#repeat-the-tables).

#### How we compared

Four outdoor scenes of [Wanderland] (Apache-2.0), all with SH 3. We chose settings on them, so none of them may ever become a test scene. The 15 test scenes stayed closed.

| Scene | What it shows | Splats | Flagged as floaters | Good to know |
|---|---|---|---|---|
| `10T6pHE4lTzb8CxretC33lWF3PLiHGmod` | A park | 1,805,368 | 51,413 | The only one in our own list of training scenes. Its kept-out cameras are a stretch of their own at the end of the walk |
| `1160-uaebkLWzoBR7OBT-N-GgzY25LvBl` | A park with a scaffold | 2,492,991 | 20,567 | Its photos do not belong to their cameras: 23 of 25 fit another camera better. So its photos do not count here. The training scenes leave it out for the same reason |
| `1SgXNp5ImRjkyo83kXPT6lju6aJJ-79Em` | A path with hedges beside a building | 1,966,456 | 26,456 | The source tags it `bad_mask` |
| `1sGqN9LMZ4kiA3DQ-qN8XX5E1ZkxEFOGq` | A house with a dark brick wall | 2,043,991 | 32,287 | The source tags it `pose_scale`, so its metres may be wrong |

- **Views:** 8 real cameras per scene that no file was made with, 800 x 800 px.
- **Drawing:** the setting `web-viewer` of [shared/renderer.py](../shared/README.md) follows the web viewer and decides. `converter` is the second setting, because it draws opacity above 1 as splat-transform means it. Never put numbers of two settings next to each other.
- **splat-transform:** our floater rule, `--decimate-adaptive` to 1M, 500k and 250k splats, then SOG v3 with 16,384 palette entries.
- **Both sides start from the same splats:** our floater check puts back 0 of the flagged splats in each of the four scenes, so splat-transform gets exactly what our chain starts from. Run again from this start on 2026-12-26, its 500,000 thinned splats are byte for byte those of 2026-12-24, and its PSNR stays at 23.98, 22.58, 24.26 and 23.80 dB. The truth still holds all floaters, which costs splat-transform at most 0.01 dB and ours at most 0.07 dB.
- **Fast and ours:** the chain of 5.2 with cameras of our own, without and with 500 correction steps. The normal setting is 1,000 steps, so these rows are on the careful side.
- **Equal bytes:** each of our files has the size of the tool's file within 1.5%. One is outside: ours of `1160` at 1M is 2.1% larger.

#### Against the public tool

Mean of the four scenes, `web-viewer`, against renders of the input:

| Size | Way | Splats | MB | PSNR | SSIM | LPIPS alex | LPIPS vgg | Seconds | USD |
|---|---|---|---|---|---|---|---|---|---|
| | Input | 2,077,202 | 490.22 | | | | | | |
| 1M | splat-transform | 1,000,000 | 14.02 | 26.62 | 0.846 | 0.189 | 0.242 | 102 | 0.0071 |
| | Fast | 1,162,544 | 14.08 | 28.17 | 0.886 | 0.164 | 0.200 | 40 | 0.0115 |
| | Ours | 1,162,544 | 14.13 | **28.74** | 0.892 | 0.159 | 0.196 | 63 | 0.0181 |
| 500k | splat-transform | 500,000 | 7.40 | 23.65 | 0.759 | 0.295 | 0.329 | 123 | 0.0073 |
| | Fast | 617,204 | 7.39 | 24.48 | 0.803 | 0.282 | 0.299 | 46 | 0.0131 |
| | Ours | 617,204 | 7.42 | **25.54** | 0.825 | 0.275 | 0.285 | 62 | 0.0179 |
| 250k | splat-transform | 250,000 | 4.03 | 21.18 | 0.686 | 0.405 | 0.399 | 138 | 0.0075 |
| | Fast | 337,582 | 4.01 | 21.86 | 0.737 | 0.391 | 0.374 | 48 | 0.0137 |
| | Ours | 337,582 | 4.02 | **23.08** | 0.769 | 0.384 | 0.358 | 61 | 0.0175 |

splat-transform thins on 2 processor cores, everything else runs on an L4. Reading the file and finding the floaters is not counted, because every way needs it: 12 to 23 s.

PSNR of each scene, splat-transform / fast / ours:

| Scene | 1M | 500k | 250k | Ours minus splat-transform |
|---|---|---|---|---|
| `10T6` | 27.21 / 31.25 / 31.18 | 23.98 / 27.54 / 28.22 | 21.61 / 23.53 / 24.63 | +4.0, +4.2, +3.0 |
| `1160` | 24.80 / 26.35 / 27.63 | 22.58 / 23.71 / 24.96 | 20.79 / 22.25 / 23.34 | +2.8, +2.4, +2.6 |
| `1SgX` | 27.43 / 28.49 / 29.30 | 24.26 / 24.69 / 25.96 | 21.48 / 22.20 / 23.60 | +1.9, +1.7, +2.1 |
| `1sGq` | 27.05 / 26.60 / 26.88 | 23.80 / 21.96 / 23.02 | 20.82 / 19.47 / 20.77 | **-0.2, -0.8, -0.1** |

Against the real photos, mean of the three scenes without `1160`, `web-viewer`, PSNR / SSIM / LPIPS alex / LPIPS vgg. The input itself reaches 18.36/.553/.438/.427.

| Size | splat-transform | Fast | Ours |
|---|---|---|---|
| 1M | 18.20/.545/.508/.475 | 18.15/.546/.504/.464 | 18.22/.551/.502/.462 |
| 500k | 18.04/.536/.566/.507 | 17.74/.540/.564/.498 | 18.00/.550/.561/.492 |
| 250k | 17.50/.519/.626/.540 | 17.14/.533/.623/.529 | 17.59/.546/.619/.520 |

`converter`, mean of the four scenes at 500k against renders: splat-transform 23.22/.739/.329/.349, ours 24.58/.799/.302/.305.

What we read from it:

1. **At equal bytes ours is 2.1, 1.9 and 1.9 dB better at 1M, 500k and 250k, the fast mode 1.5, 0.8 and 0.7 dB.** Kill rule 1 asks for 0.5 dB at 500k.
2. **The lead is not even.** It is 1.7 to 4.2 dB on three scenes. On `1sGq` ours loses.
3. **The photos cannot decide here.** The input itself is too far from them, so at each size the three means lie within 0.5 dB. The clear win of section 6 is counted on photos, so only the test scenes can show it.
4. **Drawn as splat-transform means its files,** ours still leads by 1.4 dB at 500k.
5. **The correction** costs 12 to 25 s and about half a cent. It brings 0.7 to 1.3 dB at 500k on every scene, and nothing on `10T6` at 1M.

#### What the pictures show

Looked at on both days by Claude Opus 5.6: all 8 views of every scene at 500k, whole and close up.

![One view of three scenes: the input, splat-transform, our fast mode and ours](compressor/typical_views.jpg)

*500k, `web-viewer`. For each scene the view whose gain is closest to the mean of the scene. Source: `ai4ce/wanderland`, Apache-2.0. `10T6` is left out, because tiny people sit in its park.*

![Four close-ups in the same order: a scaffold, branches against the sky, leaves on the ground, a pavement](compressor/close_up.jpg)

- **Thin things:** trunks, a fence, a lamp post and a white facade are sharper in ours and in the fast mode. All three keep the poles of the scaffold. One thin diagonal brace is crisper in the file of splat-transform.
- **Leaves against the sky** are smeared in all files. Ours keeps finer specks.
- **The ground near the camera is the weak spot of every file.** Joints and single leaves vanish. splat-transform turns them into dark blotches, bright hooks and white specks, our fast mode into streaks, ours into a calm blur.

#### Where it loses

![The brick wall of 1sGq: the input, splat-transform, our fast mode, ours, and ours with ten times the weight for unseen places](compressor/brick_wall.jpg)

The dark brick wall of `1sGq` gets holes. It looks like the fur of a leopard. PSNR at 500k, view by view:

| View | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| splat-transform | 25.27 | 25.23 | 23.46 | 23.43 | 21.31 | 25.76 | 22.95 | 23.00 |
| Ours | 19.61 | 21.07 | 22.73 | 23.12 | 21.30 | 30.64 | 22.48 | 23.18 |
| Difference | **-5.66** | **-4.16** | -0.73 | -0.31 | 0.00 | +4.88 | -0.47 | +0.18 |
| Share of the picture from splats that our cameras hardly saw | **54%** | **66%** | 39% | 9% | 8% | 31% | 5% | 9% |

"Hardly saw" means less than a tenth as well as the typical splat.

- **The loss sits in the two views of this wall** (measured). In the other six ours is 0.6 dB ahead on average, and view 5 alone brings that.
- **Our cameras hardly see the wall** (measured, last row). View 5 shows that this does not always hurt: gravel and a shrub have no closed surface that could tear.
- **More weight for unseen places is not the cure** (measured). Ten times the weight gave 23.05 instead of 23.02 dB, and the holes stay (last column of the picture). On `10T6` it cost 0.1 dB.
- **How a closed wall gets holes** (calculated, that it is the cause here is inference): a merged splat is a soft dot, and its opacity ends at 1. When every tile of a wall becomes one such dot, the dots hold back only 40% of the light in the middle of the edge between two tiles, and 18% in the corner between four. The correction can close such a gap only where a camera looks. splat-transform thins all surfaces alike, so its wall keeps more and smaller splats.

**So the weak step is where our cameras stand.** Two tests of about 0.03 USD each come first next time: this scene with its real cameras, and merged splats that grow instead of losing what does not fit under an opacity of 1.

#### Our own cameras against the real ones

The same chain, once with cameras of our own and once with the real cameras of the scene without the kept-out ones:

| Scene | Our cameras | Real cameras | Which run |
|---|---|---|---|
| `1SgX` | 25.96/.849/.269 | **28.17/.887/.186** | This chain, 617,814 splats, `web-viewer` |
| `10T6` | **26.41/.864/.259** | 22.39/.786/.368 | An early version, 500,000 splats, `classic` |

- **On `1SgX` ours lose 2.2 dB.** Its kept-out cameras lie inside the walk of the others. That is also so in `1160` and `1sGq`.
- **On `10T6` the real ones lose 4.0 dB.** The other cameras hardly see the stretch where its kept-out cameras are.
- So real cameras are the best guide along the same walk and a bad one beside it. The app gets a file without cameras, and a visitor can walk anywhere (inference).
- **What our cameras see** (32 pictures per scene looked at): on `1SgX` about half are useful views near eye height, the other half stand in or right beside leaves. On `1sGq` many look down from the height of the roof.

| Scene | Real cameras that stand where our rule allows a camera | How far our places are above the eyes of the person who filmed, median |
|---|---|---|
| `10T6` | 98% | 1.3 m |
| `1160` | 99% | 2.9 m |
| `1SgX` | 91% | 1.2 m |
| `1sGq` | **59%** | **4.6 m** |

#### One step changed at a time

`web-viewer`, against renders of the input. On `1SgX` the scene goes from 1.94M to 617,814 splats, without correction in the first three rows. On `10T6` it is a smaller test, from 250,000 to 100,000 splats with 3 views.

| Step | `1SgX` with it | Without it | Gain | Gain on `10T6` | Verdict |
|---|---|---|---|---|---|
| Remove by damage, as in [VanishGS], instead of by opacity times size | 18.01 | 12.70 | 5.3 dB | 6.3 dB | Out, because merging beats both |
| Merge in pairs instead of removing by damage | 24.69 | 18.01 | 6.7 dB | 3.5 dB | Stays |
| Let the views weigh the merging | 24.69 | 22.80 | 1.9 dB | 0.8 dB | Stays |
| 500 correction steps | 25.96 | 24.69 | 1.3 dB | 0.7 dB, from the main comparison | Stays |
| The rounding of the file inside the correction | 25.96 | 25.95 | 0.01 dB, 0.05% fewer bytes | Not run | Out |
| A palette that moves with the correction | 25.96 | 25.93 | 0.03 dB, same bytes | Not run | Out |
| 1,000 correction steps instead of 500 | 26.38 | 25.96 | 0.4 dB | Not run | The normal setting |

- The files of one test differ by at most 1.9% in bytes on `1SgX` and 3.8% on `10T6`. The largest ones are those with removal, so the test does not favour merging.
- The two rows with "Out" at the bottom need [an older state of the code](https://github.com/DGFX/models/commit/628d034b3b4a59df3d2b7b5b50cd0a82ca86b8e2), because these steps are no longer in the chain. Their second scene is missing, because the money for the first runs was used up.
- An early test on `10T6`, drawn with `classic`, had merging without views 0.15 dB ahead in PSNR (28.69 against 28.54), but behind in SSIM (.896 against .903) and LPIPS (.204 against .189).

Other settings we compared:

- **Merge and correct by the rule of the web viewer** instead of `classic`: 0.9 dB better in the web viewer with correction and 0.6 dB without it (`1SgX`).
- **More views:** 256 instead of 64 for the merging bring 0.7 dB, 1,000 different ones instead of 256 for the correction 0.17 dB (`1SgX`).
- **The base colour takes over the error of the palette:** 0.18 dB (`10T6`, `classic`).
- **Coarser codes** for the place of large splats and the turn of round ones: 10.6% fewer bytes for 0.11 dB (`10T6`, `classic`).

#### Seconds, memory and price

One scene of about 2M splats to the 500k size, 500 correction steps, 4 cores and 16 GiB:

| Step | T4 | L4 | A10 |
|---|---|---|---|
| Pick the cameras | 6.0 s | 4.8 s | 4.8 s |
| Check the floaters | 3.1 s | 2.4 s | 4.2 s |
| Draw the targets | in the correction | 5.2 s | in the correction |
| Merge | 32.3 s | 29.6 s | 24.6 s |
| Palette | 3.1 s | 3.1 s | 2.2 s |
| Correct | 29.1 s | 10.6 s | 23.8 s |
| Write SOG v3 | 4.5 s | 6.3 s | 2.8 s |
| **Sum** | **78 s, 0.0186 USD** | **62 s, 0.0182 USD** | **62 s, 0.0227 USD** |

The L4 column is the mean of `10T6`, `1160` and `1sGq`. The T4 and the A10 ran older versions on `1SgX` that drew every target again, and their correction is scaled to 500 steps.

- **Take the L4.** It costs the same as the T4 and is a quarter faster.
- **Memory:** at most 3.5 GiB on the card and 6.3 GiB in the container, for scenes of 2.0M splats. Every card fits.
- On top come 2 to 3.4 s for reading and 10 to 20 s for the floaters. Together with the writing the card waits about 20 s for the processor. Moving that away would save a fifth at best (calculated).

#### File formats

One splat of `10T6`, thinned by splat-transform to 250,000 splats, with SH 3 and opacity up to 1.56. Each format was written, read back and compared splat by splat. Errors are median / largest, and opacity counts as 1 at most. The last row is `web-viewer`, 8 views, against renders of the same splat before writing.

| | SPZ v4 | SOG v2 of [KissGsVanilla] | SOG v2 | SOG v3 |
|---|---|---|---|---|
| Written by | splat-transform, processor | KissGsVanilla, processor | splat-transform, palette on a T4 | splat-transform, palette on a T4 |
| Seconds | 3.3 | 165.9 | 9.7 | 23.8 |
| Bytes | 6,895,860 | 4,496,572 | 6,251,182 | 8,371,696 |
| Position, mm | 0.12 / 0.21 | 0.62 / 5.8 | 1.24 / 11.5 | 1.24 / 11.5 |
| Size, % | 2.6 / 15,720,390 | 0.86 / 445 | 1.16 / 55 | 1.16 / 55 |
| Turn, degrees | 0.09 / 0.24 | 0.82 / 1.97 | 0.34 / 0.93 | 0.62 / 1.20 |
| Opacity, % | 0.05 / 0.20 | 0.30 / 0.39 | 0.05 / 0.20 | 0.08 / 0.49 |
| Base colour, levels of 255 | 0.75 / 119.5 | 0.38 / 74.5 | 0.52 / 122.0 | 0.52 / 61.9 |
| Colour from the side, levels of 255 | 10.8 / 126.7 | 8.8 / 177.6 | 6.6 / 112.1 | 4.1 / 115.4 |
| What is cut off | Opacity above 1 | Opacity above 0.996 | Opacity above 1 | Nothing |
| Splats keep their order | Yes | No | No | No |
| PSNR/SSIM/LPIPS alex/vgg | 34.70/.984/.045/.049 | 33.39/.979/.051/.061 | 36.52/.987/.031/.038 | **39.21/.992/.018/.024** |

- **SOG v3 is the most exact and here the largest,** because splat-transform makes its palette as large as the colour error asks. The palette is what we can choose, so our files use one entry per 32 splats.
- The huge size error of SPZ belongs to splats that are nearly flat: SPZ has a smallest size (inference).
- `1SgX` with our chain at 500,000 splats: SOG v3 5.89 MB with 25.53 dB, SOG v2 6.17 MB with 25.54 dB, SPZ v4 10.25 MB with 25.03 dB (8 views of our own, 200 correction steps).

**MesonGS++ was not run.** Its repository says MIT, but files that it cannot run without carry the licence of Inria for research and evaluation only: its rasterizer, `simple_knn` and parts of `metrics` and `utils`. Its [paper](https://arxiv.org/abs/2604.26799) reports for Mip-NeRF 360, against photos and with the training cameras: 27.20/.824/.240 at 18.4 MB from an input of 28.98/.865/.193 at 641.7 MB (Table I), and as the mean of nine scenes 27.06/.803/.277 at 65.4 MB down to 26.85/.797/.286 at 36.2 MB (Table VII). None of this can be compared with our numbers.

#### splat-transform at full strength

Modal gives us no graphics device, and splat-transform wants one for three things. We could replace all three.

**1. More than 2,097,152 splats.** One changed line, `BLOCK_SIZE = 1 << 21` to `1 << 23` in `dist/cli.mjs`, lifts the limit. Thinned to 500,000 splats on 4 cores with 12 GiB:

| Case | Splats | Unchanged tool | Changed tool |
|---|---|---|---|
| Below the limit, `10T6` | 1,805,368 | 124.5 s, 1.97 GiB | 123.7 s, 1.97 GiB, the same file byte for byte |
| Above it, `1160` | 2,492,991 | Stops: "multi-block adaptive decimation requires WebGPU" | 224.2 s, 2.45 GiB |
| Two scenes joined | 3,000,000 | Not run | 246.3 s, 2.78 GiB |

The tool also looks at the memory of the machine. It wants about 2.05 GiB per 1M splats (calculated from its source), although it uses half of that. `1160` stops with 4 GiB and works with 6 GiB.

**2. The floater filter.** `floaters.mjs` follows the same rule on the processor.

**3. The palette of SOG.** Without a graphics device the tool takes 65,536 entries for all our sizes and searches them on one thread. On one core, with full colour terms:

| Splats | Palette entries | Rounds | Seconds |
|---|---|---|---|
| 100,000 | 65,536 | 1 | 412 |
| 100,000 | 65,536 | 2 | 908 |
| 250,000 | 1,024 | 3 | 137 |
| 500,000 | 1,024 | 3 | 259 |
| 1,000,000 | 1,024 | 3 | 365 |
| 250,000 | 4,096 | 3 | 598 |

The tool does 10 rounds. So 250,000 splats need 2.9 to 3.4 hours, 500,000 need 5.7 to 6.9 and 1M needs 11.4 to 13.8 (calculated from the first two rows). **For a person who waits, about 30 s is fast enough (our judgment).** These are:

- SPZ: 3.3 s for 250,000 splats.
- splat-transform with its palette search on CUDA: 8.7 s for 250,000, 11.3 s for 500,000 and 13.8 s for 1M splats (16,384 entries, L4 with 2 cores).
- Our own writer, palette included: 4 to 9 s for 0.34M, 9 to 15 s for 0.62M and 13 to 17 s for 1.16M splats (L4).

Our image holds a copy of the tool whose palette search runs on CUDA. Everything else in it is unchanged. We could not compare it with the tool on a real graphics device. Why 16,384 entries: 65,536 make the 500k file 2.0 MB larger for 0.3 dB, and more splats bring about three times as much for the same bytes (`10T6`, `classic`).

**Two other ways to a graphics device failed.** The software device of Mesa starts, but did not finish 250,000 splats in 240 s. The Vulkan driver of NVIDIA does not start, and Modal says that the GPU capability "graphics" is not enabled for our workspace.

## 6. Evaluation

**Test 1, before any training: virtual cameras against original cameras**

- Train the input splat on 7 of 8 photos. Run the same pipeline without the network, with the same number of kept splats, once per camera set. Every set has as many views as the original set (169 for Bicycle).
- **A:** original training cameras. **B:** our picker. **B+:** our picker with the joint camera step. **C:** random free positions. Later **D:** the picker with the trace network.
- Bicycle, Garden and Room, at 500k splats and at 10% kept. The other six scenes only for a close result (2.5 h, 1.85 USD more, estimate).
- Measure after merging and after refinement: PSNR, SSIM and LPIPS on the held-out photos, and against renders of the input from 32 views away from the photos. Report the gap closed, (B - C) / (A - C), as in `splat_to_dataset.md`.
- **Pass:** after refinement B is at most 0.3 dB below A. For scale: VanishGS loses 0.27 dB with 40% of its views.
- **Early result (5.9):** our stand-in picker loses 2.2 dB on `1SgX`, far more than the 0.3 dB of the pass mark. So the picker is the next thing to improve.
- **0.3 to 1 dB:** wait for the trace network. **More than 1 dB:** improve the places of the cameras first, then kill rule 1 decides. The refinement stays, because with our own cameras it brings 0.7 to 1.3 dB at 500k on all four scenes (5.9).
- The joint step comes back if B+ beats B by 0.2 dB.

**Metrics:** PSNR, SSIM, LPIPS (VGG) against held-out photos, and the same against renders of the input. Bytes of the file. BD-rate and BD-PSNR over four sizes. Time and peak memory. Extra views away from the photos show floaters and overfitting.

**Held-out data, never trained on:** 9 M360 scenes, at three sizes with the network and at 500k without it. In the fast mode only: 4 Eyeful Tower rooms (once their splats exist), and from the locked list of [splat_reader.md](splat_reader.md) 10 Wanderland scenes, 20 uCO3D objects and 4 SplatPipe captures.

**Render fairly.** The adaptive merge writes opacity above 1 (`opacity_linear` in PLY). Many renderers clamp it and make the baseline look worse. Judge with the setting `web-viewer` of [shared/renderer.py](../shared/README.md), because that is what people see, and it cuts opacity to 1. Give `converter` as a second column for files with opacity above 1. Never put numbers of two settings next to each other.

| Baseline | How | Licence |
|---|---|---|
| Main bar: [splat-transform] 3.13.1 | Our floater rule, `--decimate-adaptive 1000000`, then SOG v3 with 16,384 palette entries. The plain tool needs a graphics device for its floater filter, for files above 2,097,152 splats and for a palette in reasonable time. Modal gives us none, and our image replaces all three (5.9) | MIT |
| SOG v3, SOG v2, SPZ v4 without decimation | the same tool | MIT |
| [KissGsVanilla] SOG writer on the same splats | Python | Apache-2.0 |
| Not run: [VanishGS code], [NanoGS code], [FCGS], [MesonGS++ code] | Their published numbers | They forbid commercial use, see section 3 |

**Untrained start:** the same pipeline with the correction at zero.

**Clear win over the main bar:** mean over the 9 M360 scenes, held-out photos, equal bytes within 2%: at least 0.5 dB at 1M splats and at least 1.0 dB at 500k and 250k. SSIM and LPIPS not worse. Better on at least 8 of 9 scenes.

**Clear win for the trained part:** at least 0.5 dB over the untrained start in the fast mode at 25% kept, or at least 0.3 dB after refinement at equal time.

**Kill rules**

1. Before training: if the pipeline without the network is not at least 0.5 dB better than the main bar at 500k splats, stop. Ship good presets for splat-transform. Passed on the development scenes against renders of the input, with 1.9 dB (5.9). The test scenes decide.
2. After one hour of training (0.99 USD): if the fast mode at 25% kept gains less than 0.25 dB over the untrained start on 5 validation scenes, stop the training.
3. At the end: if the gain after refinement is below 0.15 dB and the fast mode misses its goal, ship the pipeline without the network.
4. Trunk flags: use them only if they find more labelled floaters than `--filter-floaters` at the same number of wrong removals, and cost less than 0.05 dB against photos.

## 7. Risks and open questions

1. **Virtual cameras are not proven.** No compression paper makes its cameras from the splat alone. [TRELLIS] has such a function (100 renders, 2,500 steps), but it "is not used in the current implementation for the unsatisfactory performance". [Splat2View], the source of the trace network, is "trained and evaluated primarily on bounded indoor scenes". So test 1 comes first. In the first runs (5.9) the chain works on three of four scenes, and a wall that our cameras hardly saw got holes.
2. **The trained gain may vanish after refinement,** because score differences shrink there (2.5). Then the network helps only the fast mode.
3. **The real bar has no published numbers.** We measured it on four scenes: 26.6, 23.7 and 21.2 dB at 1M, 500k and 250k splats, against renders of the input and with `web-viewer` (5.9). On the test scenes it is not measured yet.
4. **SOG v3 support.** The last Spark release draws it wrongly, and the version in our target viewer is unknown. SOG v2 is the way back. We have not opened any of our files in a viewer yet, only read them back with splat-transform.
5. **Opacity above 1.** SOG v2, SPZ and the web viewer cut it to 1, so our files stay at 1. The likely price are the holes in a merged wall that our cameras hardly see (5.9, inference).
6. **Licence of the Wanderland splats.** The card says Apache-2.0. The [Wanderland paper] says "We use the pretrained model from Difix3D+ [77] to augment training views", and [Difix3D] is limited to non-commercial use. Here the splat itself is the target. A person must decide before we ship weights. Clean way: train only on uCO3D, SplatPipe and the own fits.
7. **5M splats on an L4** are not measured. 2.5M ran without trouble.
8. **SplatTok may publish code.** Then an own format is worth a second look.

## 8. Sources

All read on 2026-12-24.

**Papers, main parts read:** [SplatTok], [KISS-GS], [NanoGS], [CVT-GS], [LMnOP], [VanishGS], [SplatQ], [POTR], [OGC], [LocoMoco], [GaussianPOP], [Budgeted-GS], [Camera-agnostic pruning], [PLEDGE], [TSGL], [COSA-GS], [3DGSComp], [CCT-GS], [Camera Splatting], [SMERF], [ExploreGS], [Splat2View], [Wanderland paper], [AnyPrune](https://arxiv.org/abs/2611.32735), [MesonGS++](https://arxiv.org/abs/2604.26799), [Morton order](https://arxiv.org/abs/2609.29041), [InstantGS](https://arxiv.org/abs/2612.29510), [MPEG quantisation](https://arxiv.org/abs/2608.28272), [Completion-aware](https://arxiv.org/abs/2611.32628), [AtlasLC](https://arxiv.org/abs/2607.26525), [SH dictionary](https://arxiv.org/abs/2605.30396), [CleanGS](https://arxiv.org/abs/2601.00913).

**Papers, abstract only:** [RacerGS](https://arxiv.org/abs/2610.34263), [RDCompGS](https://arxiv.org/abs/2610.19538), [NRF-GS](https://arxiv.org/abs/2609.37115), [CRP-GS](https://arxiv.org/abs/2609.23005), [LinearMask-GS](https://arxiv.org/abs/2609.10095), [TailorGS](https://arxiv.org/abs/2609.31248), [CodecSplat](https://arxiv.org/abs/2605.25563), [FeCoSplat](https://arxiv.org/abs/2609.33330), [ZipSplat](https://arxiv.org/abs/2606.05102), [GenSplatCodec](https://arxiv.org/abs/2607.24403), [MFGS](https://arxiv.org/abs/2610.20590), [BudSplat](https://arxiv.org/abs/2610.38278), [PhGS](https://arxiv.org/abs/2609.20623), [ExGS](https://arxiv.org/abs/2509.24758), [NiFi](https://arxiv.org/abs/2602.04549), [Quaternion coding](https://arxiv.org/abs/2610.22052), [GS-PQM](https://arxiv.org/abs/2610.00195), [REFINE](https://arxiv.org/abs/2606.09074).

**Code, pages, data:** [splat-transform], [PR 296], [PR 302], [PR 370], [PR 383], [SOG spec], [supersplat-viewer], [viewer defaults], [SPZ], [SPZ blog], [Spark PR 506], [Spark issue 520], [Babylon.js], [LichtFeld Studio], [ffsplat], [KissGsVanilla], [REPRODUCTION.md], [FCGS], [VanishGS code], [NanoGS code], [MesonGS++ code], [TRELLIS], [PointSplat], [gsplat], [gsplat speed table], [gsplat PNG code], [Wanderland], [uCO3D], [SplatPipe], [Difix3D], [Modal prices], [OGC code](https://github.com/moholo-founder/ogc-3dgs), [COSA-GS code](https://github.com/pengpeng-yu/COSA-GS), [3DGSComp code](https://github.com/hrtavakoli/3DGSComp), [InstantGS code](https://github.com/jonggul2/InstantGS), [GaussianPOP page](https://fraunhoferhhi.github.io/GaussianPOP/), [SplatTok page](https://karthikey97.github.io/splattok/), [FlexGaussian](https://github.com/Supercomputing-System-AI-Lab/FlexGaussian).

[SplatTok]: https://arxiv.org/abs/2611.32202
[KISS-GS]: https://arxiv.org/abs/2608.26948
[NanoGS]: https://arxiv.org/abs/2603.16103
[CVT-GS]: https://arxiv.org/abs/2609.08730
[LMnOP]: https://arxiv.org/abs/2611.30102
[VanishGS]: https://arxiv.org/abs/2612.30187
[SplatQ]: https://arxiv.org/abs/2610.13503
[POTR]: https://arxiv.org/abs/2601.14821
[OGC]: https://arxiv.org/abs/2609.28997
[LocoMoco]: https://arxiv.org/abs/2512.00877
[GaussianPOP]: https://arxiv.org/abs/2602.06830
[Budgeted-GS]: https://arxiv.org/abs/2610.03162
[Camera-agnostic pruning]: https://arxiv.org/abs/2603.21933
[PLEDGE]: https://arxiv.org/abs/2610.17605
[TSGL]: https://arxiv.org/abs/2609.38635
[COSA-GS]: https://arxiv.org/abs/2609.30245
[3DGSComp]: https://arxiv.org/abs/2612.09004
[CCT-GS]: https://arxiv.org/abs/2610.26920
[Camera Splatting]: https://arxiv.org/abs/2509.15677
[SMERF]: https://arxiv.org/abs/2312.07541
[ExploreGS]: https://arxiv.org/abs/2508.06014
[Splat2View]: https://arxiv.org/abs/2612.16209
[Wanderland paper]: https://arxiv.org/abs/2511.20620
[splat-transform]: https://github.com/playcanvas/splat-transform
[PR 296]: https://github.com/playcanvas/splat-transform/pull/296
[PR 302]: https://github.com/playcanvas/splat-transform/pull/302
[PR 370]: https://github.com/playcanvas/splat-transform/pull/370
[PR 383]: https://github.com/playcanvas/splat-transform/pull/383
[SOG spec]: https://developer.playcanvas.com/user-manual/gaussian-splatting/formats/sog/
[supersplat-viewer]: https://github.com/playcanvas/supersplat-viewer
[viewer defaults]: https://github.com/playcanvas/supersplat-viewer/blob/main/src/schemas/defaults.ts
[SPZ]: https://github.com/nianticlabs/spz
[SPZ blog]: https://nianticspatial.com/blog/spz4
[Spark PR 506]: https://github.com/sparkjsdev/spark/pull/506
[Spark issue 520]: https://github.com/sparkjsdev/spark/issues/520
[Babylon.js]: https://github.com/BabylonJS/Babylon.js
[LichtFeld Studio]: https://github.com/MrNeRF/LichtFeld-Studio
[ffsplat]: https://github.com/fraunhoferhhi/ffsplat
[KissGsVanilla]: https://github.com/OpsiClear/KissGsVanilla
[REPRODUCTION.md]: https://github.com/OpsiClear/KissGsVanilla/blob/main/REPRODUCTION.md
[FCGS]: https://github.com/YihangChen-ee/FCGS
[VanishGS code]: https://github.com/ZhangChen2022/VanishGS-code
[NanoGS code]: https://github.com/saliteta/NanoGS
[MesonGS++ code]: https://github.com/mmlab-sigs/mesongs_plus
[TRELLIS]: https://github.com/microsoft/TRELLIS/blob/main/trellis/utils/postprocessing_utils.py
[PointSplat]: https://github.com/anhthuan1999/pointsplat
[gsplat]: https://github.com/nerfstudio-project/gsplat
[gsplat speed table]: https://docs.gsplat.studio/main/tests/eval.html
[gsplat PNG code]: https://github.com/nerfstudio-project/gsplat/blob/v1.3.0/gsplat/compression/png_compression.py
[Wanderland]: https://huggingface.co/datasets/ai4ce/wanderland
[uCO3D]: https://github.com/facebookresearch/uco3d
[SplatPipe]: https://huggingface.co/datasets/akimanje/SplatPipe-3DGS-DataSets
[Difix3D]: https://github.com/nv-tlabs/Difix3D
[Modal prices]: https://modal.com/pricing
