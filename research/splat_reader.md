# Splat encoder: one network that reads a whole splat scene

Status: final, 2026-12-24. Every number with a link was read in the source. Words like "estimate" and "inferred" mark our own reasoning. The sister note, `research/splat_to_dataset.md`, plans the first use of this network and comes with that model.

This is the plan. The code is in `models/splat_reader/`, and [its model card](../models/splat_reader/README.md) has what we measured, also where a measurement replaces an estimate below.

## 1. Decision

- **Build on:** the LitePT layout (CVPR 2026, code MIT), written again in plain PyTorch, 7.0 million weights. Sparse convolution in the three fine stages, windowed attention in the two coarse stages.
- **Train ourselves:** all weights, from random start. One shared trunk with light heads for "seen", importance, broken and normal. Base colour and ambient occlusion join later. The object and text vector gets its own second trunk.
- **Why:** no encoder pretrained on splats is both legal and usable for us. LitePT is the smallest network at the top of the tables, has a clean code licence and holds up best with few training scenes. Published tests say that sharing helps related tasks and hurts normals and semantics, so we share only what belongs together, and we test it.

## 2. Candidates

| Method | Date | Key numbers | Code and weights | Licence (quoted) | Memory and time |
|---|---|---|---|---|---|
| **LitePT-S** (winner, layout only) | 15 Dec 2025, CVPR 2026, [2512.13689](https://arxiv.org/abs/2512.13689) | 12.7M weights. mIoU nuScenes 82.2 (PTv3 80.4), Structured3D 83.6 (82.4), ScanNet 76.5 (77.5). With 10% of ScanNet scenes 63.1 (61.0) | [Code](https://github.com/prs-eth/LitePT), last commit 23 Dec 2026. [Weights](https://huggingface.co/prs-eth/LitePT) trained on ScanNet, Structured3D, nuScenes, Waymo | Code "MIT License". Weights tagged mit, but the training data is not allowed for us | RTX 4090: 524K points 282 ms, 2.1M points 1,104 ms and 16,094 MiB = 15.7 GiB (variant S*, measured by FlexPT) |
| **Point Transformer V3** | Dec 2023, package 0.1.2 of 31 Oct 2026, [2312.10035](https://arxiv.org/abs/2312.10035) | 46.1M weights. ScanNet 77.5, ScanNet200 35.2, nuScenes 80.4 | [Code](https://github.com/Pointcept/PointTransformerV3) | Branch `main`: "Attribution-NonCommercial 4.0 International". Branch `legacy`: MIT | 1.13M points: old code 201 ms, 4,272 MiB, new package 46 ms, 2,969 MiB (RTX PRO 6000) |
| **Volt-S** (plain transformer) | 21 Apr 2026, ECCV 2026, [2604.19609](https://arxiv.org/abs/2604.19609) | 23.7M weights. ScanNet 77.2, with joint training 80.2. Without its training tricks 31.0 on ScanNet200 (PTv3 35.2) | [Code](https://github.com/YilmazKadir/Volt), pure PyTorch since Jun 2026. [Weights](https://huggingface.co/KadirYilmaz/Volt) | Code MIT. Weights: "The source-code license does not override dataset-specific conditions" | Training step with 703K points: 4,804 ms, 27.7 GiB on RTX 5090 (measured by JPT) |
| **JPT-S** (plain transformer) | 11 Dec 2026, [2612.11389](https://arxiv.org/abs/2612.11389) | 26.6M weights. nuScenes 81.8, ScanNet 75.6, Structured3D 82.3 | [Code](https://github.com/octree-nn/jpt), no weights linked | No licence file: not usable | Training step with 703K points: 251 ms, 11.7 GiB. LitePT in the same test: 379 ms, 10.4 GiB |
| **FlexPT** | 4 Dec 2026, [2612.07476](https://arxiv.org/abs/2612.07476) | 15.7M weights. ScanNet200 35.9 (LitePT-S* 35.1), ScanNet 77.6 (76.8), nuScenes 81.7 (82.0) | [Repository](https://github.com/Ben-Lau1/FlexPT): "Code will be released soon." | No licence file | RTX 4090: 2.1M points 1,462 ms, 15,012 MiB = 14.7 GiB |
| **Chorus** (pretrained on splats) | 19 Dec 2025, CVPR 2026, [2512.17817](https://arxiv.org/abs/2512.17817) | 131.3M weights. ScanNet200 without labels 24.6 (SceneSplat 22.5). Fine-tuned ScanNet 79.4 (Sonata 78.6) | [Code](https://github.com/GaussianWorld/Chorus), [weights](https://huggingface.co/SceneSplatPro/Chorus) | "released under the CC BY-SA 4.0 license". Trained on ScanNet, ScanNet++, Matterport3D | 965K splats 0.70 s. "around `22 GiB`" for 500K splats, "around `48 GiB`" for 1.5M |
| **GaussianRenderFormer** (pretrained on splats) | 3 Nov 2026, [2611.05593](https://arxiv.org/abs/2611.05593) | Encoder 113.3M weights, trained with 20,000 splats per object | [Code](https://github.com/SVLwoof/gaussianformer), [weights](https://huggingface.co/shahafvl/gaussianformer) | Code and weights MIT. "each of which keeps its creator's license" (training objects) | L40S: 20,000 splats 151 ms. 640,000 splats 75 s, 23.7 GB |
| **VINO** (best pretrained point encoder) | 4 Nov 2026, [2611.07176](https://arxiv.org/abs/2611.07176) | 85.7M weights. Linear test ScanNet200 40.4 (Concerto 37.4, Utonia 36.4, Sonata 29.3) | [Code](https://github.com/AdrianKruse/VINO), [weights](https://huggingface.co/adrkruse/VINO) | Code MIT. Weights "may carry additional restrictions": ScanNet, HM3D, ARKitScenes, Waymo | Not found for 1M points |

### Is there an encoder pretrained on splats that we may use commercially?

**No, none that fits.** We looked at every one we could find.
- **Chorus** is the best real scene encoder for splats. Its licence CC BY-SA 4.0 allows commercial use with share-alike, but all its training scenes are on our forbidden list.
- **SceneSplat** ([weights](https://huggingface.co/GaussianWorld/SceneSplat_checkpoint)) has no licence tag and the same data problem.
- **GaussianRenderFormer** has MIT weights. But it reads single objects of 20,000 splats, seen from outside, and its cost grows with the square of the number of splats.
- **SplatFormer** ([code](https://github.com/ChenYutongTHU/SplatFormer)) has no licence file and is also for objects.
- **Sonata, Concerto, Utonia** are point cloud encoders. Their README says the weight "is released under the CC-BY-NC 4.0 license (restricted by NC of datasets like HM3D, ArkitScenes)".

### Painful dependencies

| Package | State on 2026-12-24 | What we do |
|---|---|---|
| spconv | Last release 2.3.8, 15 Dec 2024. Wheels for CUDA 12.1, 12.4 and 12.6 only. It still ran with torch 2.9.1 in the Pointcept tests | Replace by "gather the 27 neighbours, then one matrix product" |
| flash-attn | 2.8.3.post2, 14 Oct 2026, source only, must be compiled | Replace by `scaled_dot_product_attention` in fixed windows |
| torch-scatter | 2.1.2, wheels for torch 2.7 to 2.12, none for 2.13 and later | Replace by `scatter_reduce` in torch |
| MinkowskiEngine | Last release 2021 | Do not use |

So the original LitePT code can run on torch 2.7 to 2.9. Volt pins torch 2.8.0 with all three packages, which shows that such a set builds. Our rewrite needs only torch. In `litept/model.py` only three calls must change: the sparse convolution, the flash attention call and the pooling call.

## 3. Why the others lost

- **Point Transformer V3:** 3.6 times more weights than LitePT-S for about the same scores. The new fast package is non-commercial. The MIT branch `legacy` is our fallback.
- **Volt:** a plain transformer needs a teacher network, strong augmentation and more data. The authors write: "Under naive training, Volt performs poorly in the low-data regime".
- **JPT:** no licence. The small model loses to LitePT-S on 4 of 5 test sets with twice the weights. The authors write that it "is prone to overfitting on smaller datasets such as ScanNet", and that set has 1,201 training scenes. We have fewer.
- **FlexPT:** about 1 point better indoors, but no code. One idea is worth taking: windows of fixed size in space stay better when splats are thinned out (29.5 against 25.0 mIoU with 25% of the points).
- **PhasorPT** ([2611.37160](https://arxiv.org/abs/2611.37160), 27 Nov 2026): no convolution at all, 22.6M weights, ScanNet 77.5, runs in a browser. But "Code and weights coming soon", and its authors call LitePT-S "the fastest and leanest model" in their own table.
- **Chorus, SceneSplat:** training data not allowed for us, and up to 48 GiB of memory.
- **GaussianRenderFormer:** objects only, far too slow above 20,000 splats.
- **VINO, Utonia, Concerto, Sonata:** weights are non-commercial or tied to data sets that we may not use. They are for comparison only.
- **SplatFormer:** no licence. Its paper names the reason not to scale a scene by its total size: this "disproportionately downscales foreground objects compared to the large-scale background".
- **State-space models:** PointMamba 60.5 mIoU on ScanNet, LitePT-S 76.5. PoinTTT ([2611.29059](https://arxiv.org/abs/2611.29059)) wins only when a scene must be read in small pieces.
- **Pure sparse voxel networks:** MinkUNet has 39.2M weights and is not faster than LitePT-S. In the LitePT tests, a network with convolution in all stages gets 75.4 on nuScenes, the mixed one 82.2.
- **PointLAM, EZ-SP, RelFlexformer:** made for detection or superpoints, no result above LitePT at its size.

## 4. Search to beat the winner

All searches were done on 2026-12-24, on arXiv, Hugging Face papers and the web, newest first.

| Query | Result |
|---|---|
| point cloud backbone outperforms Point Transformer V3 LitePT, Nov and Dec 2026 | FlexPT, PhasorPT, JPT. None has code with a licence |
| efficient point transformer without sparse convolution | Volt, JPT, PhasorPT, RelFlexformer |
| lightweight point cloud backbone faster than LitePT | PointLAM, EZ-SP. Neither beats it |
| 3D Gaussian Splatting encoder pretraining | Chorus is still the newest for scenes |
| per-Gaussian prediction network, per-splat regression, scene | GaussianRenderFormer, PointSplat, SplatFormer, RAP |
| pretrained splat encoder weights Apache-2.0 or MIT | GaussianRenderFormer only |
| floater detection network for splats, per-splat quality | RAP. VEDAL and TIDI-GS work per scene, not as a reader |
| normals or materials per splat from a finished splat file | Nothing that reads finished splats |
| multi-task point cloud backbone, negative transfer | Nothing for splats. Evidence from images, see 5.6 |
| Splat2View TraceNet code | No code, no weights |

**Result:** nothing with code and a licence beats LitePT at its size. Two things to watch: the code release of FlexPT and of PhasorPT. Both could replace the trunk later without changing data, labels or heads.

## 5. Plan for our own version

### 5.1 Inputs and outputs

**In:** one splat file with N splats: position, rotation, scale, opacity, colour. **Out:** N rows, one per splat, for each head.

**Scene unit.** Real files have no known scale and often no known up direction. Dividing by the size of the scene is bad, because one far splat changes everything. We divide by the typical distance between splats.
1. Drop broken values. Cut each axis at the 0.1% and 99.9% points, widened by 5% on both sides. Chorus uses the same filter, and it removes only 0.2% of the splats. Splats that are cut skip the network. They still get a row, marked "no answer", and the app leaves them as they are.
2. Take 50,000 random splats with opacity above 0.1. For each, find the distance to its 8th nearest neighbour. The median is the scene unit `u`.
3. All lengths are divided by `u`. The finest voxel has edge `u`.

Evidence: SplatAnything ([2611.08264](https://arxiv.org/abs/2611.08264)) compared scaling rules for splats. Spacing gives LPIPS 0.237, scene radius 0.272 (8 views, lower is better). Volt found that squeezing positions into [0, 1] per scene costs 0.5 to 1.2 points of mIoU.

**32 input numbers per splat:**

| Group | Count | How |
|---|---|---|
| Offset inside its voxel | 3 | From -0.5 to 0.5 |
| Three sizes, sorted | 3 | log(s / u), clipped to -6 and 6, divided by 3 |
| Long axis | 6 | Six numbers of a·aᵀ, times (1 - s2/s1) |
| Short axis | 6 | Six numbers of a·aᵀ, times (1 - s3/s2) |
| Opacity | 2 | Opacity and its logit, clipped to -8 and 8, divided by 4 |
| Base colour | 3 | 0.5 + 0.282 times the first colour coefficient, clipped to -0.5 and 1.5 |
| View-dependent colour | 4 | log(1 + energy) for SH degree 1, 2, 3, and one flag "file has SH". Energy is the sum of squares, so turning or mirroring the scene does not change it |
| Local density | 2 | log(distance to 8th neighbour / u), log(splats in the voxel) |
| Rank in the scene | 3 | Percentile of opacity, volume and elongation |

The two axis groups have no sign problem: q and -q give the same numbers, and an axis fades out when it is not defined (a ball has no long axis). The paper "Learning Unified Representation of 3D Gaussian Splatting" ([2509.22917](https://arxiv.org/abs/2509.22917)) reports that raw splat parameters are "non-unique and heterogeneous" and give "highly data-dependent models". Up to 45 raw SH numbers cause a "feature imbalance" (PointSplat), so we use only their energy.

#### What a user file can look like, and what we do

User files first go through [SplatTransform](https://github.com/playcanvas/splat-transform) (MIT, for Node.js and browsers). It reads all formats below and writes one plain PLY (option `--ply-inria`). Our own code reads only this PLY, and for training also the PNG format of uCO3D. We do not use its option `--filter-nan`, because every input row needs an answer row.

| Case | What is different | What we do |
|---|---|---|
| SH of degree 1, 2 or 4 | 9, 24 or 72 numbers instead of 45, so each number sits at another index. SplatPipe has degree 1 | Energy 0 for the missing degrees, the flag stays 1. Degree 4 is ignored |
| No SH | `.splat` never has it, many PLY files neither. Some files have SH columns full of zeros | Energy 0 and flag 0. The flag follows the numbers, not the header |
| Already compressed: `.splat`, SPZ, SOG, compressed PLY, `.ksplat` | Mostly 8 to 16 bits per number. SPZ: sizes up to 3% off. SOG: rotation up to 1.1 degrees off, sizes and base colours from tables of 256 values | Random rounding in training (5.5). Ranks are computed after the rounding |
| Many equal values, as a result | Thousands of splats share one size or opacity, some share one position | Equal values get the middle rank. A distance of 0 counts as 0.01 u |
| Plain numbers: `.splat`, GLB (`KHR_gaussian_splatting`) | Size and opacity are stored directly, not as log and logit. GLB colour can be linear instead of sRGB | SplatTransform converts size and opacity. It reads GLB only with one sRGB splat object, so refuse other GLB files with a clear message |
| Opacity above 1: SOG 3, PLY with `opacity_linear` | Comes from merged splats, up to 1.5625 | Cut to 1 |
| Several detail levels: streamed SOG, `.lcc` | The same place is stored several times. Sky and far background can be a separate environment part | For a single PLY, SplatTransform takes level 0 (the finest) and leaves out the environment part (read in its code). Convert `env/meta.json` on its own and join both. A coarse splat copies the answer of the nearest fine splat |
| 2DGS | No third size, or minus infinity | The third size gets the lowest value, -6 |
| Trained with anti-aliasing | "Postshot does it by default, and Brush and gsplat offer it as a mode" ([PlayCanvas](https://developer.playcanvas.com/user-manual/gaussian-splatting/building/anti-aliasing/)). Drawn without the matching correction, small splats look too bright. PLY, SPZ and SOG can store a tag for it, `.splat` and GLB cannot. Without a tag the file does not tell | SplatTransform keeps the tag in its PLY. Draw such files with `rasterize_mode="antialiased"` in gsplat, and `eps2d` 0.1, or 0.3 if gsplat made the file. No source in 5.7 says that it used this mode, so 10 of our own fits use it. Write the tag into these files |
| Broken or extreme numbers | Broken: NaN, zero quaternion, infinite position, infinitely large size. Only extreme: opacity of exactly 0 or 1 (its logit is infinite), colour outside 0 to 1 | Broken: skip the network, the answer is "broken". Extreme: clip the logit to -8 and 8, the colour to -0.5 and 1.5 |
| Odd placement | Map coordinates in the millions, unknown scale, unknown up, other axes (SPZ and PLY differ), mirrored axes | Subtract the median in 64 bits first. Then unit `u`. Free rotation and mirroring in training |
| Edited | Merged from several scenes, cropped, background removed, thinned, recoloured | Training copies these edits (5.5) |
| Very small or very large | Under 50,000 or over 4 million splats | All splats count for `u`. Tiles (5.3) |
| Not readable | A plain point cloud without size and opacity, a PLY stored as text, a PLY that is cut off | Refuse with a clear message. SplatTransform stops with an error at the last two |

**Format test:** save the same locked scene as PLY, PLY without SH, compressed PLY, SPZ, SOG and `.splat`. The answers for importance and for the seen amount must have a rank correlation of at least 0.95 with the answers for the PLY (our own threshold). Match the splats by position, because some formats change their order. The README of SplatTransform names `.splat` only as input, but its code can also write it (read, not tried). If that fails, use the [converter of antimatter15](https://github.com/antimatter15/splat) (MIT).

**Where the answers go:** into extra columns of a PLY, or into the "blind data" of SOG 3 (option `--sog-blind`), which holds own values per splat. When SplatTransform writes a PLY, it keeps extra columns and the order of the rows.

### 5.2 Network

| Part | Width | Blocks | Voxel edge | Tokens for 1M splats (own small test) |
|---|---|---|---|---|
| Splat stem: 2-layer MLP | 32 | | | 1,000,000 |
| Pool all splats of a voxel, mean and max | 64 to 32 | | u | 450,000 |
| Stage 0: sparse convolution 3³ | 32 | 2 | u | 450,000 |
| Stage 1: sparse convolution 3³ | 64 | 2 | 2u | 125,000 |
| Stage 2: sparse convolution 3³ | 128 | 2 | 4u | 29,000 |
| Stage 3: attention, 8 heads of 24 | 192 | 4 | 8u | 7,000 |
| Stage 4: attention, 16 heads of 24 | 384 | 2 | 16u | 1,600 |
| Decoder: linear layers and sums | 192, 128, 64, 64 | 1 each | back to u | |
| Voxel to splat: join 64 voxel and 32 splat numbers | 96 to 128 to 128 | | | 1,000,000 |
| Each head: 128 to 128 to outputs, last layer starts at zero | | | | 1,000,000 |

- **Weights:** 6.85M trunk (counted with our own script, which also gives the published 12.7M for LitePT-S and 45.1M for LitePT-B), 0.16M for stem and heads. **7.0M in total.** A browser size with widths 24-48-96-144-288 has 3.9M.
- **Token counts:** random points on a ball and in a furnished room gave 2.1 to 2.4 points per voxel, scaled up to 1M splats. Real scenes are less even, so count again on real files.
- **Attention:** windows of 1,024 tokens along a curve. Blocks take turns between Z-order and Hilbert order, with x and y swapped every second time. Rotary position code with base 100, as in LitePT. Without it LitePT falls from 82.2 to 79.6.
- **Pool, do not drop.** LitePT keeps one point per voxel. We need an answer for every splat, so all splats of a voxel are pooled, and every splat gets its own numbers back at the end.
- **Plain torch:** voxel keys as integers, `unique` and `searchsorted` for the neighbour table, 27 neighbours gathered in blocks of 131,072 voxels, `scatter_reduce` for pooling. First test: copy random weights from the MIT code of LitePT into our code and compare the outputs.

**Why this size.** LitePT gains only 0.4 mIoU on nuScenes when it grows from 12.7M to 85.9M weights. JPT overfits on 1,201 scenes with 26.6M. RAP needs about 2,100 weights to rank splats. With a fixed budget a smaller network gets more training steps. This is inferred: no paper tests 7M against 12.7M on splats. If the training error stays high, use the original LitePT-S widths (36-72-144-252-504). Only the configuration changes.

### 5.3 How a scene is cut into pieces

**Training.** Each step reads about 800,000 splats:
- 50% of steps: 8 crops of 100,000 splats.
- 30%: 4 crops of 200,000.
- 20%: one whole scene, thinned at random to at most 800,000.

A crop is the nearest splats around a random splat. Splats in the outer 10% of a crop give context but no loss. The mix matters: a PTv3 trained on whole ScanNet scenes falls from 76.6 to 62.1 mIoU when it is fed small pieces (PoinTTT).

**Use on a server.** The whole scene in one pass, up to about 4M splats on 24 GB (estimate). Larger scenes are cut by a k-d tree into tiles of at most 1M splats, with a margin of 10% on each side. Only the core of a tile gives answers. The unit `u` and the ranks always come from the whole scene.

**Use in a browser.** Tiles of 200,000 to 400,000 splats with the same margin.

### 5.4 Heads, labels and losses

Labels come from the real cameras of each training scene. A generated or a random view never counts (see the rule in 5.7). One trick gives most of the labels. A rendered pixel is a weighted sum of splat colours. So the gradient of the summed image with respect to a splat's colour is exactly the weight that this splat had in the photo. One render and one backward pass per camera in gsplat (Apache-2.0) is enough. With three colour channels we can multiply the pixels with three different masks at the same time.

| Head | Outputs | Label and how it is computed | Loss |
|---|---|---|---|
| **Seen** | 66: amount, 64 directions, log distance to the nearest camera | Weight per real training photo, added to the direction from splat to camera. Same definition as in the sister note. Amount as log(1 + a / median of the scene) | L1 on amount, optimal transport on directions, L1 on amount times directions (as in Splat2View), L1 on distance |
| **Importance** | 3: mean weight, largest weight in one view, damage when removed | Mean and maximum over the real training cameras, at most 300 per scene. Damage: weight times the colour difference between the splat and the picture under it. All three as ranks inside the scene | L1 on ranks, plus a pairwise ranking term |
| **Broken** | 4 yes or no: floater, spike, blur blob, next to a hole | Half from real depth (laser points or true depth, seen from the real cameras): floater = in front of the true surface in at least 3 views; spike = much longer than wide and both ends off the surface; hole = near pixels with true depth but little opacity. Blob = large in the picture where a sharp real photo has fine detail. Pixels without true depth (sky, glass) give no label. Half from damage that we add, see below | Focal loss, only where the label is known |
| **Normal** | 3 | Laser points or mesh (Wanderland), true depth (BlendedMVS, TartanAir). Turned towards the cameras that saw the splat. No label if the surface is farther than 4u | 1 - cosine |
| **Base colour** (later) | 3 | Only from rendered assets with known material (CC0 or CC BY) | L1 |
| **Ambient occlusion** (later, maybe never) | 1 | Rays against the mesh or the true depth | L1 |
| **Object vector** (second trunk) | 32 | uCO3D flag "object or background", SAM 2.1 masks (Apache-2.0). Text: SigLIP2 or PE-Core (both Apache-2.0) | Contrastive per scene |

**Damage that we add to good splats.** This works on every source. The ranges are our own start values.
- Floaters: copy 1 to 3% of the splats in groups of 1 to 50. Move them 5 to 200 u towards a real camera, with an opacity of 0.05 to 0.8 and 1 to 5 times the size.
- Spikes: make the longest axis 5 to 30 times longer.
- Blur blobs: replace a patch of 5 to 20 u by a few large splats with its mean colour.
- Holes: delete all splats in a ball of 5 to 20 u. Splats up to 3 u from its edge are "next to a hole".

The truth is exact only for the splats that we changed. The other splats of the file can have real faults. They count as good where true depth says so. Without true depth they count as good only if the real cameras saw them well (amount above the median of the scene) and if they are at most 10 times longer than wide. All others get no label.

The test reports real and added damage separately. Otherwise we would not notice if the network only learned our own tricks.

Each loss is divided by its own running mean, so that no head wins by its scale. Chorus also uses equal weights after such a scaling. A missing label gives no loss.

**Order of training.** The four core heads start together. Base colour and ambient occlusion join for the last 40% of the steps. Chorus and VINO both found that adding a detail task from the start is worse than adding it later.

**Some heads may not need training at all.** Ambient occlusion can be computed at import with rays through a grid of opacity. This works for every radius that the user picks. The head must beat this, or it is dropped. Importance can also be computed by rendering, once the "seen" head gives good cameras. Then the importance head only saves time.

### 5.5 Augmentation

- Half of the samples: free turn around the up axis and tilt up to 10 degrees. The other half: any rotation. Raw splat files often have no clean up direction. Mirror half of the samples, because some tools swap an axis. Normals and direction labels are turned and mirrored with the scene.
- Keep 10% to 100% of the splats at random, and compute `u` again. Chorus stays at 27.0 against 29.6 mIoU with only 10% of the splats.
- Drop all SH in 20% of the samples, and cut it to degree 1 or 2 in another 20%. Drop the base colour in 10%. Utonia keeps 31.7 mIoU without colour when it was trained this way, 9.3 when not.
- Move splats only inside their own shape. Chorus reports "consistent performance drops" with the usual random shift of points.
- Make splats larger at random (up to 1.5 times), as different training tools do.
- Round the numbers in 30% of the samples, with a random step: from zero up to 1/16 in log size, 2/255 in colour, 1/255 in opacity and 1/128 in rotation. This covers the compressed formats of 5.1. uCO3D files are rounded already, so they get noise of half a step instead (see 5.7).
- Copy the edits of users in 20% of the samples: join pieces of two scenes with a scale difference of 0.5 to 2, delete the background, change brightness and tint a little.

### 5.6 One shared trunk or separate networks?

**For sharing:**
- Chorus is the only test on splats. One trunk with one, two and three targets: ScanNet++ 27.1, 29.4, 29.6 mIoU, and InteriorGS 8.0, 9.3, 11.4.
- Volt: one trunk with one linear head per data set lifts ScanNet from 77.2 to 80.2.
- All our core labels come from the same renders, and the trunk is about 97% of the cost. Four networks would cost four times as much to train and to run.

**Against sharing:**
- Standley et al. ([1905.07553](https://arxiv.org/abs/1905.07553), images): normals help other tasks, but get worse themselves with every partner (4.8% on average). "smaller independent networks are often superior".
- MTPano ([2602.05330](https://arxiv.org/abs/2602.05330), panoramas): naive sharing costs 3.6%, sharing in groups gains 7.2%.
- Splat2View itself trains two separate networks, one for camera traces and one for object views.

**Our answer:** neither extreme. One trunk for capture and geometry (seen, importance, broken, normal). One trunk later for objects and text, because its data, its teachers and its scale are different. The test in section 6 trains the four heads also as single networks of 3.9M weights. If a single network wins by more than 5%, that head leaves the trunk. Normals are the first suspect.

### 5.7 Training data

| Source | Licence | Amount | Share of splats per step | Gives | Does not give |
|---|---|---|---|---|---|
| [Wanderland](https://huggingface.co/datasets/ai4ce/wanderland), finished splats | "Apache 2.0 License" | 100 scenes for training, 20 locked, out of 234 good ones (see the tags below) | 45% | Seen, importance, broken, normals. Real photos, laser points in every scene | Typical phone captures: the splats start from laser points |
| [uCO3D](https://github.com/facebookresearch/uco3d), finished splats | "CC BY 4.0 license" | 1,200 objects for training, 100 locked | 30% | Seen, importance, object or background, text | Rooms, streets, true depth. So no broken labels from depth, no normals |
| BlendedMVS, our own fits | CC BY 4.0 | 40 scenes for training, the large ones first, 10 more locked | 12% | All geometry labels, buildings from the air and from the ground | View-dependent light |
| [SplatPipe](https://huggingface.co/datasets/akimanje/SplatPipe-3DGS-DataSets) | CC BY 4.0, credit "Sablesync / Splatpipe" | 11 rooms and buildings with a finished splat for training, 4 more locked. 6 others have poses but need our own fit | 8% | Real rooms from a phone, a second training tool | Volume, clean poses, object labels |
| TartanAir V2, our own fits | CC BY 4.0 | 20 fits: 10 places, two camera paths each | 5% | Rooms with perfect depth. Same place with other cameras | Real camera noise |

**Objects or scenes?** 30% objects and 70% scenes, counted in splats. Reasons:
- In uCO3D the camera always circles one object. A network that sees too much of it learns "a ring around the middle". The sister note has seven rules against this. Use them: random crop centres, background crops, composites and part circles.
- Mixing works only with a common scale. In Utonia, mixing objects, rooms and streets with their old voxel sizes drops ScanNet200 from 34.4 to 29.1. One common granularity gives 33.5, and with a rotary position code 34.9. Our unit `u` does this job.
- Wrong scenes can hurt. In SceneSplat++ ([2506.08710](https://arxiv.org/abs/2506.08710)), adding Matterport3D rooms helps indoors but drops the outdoor test from 26.3 to 20.3 mIoU.

**How many scenes are enough?** For the geometry trunk about 170 scenes and 1,200 objects, for a first version. For text and objects this is not enough. The evidence:

| Source | Scenes | Result |
|---|---|---|
| RAP ([2602.19753](https://arxiv.org/abs/2602.19753)), importance, 2,100 weights | 10 | Beats all hand-made scores it was tested against |
| LitePT-S on ScanNet, semantic labels | 12, 60, 120, 240, 1,201 | 27.3, 50.6, 63.1, 67.3, 76.5 mIoU |
| SceneSplat on splats, text match (learning curve in SceneSplat++) | 280, 906, 2,107, 3,503 | ScanNet++ 16.8, 23.8, 27.8, 28.4. ScanNet200 10.8, 11.8, 14.3, 16.5 |
| Chorus on splats | 100 extra scenes of the target kind | +2.7 points |

The LitePT curve reaches 88% of its final score with 240 scenes. The SceneSplat curve is the only one we found for splats, and it still rises at 3,503 scenes. Both measure meaning, not geometry. Our labels are more local, and every splat has one, so they should need fewer scenes (inferred). We check it: train with 40, 80 and 160 Wanderland scenes for 3,000 steps each. If the last doubling gains less than 2%, 100 scenes are enough. If not, use all 160. New kinds of capture matter more than more of the same: 100 Wanderland scenes already hold about 190 million labelled splats.

For the object and text trunk only uCO3D is large enough: 170,000 videos with captions. Start with 5,000 to 10,000 objects (37 to 74 GB of splats).

**How to load only a part of uCO3D.** The splats lie in zip files, sorted by 55 super-categories. The smallest zip of each super-category adds up to 75.5 GB, the smallest zips of 20 super-categories to 16.3 GB. One object needs only about 7.4 MB, so we would read single objects out of the zips with range requests (our idea, not tested). The file with all cameras is another 4.9 GB. Use the videos on the list `set_lists_static-categories-accurate-reconstruction`, and drop bad ones with the quality scores in the metadata.

**Does the 8-bit storage of uCO3D matter for the labels?** No, if the labels are computed from the same decoded file that the network reads. gsplat 1.3.0 stores positions with 16 bits after a log step, sizes, rotation, opacity and base colour with 8 bits, and the other SH numbers with 65,536 clusters of 6 bits. The largest errors are about 3% in size, under 1 degree in rotation and under 1% in colour (estimate from the code and usual value ranges). The loss in the picture is small too: the gsplat page names 29.18 dB before and 28.65 dB after, for 1 million splats. The danger is another one: the network can learn the 8-bit steps as a sign for "this is an object circled by a camera". So we add noise of half a step when loading uCO3D, and we round the numbers in 30% of the scene samples (5.5). The depth maps of uCO3D are not usable as truth: they come from a depth network and "do not achieve strict pixel-wise consistency".

**Rule for Wanderland: real photos are the targets, the splats are only inputs.** The card does not say how the splats were trained. The paper does (section 3.3 and appendix B): new views were rendered, cleaned with Difix3D+ and "added back into the training set". In the public training code this step is a switch, and it is off by default. So we cannot tell it for a single file, and we treat every file as if it had this step.
- **Seen and importance:** only the cameras of real photos count, never a generated, random or sampled view. Take the poses from `sparse/0` with a field of view of 120 degrees, as in the paper. The released photos show only the inner 90 degrees. Masked pixels do not count. A splat that exists only because of a generated view gets the label "not seen", and that is right.
- **Broken:** from the laser points or from damage that we add. Never from a generated view.
- **Normals:** from the laser points.
- **Photo tests:** on the real photos in `nvs_split/val.txt`.
- **Which photos trained the file?** The public code has a profile `full_train`, "Final export only (maximize training views)", that also trains on the photos in `val.txt`. The card does not name the profile. So we measure it per scene: PSNR on 30 photos of each list, with the masks. In the paper, held-out photos score 20.37 dB near the path and 17.92 dB away from it. If `val.txt` is more than 1.5 dB worse than `train.txt` (our own threshold), it was not used: count only `train.txt`, and the photo test is fair. If not, count both lists, and use the scene for no photo test.

**The scene tags of Wanderland.** The public list of scenes has quality tags. The card calls them "optional". It does not define them and does not say who set them, so we take the meaning from the names (inferred). Only the 293 scenes of version 1 have tags.

| Tag | Scenes | What we do |
|---|---|---|
| `pose_scale` | 5 | Leave out for all heads and tests |
| `bad_mask` | 7 | Leave out for all heads and tests |
| `nvs_split_assignment_error` | 48 | Leave out for seen, importance and photo tests. Broken and normals would be fine |
| `nvs_missing_test_trajectory` | 14 | Train on them. No photo test |
| `poor_scene_selection_coverage` | 49 | Train on them: they show how badly seen splats look. No photo test |
| `blur_exposure` | 74 | Train on them, but take no "blur blob" label from their photos. No photo test |
| `color_artifact` | 16 | Train on them now. Leave out later for base colour and for the object vector |
| `low_frame_rate` | 26 | Train on them |
| `floaters` | 69 | Train on them. The tag is not a label, because it does not say where. Good for the scene test in section 6 |
| `holes` | 39 | Same as `floaters` |
| `instruction_placeholder`, `navmesh_segmentation` | 42 and 1 | Ignore. They are about navigation |

To keep it simple, the first runs leave out the first three tags for all heads. **That leaves 234 scenes with a finished splat, photos, cameras and laser points:** 59 with floaters, 35 with holes (11 have both), 58 with blur, 43 with poor coverage, 69 without a quality tag. The 42 scenes of version 2 have a mesh, but no flat photos and no `sparse/0`. They come later.

### 5.8 Steps, batch, GPU, memory, cost

- **Recipe:** AdamW, learning rate 1e-3 with one warm-up and cosine decay, weight decay 0.05, gradient clip 5, drop path 0.2, averaged weights (0.9995), mixed precision. This follows PhasorPT, which trains on one GPU.
- **Steps:** 25,000 with 800,000 splats. On average every splat is read about 30 times.
- **Memory for training:** 800,000 splats give about 350,000 voxels. The 27 gathered neighbours of one fine convolution need 0.6 GB. We recompute them in the backward pass. Sum 6 to 12 GB (estimate; LitePT-S with 703K points needs 10.4 GiB). An A10 with 24 GB is enough.
- **Memory and time for use:** 1M splats, or about 450,000 voxels, need about 3 to 4 GiB and 0.3 s on an RTX 4090 (scaled from the FlexPT table).
- **Time per step:** 0.3 to 0.5 s on an A10. Scaled from LitePT-S on an A40 (75 ms for one ScanNet crop) and on an RTX 5090 (379 ms for 703K points), with room for the slower plain torch code. Measure 200 steps first and set the number of steps from that.

| Job | GPU | USD (estimate) |
|---|---|---|
| Labels for 180 Wanderland scenes (160 for the learning curve, 20 locked), 35 s each | A10, about 1.8 h | 1.8 |
| Labels for 1,300 uCO3D objects, 100 views each, and 15 SplatPipe captures | A10, about 0.6 h | 0.6 |
| Own fits: 50 BlendedMVS (10 of them locked) and 20 TartanAir, 7,000 steps | A10, 4.7 to 7 h | 4.7 to 7, once for all splat models |
| Pilot, 5,000 steps (labels are in the rows above) | A10, 0.4 to 0.7 h | 0.4 to 0.7 |
| Learning curve, 3 runs of 3,000 steps | A10, 0.8 to 1.3 h | 0.8 to 1.3 |
| **Full training of the shared trunk** | A10, 2.1 to 3.5 h | **2 to 3.5** |
| Single networks as a test, 4 runs of 5,000 steps | A10, about 1.5 h | 1.5 |

So pilot, learning curve and full training cost about 3 to 5.5 USD, the test with single networks 1.5 USD more, and the shared data set 7 to 9.5 USD once. Not in the table: splats for the test sets, about 2 to 3 USD once for 16 scenes with two training tools (estimate). **Start without own fits:** see 5.10.

**Frozen:** gsplat for the labels, and the teachers of the second trunk. Nothing in the trunk is frozen, because it starts from random weights.

### 5.9 Can it run in a browser?

**Yes, with work.** PhasorPT proves it: 22.6M weights, WebAssembly and WebGPU, up to 4 million points, about 77 MB download with the first scene. It needs a recent Chrome or Edge. Its authors recommend a dedicated graphics card.

**What blocks a direct ONNX export of LitePT:** the sparse convolution, the flash attention call, and `argsort`, `unique` and `segment_csr`. The maintainer says the same in [issue 30](https://github.com/prs-eth/LitePT/issues/30). ONNX Runtime Web 1.31.1 (MIT) has ScatterElements, ScatterND, GatherElements, TopK and RotaryEmbedding for WebGPU in its source. It has no Unique, NonZero or Sort.

**Our way:** compute voxel keys, sorting and neighbour tables outside of the network, in WebAssembly or in a compute shader. The network then only sees gather, matrix product, fixed windows of attention and scatter. A second limit is memory: WebGPU allows 128 MiB per binding by default, and 1M splats with 32 numbers in 32 bits need just that. Use 16-bit numbers or tiles. The 7.0M network is a 14 MB download in 16 bits, the 3.9M one 8 MB.

### 5.10 Smallest first version

This is the pilot. It uses only finished splats from Wanderland, uCO3D and SplatPipe, so it can start before any own fit exists.

- **Training data:** 40 Wanderland scenes (16 without a quality tag, 8 with `floaters`, 4 with `holes`, 6 with `poor_scene_selection_coverage`, 6 with `blur_exposure`), 300 uCO3D objects (6 from each of 50 super-categories) and 11 SplatPipe rooms and buildings.
- **Locked data:** 10 Wanderland scenes (5 without a quality tag, 3 with `floaters`, 2 with `holes`), 30 uCO3D objects (6 from each of the other 5 super-categories) and 4 SplatPipe captures (2 laser rooms, 1 laser building, 1 video room).
- **How to pick:** take the 234 scenes of 5.7, sort them by the MD5 sum of `scene_id`, and use the first ones of each group. A scene with several tags goes to the first group that fits, in the order floaters, holes, coverage, blur. Locked scenes must not have the tags for blur, poor coverage or a missing test path. Put the scenes for the scene test of section 6 aside first. For uCO3D, use the same rule with the video name, only on the list of accurate videos. If a super-category has too few of them, take more from the others.
- **Heads:** seen (66 outputs), importance (3), broken (4) and normal (3), so 76 outputs on the 7.0M trunk. No base colour, no ambient occlusion, no object vector.
- **Labels:** seen and importance from the real training cameras of all three sources. Broken from the laser points of Wanderland, and from added damage on all sources. "Blur blob" only from added damage. Normals only from the laser points of Wanderland.
- **Training:** 5,000 steps of 800,000 splats, with the recipe of 5.8, the crops of 5.3 and the augmentation of 5.5. Share of splats: 60% Wanderland, 30% uCO3D, 10% SplatPipe. Half of the uCO3D crops are centred on the background.
- **Download:** 24 GB of splats from Wanderland plus its laser points, 2.4 GB of splats from uCO3D plus 4.9 GB for its cameras, at most 19 GB from SplatPipe. For Wanderland, photos are needed only for the locked scenes and for the check of the two photo lists.
- **Cost:** labels 0.8 h, training 0.4 to 0.7 h, tests 0.3 h, all on an A10. Together 1.5 to 1.8 USD (estimate).
- **Order of work:** (1) Reader and files for the format test. (2) 200 steps to measure the speed. (3) Labels for 5 scenes, drawn in colour and checked by eye. Render their training photos too: below 15 dB, the splat and the cameras do not fit together. (4) All labels. (5) Training. (6) Tests and kill rule of section 6. (7) Only then the learning curve, the own fits and the full run.
- **If the released files were also trained on `val.txt`** (check in 5.7): then the test for "seen" has no fair photos. Fit the 10 locked Wanderland scenes again, only from the photos in `train.txt`, for about 1 USD more (estimate). The test for importance stays fair, because all methods delete splats from the same file.
- **What it can show:** a clear answer for seen and importance. For broken and normals only a first look, because rooms with exact depth are missing.

## 6. Evaluation

**Locked data, split by place:** 20 Wanderland scenes, 10 BlendedMVS scenes, 4 SplatPipe captures, 100 uCO3D objects from 5 super-categories that training never sees. The locked data of the pilot is part of it. The lists of Wanderland and SplatPipe do not say if two captures show the same place, so look at the photos before you lock them. **Test only:** Eyeful Tower, Mip-NeRF 360, Zip-NeRF. Splats for the test sets are made with two different training tools.

| Head | Metric | Baselines that can be run | Clear win |
|---|---|---|---|
| Seen | Rank correlation (SRCC) between predicted trust of a view and its true PSNR | Centroid rule, geometric rule, training cameras as upper limit | At least 0.45, and 0.10 above the best rule. In Splat2View, on other data: geometric 0.19, centroid 0.33, network 0.55, true traces 0.67 |
| Importance | PSNR after keeping 50%, 30% and 10% of the splats, no refinement | PointSplat rule: 0.3 z(opacity) + 0.7 z(volume) ([MIT](https://github.com/anhthuan1999/pointsplat)). LightGaussian score, own code. RAP-style MLP that we train. [RAP](https://github.com/yyyykf/RAP) itself has no licence, comparison only | At least 0.5 dB at 30% kept |
| Broken | Average precision per class. PSNR on real photos after deleting flagged splats | Floater filter of [SplatTransform](https://github.com/playcanvas/splat-transform) (`--filter-floaters`, MIT), statistical outlier rule, opacity and size limits | 1.5 times the average precision. PSNR drop below 0.05 dB |
| Normal | Median angle error | Shortest axis, plane fit on neighbours | 20% smaller error |
| Base colour | Error against true material | First colour coefficient as it is | 20% smaller error |
| Ambient occlusion | Error against ray tracing | Rays in an opacity grid | Must be better at the same time budget |
| Object vector | Overlap with the true object after one click | Region growing by colour and distance | 0.10 higher |

**Untrained start:** the same network with random trunk and trained heads. It shows what training of the trunk adds.

**Shared or separate test:** four single networks with 3.9M weights, 5,000 steps each, on the data of the pilot. They are compared with the shared trunk of the pilot.

**Scene test for the broken head, with the tags of Wanderland.** This is cheap: it needs only the `3dgs.ply` files of scenes that training never saw.
- **Score of a scene:** for `floaters`, the share of predicted importance that lies on splats flagged as floater. For `holes`, the share of splats flagged as next to a hole.
- **Number:** AUROC, the chance that a tagged scene scores higher than a scene without a quality tag.
- **Baselines:** the same score from the filter of SplatTransform, from the outlier rule and from the untrained network. Also the plain number of splats, because large scenes may simply get more tags.
- **Good:** 0.75 or more, and 0.10 above the best baseline. With 35 scenes on each side the standard error is 0.06, with 20 against 35 it is 0.07 (own calculation). Smaller differences mean nothing.
- **Put aside before any training:** at least 35 scenes with `floaters`, 20 with `holes` and 35 without a quality tag, the locked scenes included. The scenes that 5.7 leaves out can be used here. Then 162 good scenes remain for training.
- **Limits:** one word for a whole scene, no published definition, we do not know who set the tags, and a scene without a tag may still have floaters. So this is a warning light and not part of the kill rule.

**Pilot, 1.5 to 1.8 USD:** data, heads and steps are in 5.10.

**Kill rule.** After the pilot, stop the trunk if both are true: importance is less than 0.3 dB better than the RAP-style MLP at 30% kept, and "seen" is less than 0.05 better than the best rule. Then ship the rules and the small MLP. After the full run, every head that misses its clear win is replaced by its untrained rule.

## 7. Risks and open questions

1. **Our splats may not look like user files.** Wanderland starts from laser points and, by its paper, was trained with generated views. uCO3D has 8-bit numbers. User files come from many tools, often edited or compressed. Postshot, for example, trains with anti-aliasing by default, and no source in 5.7 says that it did. The list and the format test in 5.1 cover the formats, but not the tools. Test on splats from several tools early.
2. **The trunk may not beat simple rules.** RAP gets far with 2,100 weights. The PointSplat rule beats LightGaussian on ScanNet++ but loses on Replica when only 10% is kept (17.6 against 20.3 dB). So rules are strong but not stable, and that gap is our chance.
3. **Sharing may hurt normals.** See 5.6. The test is planned.
4. **Speed of the plain torch convolution: settled.** The rule was to train with spconv if ours is more than 2 times slower. A whole training step is only 1.14 to 1.15 times slower, so we train with our own.
5. **Licence of the Wanderland splats.** The card says Apache-2.0. But the paper says that Difix3D+ helped to make them, and its licence says "only may be used or intended for use non-commercially". We use the splats only as inputs, and no generated picture is ever a target. A person must decide if this is enough before we ship weights. If not, we fit 120 scenes again from the real photos, for about 8 to 12 USD (estimate, same rate as our other fits).
6. **Few real rooms.** Only 15 from SplatPipe have a finished splat, 21 have poses, and the poses are rough. TartanAir rooms are synthetic.
7. **Far background.** One unit `u` fits the dense part. Far splats are alone in their voxels until the coarse stages. If they score badly, let large splats enter at stage 1 or 2.
8. **"Broken" has no public benchmark.** We found no labelled set for floaters, spikes and blobs per splat. The tags of Wanderland only help per scene.
9. **Not found:** number of training scenes and network size of TraceNet, memory of VINO at 1M points, share of indoor scenes in the released Wanderland set, a definition of its scene tags, who set these tags, the training settings of each released file (Difix3D+, `full_train`, field of view), a source for the limit of 250,000 splats per uCO3D object that we heard of, and what the new uCO3D folder `vggt_omega_anno` contains.

## 8. Sources

All read on 2026-12-24.

- LitePT: [paper](https://arxiv.org/abs/2512.13689), [code and LICENSE](https://github.com/prs-eth/LitePT), [weights](https://huggingface.co/prs-eth/LitePT), [issue 30](https://github.com/prs-eth/LitePT/issues/30)
- Point Transformer V3: [paper](https://arxiv.org/abs/2312.10035), [code, licence, benchmark page](https://github.com/Pointcept/PointTransformerV3), [Pointcept](https://github.com/Pointcept/Pointcept)
- Volt: [paper](https://arxiv.org/abs/2604.19609), [code](https://github.com/YilmazKadir/Volt), [weights](https://huggingface.co/KadirYilmaz/Volt)
- JPT: [paper](https://arxiv.org/abs/2612.11389), [code](https://github.com/octree-nn/jpt)
- FlexPT: [paper](https://arxiv.org/abs/2612.07476), [repository](https://github.com/Ben-Lau1/FlexPT)
- PhasorPT: [paper](https://arxiv.org/abs/2611.37160), [page and browser demo](https://phasorpt.github.io/)
- Chorus: [paper](https://arxiv.org/abs/2512.17817), [code](https://github.com/GaussianWorld/Chorus), [weights](https://huggingface.co/SceneSplatPro/Chorus)
- SceneSplat: [paper](https://arxiv.org/abs/2503.18052), [weights](https://huggingface.co/GaussianWorld/SceneSplat_checkpoint). SceneSplat++: [paper](https://arxiv.org/abs/2506.08710)
- GaussianRenderFormer: [paper](https://arxiv.org/abs/2611.05593), [code](https://github.com/SVLwoof/gaussianformer), [weights](https://huggingface.co/shahafvl/gaussianformer)
- VINO: [paper](https://arxiv.org/abs/2611.07176), [code](https://github.com/AdrianKruse/VINO), [weights](https://huggingface.co/adrkruse/VINO)
- Utonia: [paper](https://arxiv.org/abs/2603.03283). Concerto: [paper](https://arxiv.org/abs/2510.23607). Sonata: [paper](https://arxiv.org/abs/2503.16429)
- Splat2View: [paper](https://arxiv.org/abs/2612.16209)
- SplatFormer: [paper](https://arxiv.org/abs/2411.06390), [code](https://github.com/ChenYutongTHU/SplatFormer)
- PointSplat: [paper](https://arxiv.org/abs/2604.09903), [code](https://github.com/anhthuan1999/pointsplat)
- RAP: [paper](https://arxiv.org/abs/2602.19753), [code](https://github.com/yyyykf/RAP)
- PoinTTT: [paper](https://arxiv.org/abs/2611.29059). SplatAnything: [paper](https://arxiv.org/abs/2611.08264). Unified splat representation: [abstract](https://arxiv.org/abs/2509.22917)
- Multi-task: Standley et al. [paper](https://arxiv.org/abs/1905.07553), MTPano [paper](https://arxiv.org/abs/2602.05330)
- Data: Wanderland [set](https://huggingface.co/datasets/ai4ce/wanderland), [paper](https://arxiv.org/abs/2511.20620), [code](https://github.com/ai4ce/wanderland), [download guide](https://github.com/ai4ce/wanderland/tree/main/download), [trainer with the Difix3D+ switch](https://github.com/ai4ce/wanderland/blob/main/reconstruction/gsplat/examples/simple_trainer.py) and [loader with the split profiles](https://github.com/ai4ce/wanderland/blob/main/reconstruction/gsplat/examples/datasets/colmap.py), uCO3D [code](https://github.com/facebookresearch/uco3d), [set](https://huggingface.co/datasets/facebook/uco3d) and [paper](https://arxiv.org/abs/2501.07574), [SplatPipe](https://huggingface.co/datasets/akimanje/SplatPipe-3DGS-DataSets), [Difix3D+ licence](https://raw.githubusercontent.com/nv-tlabs/Difix3D/main/LICENSE.txt)
- File formats: [SplatTransform, README and LICENSE](https://github.com/playcanvas/splat-transform), its [command line](https://github.com/playcanvas/splat-transform/blob/main/src/cli/index.ts) and [writer code](https://github.com/playcanvas/splat-transform/blob/main/src/lib/write.ts), [anti-aliasing](https://developer.playcanvas.com/user-manual/gaussian-splatting/building/anti-aliasing/), [SPZ](https://github.com/nianticlabs/spz), [SOG](https://developer.playcanvas.com/user-manual/gaussian-splatting/formats/sog/), [streamed SOG](https://developer.playcanvas.com/user-manual/gaussian-splatting/formats/streamed-sog/), [PLY](https://developer.playcanvas.com/user-manual/gaussian-splatting/formats/ply/), [KHR_gaussian_splatting](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_gaussian_splatting/README.md), [antimatter15/splat](https://github.com/antimatter15/splat), [GaussianSplats3D](https://github.com/mkkellogg/GaussianSplats3D), [compression page of gsplat 1.3.0](https://raw.githubusercontent.com/nerfstudio-project/gsplat/v1.3.0/docs/source/apis/compression.rst)
- Tools: [gsplat](https://github.com/nerfstudio-project/gsplat), [gsplat speed table](https://docs.gsplat.studio/main/tests/eval.html), [spconv](https://pypi.org/project/spconv/), [flash-attn](https://pypi.org/project/flash-attn/), [torch-scatter wheels](https://data.pyg.org/whl/), [ONNX Runtime Web](https://www.npmjs.com/package/onnxruntime-web), [its WebGPU provider source](https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/core/providers/webgpu/webgpu_execution_provider.cc)
