# Splat to dataset

One finished 3DGS file in. Cameras, images, depth, normals and masks out, in COLMAP and Nerfstudio layout.
Status: design of 2026-12-24. The camera picker and the data set folder of sections 5.1 and 5.2 are built and measured, without the network of section 5.3. The results are in section 5.8. How to call the picker: [docs/camera-picker.md](../docs/camera-picker.md). The folder and the proofs: [models/splat_to_dataset](../models/splat_to_dataset/README.md).

How to read the claims: numbers with a link were read in that source on 2026-12-24. "(measured)" marks what we ran ourselves on 2026-12-24 and 2026-12-26. "(inferred)" marks our own conclusion or estimate. Do not compare numbers from two different papers.

## 1. Decision

- **Build on:** a camera picker that needs no training, made of gsplat (Apache-2.0), the direction coverage of COVER (code MIT), counted per surface cell instead of per splat, one voxel grid of our own for cleaning and free space, and GeoCalib as the judge of the up direction (code Apache-2.0, weights CC BY 4.0: commercial use is fine, with credit). Refining all cameras together is the idea of the Camera Splatting paper. We do it by exchanging whole cameras, in our own code.
- **Train ourselves:** one small point network (LitePT-S, 12.7M weights, MIT code, random start). It reads a finished splat and predicts, for each splat, how much it was photographed, from which directions and from how far. The idea comes from Splat2View (10 Dec 2026), which has no public code.
- **Why:** the best cameras stand close to where the photographer stood. The file does not say where that was. Simple rules rank views badly (rank correlation with the true view quality 0.19 to 0.33), a network does it much better (0.55). Nobody has yet measured whether this also gives a better retrained splat, so we ship the untrained picker first and add the network only if it wins on real photos.

## 2. Candidates

| Method | Date | Link | Key numbers | Code and weights | Licence | GPU memory and time |
|---|---|---|---|---|---|---|
| **Splat2View** (starts from a finished splat only) | 10 Dec 2026 | [2612.16209](https://arxiv.org/abs/2612.16209) | 27 unseen indoor scenes (Replica, HSSD), 5,375 views. Rank correlation with true view quality: network 0.545, centroid rule 0.327, MANIQA 0.260, geometry rule 0.189. PSNR of the best 10% of views: 32.63, against 28.40, 28.18 and 26.30. Oracle 33.45 | None found | No code, so no licence. Trained mostly on scans that we may not use | 6.9 ms per view. Training cost: could not check |
| **Camera Splatting** (all cameras optimised together) | v2, 3 Sep 2026 | [2509.15677](https://arxiv.org/abs/2509.15677) | New 3DGS trained only on renders. Rooms, 300 views: 29.09 / 29.79 / 39.30 / 33.22 dB, random 23.22 / 23.84 / 38.27 / 31.76. Objects, 50 views, close test views: together 27.22, together without the extra weight for shiny surfaces 26.49, one by one 24.41, farthest view 25.91 | None found | No code | About 1 minute on RTX 4090, also for 300 views |
| **COVER** (called CONVERGE in its tables) | 6 Apr 2026, CVPR 2026 | [2604.05259](https://arxiv.org/abs/2604.05259) | 15 real scenes, PSNR / SSIM / LPIPS: COVER 22.12 / 0.71 / 0.20, random 21.80 / 0.70 / 0.21, FisherRF 21.04 / 0.68 / 0.25 | [nbv_gym](https://github.com/chengine/nbv_gym), last push 14 Nov 2026, no weights needed | MIT: "to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies" | 3.5 s for more than 300 candidates (FisherRF 23.9 s) |
| **FreeScale** (free cameras in a 3DGS scene) | 12 Apr 2026, CVPR 2026 | [2604.10512](https://arxiv.org/abs/2604.10512) | Extra rendered views as training data for a view synthesis network: 17.75 to 19.11 dB. Without the certainty grid 17.86 | [Code](https://github.com/mvp-ai-lab/FreeScale), last push 17 May 2026 | Badge says MIT, but there is no licence file: comparison only. Needs the training cameras | About 226 s per scene |
| **ExploreGS** (virtual cameras found inside the splat) | 8 Aug 2025 | [2508.06014](https://arxiv.org/abs/2508.06014) | Nerfbusters scenes: per-splat direction coverage 16.29 dB, voxel coverage 15.82, FisherRF 15.77 | [Code](https://github.com/minsu1206/ExploreGS), last push 17 May 2026 | "Gaussian-Splatting License" (Inria), non-commercial: comparison only | Not found |
| **Genetic frame selection** (tiny learned chooser) | 28 Sep 2026 | [2609.35573](https://arxiv.org/abs/2609.35573) | 5,505 weights. DL3DV, 30 views: 21.44 dB, COVER 20.21, random 18.57. On another kind of capture (7-Scenes) only 19.28 against 19.19 | None found | No code | Not found |
| **Photometric uncertainty per splat** (for trust masks) | v2, 10 Jul 2026, ECCV 2026 | [2603.22786](https://arxiv.org/abs/2603.22786) | Mip-NeRF 360, error ranking (AUSE, lower is better): 0.328, FisherRF 0.708 | [Code](https://github.com/Chumsy0725/3DGS-Uncertainty), last push 26 Aug 2026 | Inria "Gaussian-Splatting License", non-commercial. The maths is simple to write again | About 13% on top of splat training |
| **GS2Mesh** (depth from rendered stereo pairs) | v2, 17 Jul 2024 | [2404.01810](https://arxiv.org/abs/2404.01810) | DTU surface error: 0.68 mm, plain 3DGS blended depth 1.96 mm, 2DGS 0.80 mm | [Code](https://github.com/yanivw12/gs2mesh), last push 23 Nov 2025 | No licence file: comparison only. The idea is easy to rebuild | Not found |

### Answers to the five questions

**1. Cameras from the splat alone.** No published method does the whole job with code. Four findings:
- Coverage beats uncertainty when you choose views. COVER beats FisherRF by 1.1 dB. ExploreGS sees the same. In VCURF, choosing by the true error gives 20.18 dB and choosing by a consistency score gives 20.38 dB, so "bad render" and "useful view" are not the same thing.
- Placing all cameras together beats adding them one by one (27.22 against 24.41 dB in Camera Splatting).
- Views near the original cameras are the safe choice. SMERF, trained only on renders of a frozen teacher, loses 1.44 dB when the photographer's rays are not jittered. It also says that free random rays give "poor reconstruction quality as many such rays originate from inside of objects or walls".
- Where the cameras stand matters more than the order in which we pick them. [Beyond the Captured Views](https://arxiv.org/abs/2612.32675) (20 Dec 2026) tested this with photos plus splat renders, for textures on a mesh. Extra views inside a gap beat extra views near the photos by 1.0 to 2.0 dB, measured on real photos of that gap. In a synthetic test with a badly damaged splat, the gap views were 1.06 dB worse. Random and carefully planned cameras in the same zone were equal within the noise (+0.07, -0.12 and +0.12 dB). So finding the right zone is the job of our network. A simple choice inside the zone may be enough, and we test that (section 6).

**2. What a small network adds.** For ranking views the gain is large and published: 0.545 against 0.327 for the best rule without training cameras, and 4.2 dB better top views. For retraining a splat, nobody has published a number. Two warnings: the tiny chooser gains 1.2 dB on data like its training data, but only 0.1 dB on another kind of capture. DUET (21 Dec 2026, moving scenes) writes that "score-based view selection does not yet improve whole-image PSNR over the other policies".

**3. Depth, normals, trust.**
- Depth from an ordinary splat: blended (expected) depth is the weakest. Median or first dominant surface is better: 2DGS on DTU 0.83 mm (median) against 0.94 mm (expected), MatchGS reprojection error 0.0203 (dominant) against 0.0293 (blended). It is not fully settled: PGSR warns of "disk-aliasing" in median depth, and on Tanks and Temples expected depth won after extra multi-view training (F1 0.47 against 0.41).
- The best published result for an ordinary splat is stereo matching on two renders side by side (GS2Mesh, 1.96 to 0.68 mm).
- Trust needs two maps, not one. DUET shows that "was this photographed" and "will this look wrong" are different signals. The support score finds pixels that were never photographed with AUROC 0.85 to 0.91, an error score only with 0.52 to 0.66. For ranking render error it is the other way round. DUET measured this on moving scenes, with the training cameras given. We must measure it again on still scenes.

**4. Who trained on renders, and what was lost.**

| Work | Setup | Result |
|---|---|---|
| [SMERF](https://arxiv.org/abs/2312.07541) | Student sees only renders of a frozen Zip-NeRF, jittered real cameras | 27.28 dB, teacher 27.37 (large scenes). Mip-NeRF 360: 27.98, teacher 28.78 |
| [RadSplat](https://arxiv.org/abs/2403.13806) | Splat trained on Zip-NeRF renders at the real cameras | 26.17 dB, same method on the photos 25.79 |
| [GS2Mesh](https://arxiv.org/abs/2404.01810) | Multi-view stereo on splat renders instead of photos, same cameras | F1 85.59, on photos 81.14 (MobileBrick, 5 mm) |
| [NeRF and GS, there and back](https://arxiv.org/abs/2405.09717) | NeRF trained on splat renders at the real cameras | 0.1 to 3.8 dB better than the NeRF on photos, 4 scenes |
| [MEGA](https://arxiv.org/abs/2610.01707) | Object splat, 216 rendered views, ground direction estimated | Mask mIoU 91.5, 2DGS on photos 86.8. More views gave little |
| [TRELLIS](https://github.com/microsoft/TRELLIS) | Small splat refitted on 100 renders of the big one, 2,500 steps | Function exists but is not used "for the unsatisfactory performance". No number given |
| [COVER, appendix](https://arxiv.org/abs/2604.05259) | Splat trained with extra renders of another splat | Without any real photo it "destabilizes training" |
| [SplatTok, Tables 1 and 2](https://arxiv.org/abs/2611.32202) | Compact splat model (HAC++) trained only on renders of a finished splat, at its real cameras | Real held-out photos, Mip-NeRF 360: 26.96 dB. The finished splat has 27.49, HAC++ trained on the photos 27.60 (file 18 MB instead of 15 MB) |
| [SplatQ](https://arxiv.org/abs/2610.13503) | Splat thinned to 10%, then tuned only on renders of the full splat, at its real cameras | Mip-NeRF 360: 26.69 dB, tuned on the photos 27.07 |
| [Beyond the Captured Views](https://arxiv.org/abs/2612.32675) | Mesh texture trained on photos plus up to 300 splat renders | 1.1 to 1.7 dB better than photos alone, in a sector whose photos were left out |

So renders are good training data when the cameras are the real ones (loss about 0 to 0.8 dB). The two tests closest to ours lose 0.64 dB (SplatTok) and 0.38 dB (SplatQ) against the same training on photos. Against the finished splat, the first one loses 0.53 dB. With cameras chosen from the splat alone, **no paper reports the loss**. That is the number we will publish.

**5. Baselines we can run.** See section 6.

## 3. Why the others lost

- **FisherRF**: loses to random cameras in COVER (21.04 against 21.80 dB), and its rasterizer is Inria non-commercial.
- **Conformal 3D-GS** (9 Dec 2026): needs held-out photos of each scene. The public repository holds only a licence file (AGPL-3.0), no code.
- **QuantileGS** (16 Nov 2026): needs the photos of the scene to fit its error values. Inria non-commercial.
- **VCURF** (2 Oct 2026): works from the splat alone and marks bad pixels well. It does not choose cameras, and no code was found. We use the idea as one trust signal.
- **DUET** (21 Dec 2026): needs training cameras and moving scenes. We take its main lesson, two separate trust maps.
- **GAVIS** (28 May 2026): very strong direction-aware visibility, but computed from known cameras. It confirms our training target (adding visibility to Fisher selection: 20.73 to 24.70 dB).
- **PRIMU** (Aug 2025): needs training views. Its main code sits on the Inria code base.
- **TrustGS** (2 Dec 2026): colour variance of the blend alone ranks bad pixels no better than an edge filter (0.566 against 0.541).
- **AGILE-GS, LiTe-GS, 2D GauSS-MI, MAGICIAN, PULSE**: choose the next photo during a live capture. They have no answer for a finished file.
- **GAPS**: makes extra views with a diffusion model for sparse photo sets. Needs the photos.
- **SplaTraj, CapFrame, SAGO**: move a camera by text or by a prompt view. No coverage goal. SplaTraj scores below a plain geometry rule in Splat2View (24.39 against 24.52 dB).
- **R3-RECON**: needs the live capture statistics.
- **MatchGS**: samples cameras around the training cameras. Its code link gives 404. We reuse its simple render check.
- **LightGaussian, Distilled-3DGS, RouteBridge**: distil with the real cameras or photos at hand.
- **SplatTok** (v2, 26 Nov 2026) and **SplatQ** (v2, 19 Nov 2026): they train on renders of a finished splat, but both keep its real training cameras. They give us the reference number, not a camera method.
- **AnyGS2Mesh** (3 Sep 2026): 0.668 mm on DTU, slightly better than GS2Mesh, but code only "upon acceptance" and trained on scans that we may not use.
- **PGSR, 2DGS, RaDe-GS, GOF**: better depth, but the splat must be trained their way. Our users bring ordinary splats.
- **MANIQA and other image scores without reference**: weak on splat renders (0.260), slow, and the common package is non-commercial.
- **Depth network alone** (for example DA3MONO-LARGE): scale and layers do not fit the splat. Good only as a second opinion.

## 4. Search to beat the winner

All on 2026-12-24. "Listing" means the arXiv search page, abstracts, newest first, always together with "Gaussian Splatting".

| Query | Result |
|---|---|
| Listing: "without training images" | 0 papers |
| Listing: "training cameras", "virtual cameras", "viewpoint selection", "camera placement" | 9, 17, 9 and 3 papers. None recovers cameras from a finished splat |
| Listing: "view selection", "next best view", "camera trajectory", "free space" | 36, 19, 47 (42 read) and 7 papers. Only Splat2View starts from a finished splat alone |
| Listing: "view selection", only Nov and Dec 2026 | 8 papers. Only Splat2View fits |
| Listing: distillation, "data-free", "pseudo views", "original images", "training-free" | All need the photos or the training cameras, except NanoGS, which only thins out a splat |
| Listing: "synthetic dataset" with rendering, "pre-trained 3DGS", "median depth", "depth rendering" | Gave MatchGS, MEGA and GaugeLock-GS. None measures a retrained splat in dB |
| Listing, words in the abstract: "virtual views", "view planning" | 5 and 5 papers. None starts from a finished splat |
| Listing, words in the abstract: "camera placement" or "camera distribution" or "camera sampling" | 8 papers. Only VCURF works on a finished model, and it does not choose cameras |
| Listing, words in the abstract, since 1 Oct 2026: "re-rendering" or "rendered views" or "training trajectory" | 24 papers. SplatTok trains on renders of a finished splat, but at its real cameras |
| Listing: "renderability" (the site ignored the word and listed all 2,378 splatting papers) | The 42 newest read, 15 to 22 Dec 2026. None does this job. Gave [2612.32675](https://arxiv.org/abs/2612.32675) |
| Web: retrain a splat from rendered views of an existing splat without original images | Nothing direct |
| Web: a tool that turns a finished `.ply` into a COLMAP data set | No ready tool. [2508.07483](https://arxiv.org/abs/2508.07483) placed circles of cameras by hand in Blender. Renders close to the original cameras had "negligible noise", renders further away "significant noise" |
| GitHub: a tool that turns a finished splat into a COLMAP data set | None found. splat-transform renders single views but writes no depth, normals or COLMAP files |
| GitHub: "gaussian splat to colmap", "splat to dataset gaussian", four similar queries | 105, 23 and 0 repositories. The 8 newest of each list go from photos, video or meshes to COLMAP, none from a splat |
| GitHub: code of Splat2View and Camera Splatting | None found |

Result: nobody publishes the full chain "finished splat, chosen cameras, renders, new splat, dB on real photos". The winner stands.

## 5. Plan for our own version

### 5.1 Inputs and outputs

**Input:** one `.ply` (other splat formats go through splat-transform first). Nothing else.

**Output:** one folder.
- `images/` PNG, `depths/` (median depth, 16 bits, 0 where it is not safe), `depths_expected/` (mean depth), `normals/`, `masks/` (white where something solid is).
- `sparse/0/` with `cameras`, `images`, `points3D` for COLMAP, and `points.ply`. The points come from the depth, only where at least two photos agree within 1%.
- `transforms.json` for Nerfstudio, with `file_path`, `depth_file_path`, `mask_path`, `ply_file_path`.
- `report.json` with the up direction and how sure it is, the scale as unknown, the covered shares, the share of pixels with a safe depth, the warnings, and the command for Nerfstudio.
- `trust/`, two soft maps for support and error, comes with the network of section 5.3.

**Trap:** by default Nerfstudio turns, moves and rescales the scene. `orientation_override: "none"` in `transforms.json` switches off only the turning. No key in the file switches off the rest, so `report.json` holds the whole command. With plain defaults the cameras still keep their places to each other, and `dataparser_transforms.json` holds the way back (measured on 100 cameras: after the way back they are less than 3e-7 off). Nerfstudio masks are only black or white, so the soft maps will be extra files. A mask or depth must exist for all frames or for none.

### 5.2 Steps at run time

Built in `shared/camera_picker/`, step 9 in `models/splat_to_dataset/`. No step needs a photo, a real camera or the network. The limits were set on 10 objects of uCO3D and 7 places of Wanderland.

1. **Clean.** Splats with broken numbers or an opacity of at most 1/255 are left out of the geometry. The pictures show the file as it is. Loose clusters come out of the grid of step 2: groups with less than 0.1% of the solid cells stand in the way, but they are no surface that must be recorded.
2. **Free space.** One grid of 16.8 million cells over the middle 96% of the splats and a margin. 1,000 random free places start in it, all within 100 median splat sizes of a surface.
3. **Look around.** One panorama per place, 98,304 rays with opacity, distance, colour that cannot be, and how large the splats look from there. All checks below read these panoramas. Nothing is drawn again for a single camera.
4. **Up.** 100 directions are tried as up. Each one takes the places that show the least broken or missing parts below the horizon, and the largest flat surface below these places. That is the floor or the table, or by mistake a ceiling. So GeoCalib looks at 24 test pictures for each of the best four surfaces and says in which ones everything stands upright. Real scale stays unknown and is written as unknown.
5. **Render check.** Good places are those where nearly as little is broken or missing below the horizon as at the best 1% of the places. A place counts when at least three good ones see it. A picture counts when it is nearly as sharp as the sharpest 1% of the same splat and at most 10% of it is broken. 64 looks are checked at every place.
6. **More places.** Four rounds of 250 places close to the ones that passed, then rings around up to five objects that stand free on the floor. Cameras never start from rays out of the splats.
7. **Choose.** Greedy: the next camera is the one with the most new pairs of surface cell and direction (64 directions). All cells have the same size, and only cells with a surface in them count. Single splats are not counted, because a detailed region holds more of them and would get more cameras. Something in front hides what is behind it.
8. **Refine all cameras together and stop.** Every camera is taken out once, and the best of all looks fills the gap, for up to four rounds or until nothing changes. Without a wanted number it stops when 50 more cameras add less than 1%, or at 600.
9. **Render** colour, depth, normals and masks, and write the files.

**Where the first plan did not hold** (all measured on the scenes above):

- **Random places.** Free places from the whole box are nearly all useless: most of the empty space of a splat lies behind walls, under the floor or in the sky. So they start within reach of a surface, and most places come from the rounds of step 6.
- **Render check.** The plan was four fixed limits for single pictures: empty, near, thin, needles. Fixed limits fail, because every splat has its own sharpness: real photos of a dark table look worse than bad pictures of a street. The best of 37 signs for a place is the share of what lies below the horizon that is broken or missing. It tells real camera places from random ones with an AUROC of 0.977 in the worst of 12 scenes. The best of about 60 rules for a picture is its sharpness against the sharpest pictures of the same splat. It raises the part of the chosen pictures that real photos show too from 34% to 67% over 15 scenes. The real photos themselves reach 73%. A fitted rule with several signs was no better on scenes it had not seen.
- **Up.** GeoCalib alone was 90 to 177 degrees off on four of four objects and could say nothing on most pictures of objects. The largest flat surface alone took the ceiling for the floor in one of seven places. Both together were 0.3 to 4.4 degrees off in the four scenes of section 5.8. In that one place they are 0.8 degrees off, but only 51% of the evidence speaks for it, so this was close. On three of the five objects that we tried first they were 22 to 24 degrees off. The up direction that comes with these objects is itself rough, so we do not know how much of that is our fault.
- **Refining by gradient.** Camera Splatting moves cameras by a gradient, which needs a smooth target. Ours counts pairs with things that hide each other, so whole cameras are exchanged instead.
- **Lone objects.** The program cannot tell a single object without surroundings from an object in poor surroundings: both can miss much below the horizon (25% to 71% on six lone ones, 1% to 61% on ten others). For a lone object, pass all its splats as the region.

**Depth in detail.** gsplat gives expected depth for ordinary splats, but median depth only for 2D splats. We build it with a depth histogram: each splat gets a one-hot depth bin (64 bins of equal ratio) as extra colour channels, and one render gives the weight per bin for every pixel. The depth where the sum passes 0.1 is the first surface, 0.5 is the median. Where the first surface, the median and the expected depth differ by more than 5%, the pixel sees more than one surface and is marked as unsafe. This needs no new GPU code. Proven on splats with known depth (measured): the median is exact on planes behind each other, behind glass and behind a thin fence, where 3% to 39% of the expected depths lie in mid-air. On a sphere and on a floor of large splats, 99% of the pixels are within 0.5% and 2.8%.
**Better depth, not built:** render a second image shifted sideways and run stereo. C-Fast-FoundationStereo (14.6M weights) is "available for commercial and non-commercial use under the NVIDIA Open Model Agreement". RAFT-Stereo (MIT) is the fallback. Left and right results that do not agree are masked.
**Normals:** blend the shortest splat axis, turned towards the camera, and compare it with the normal from the median depth. Black where they differ by more than 30 degrees.

### 5.3 The network

- **Backbone:** LitePT-S, 12.7M weights, MIT, random start. Its public weights come from data that we may not use. PTv3 is the backbone of Splat2View, but it has 46.1M weights, and its stand-alone repository changed to CC BY-NC 4.0 on 30 Oct 2026. The older MIT copy inside Pointcept is the fallback.
- **Input per splat (18 numbers):** position relative to the crop centre (3), log scales (3), shortest and longest axis (6), opacity (1), base colour (3), strength of the view-dependent colour (1), local density (1).
- **Output per splat (66 numbers):** support (1), direction distribution over 64 equal parts of the sphere (64), log distance to the nearest camera that saw it (1). The distance output is our own addition. It lets the score punish cameras that stand much closer than the photographer did, where the splat looks blurred.
- **Optional second stage:** an error channel in spherical harmonics, trained on real photo errors as in the ECCV 2026 paper. Only if the first stage works.
- **Use:** the values are rendered like colours. One pass gives a support map for any camera.
- **Shared network:** [the note of the splat reader](splat_reader.md) plans one network for several splat tasks (LitePT layout, 7.0M weights). Its "Seen" head has the same 66 outputs and the same labels. If it is trained first, we use that head and save the training run here. The tests in section 6 stay the same.

**Losses:** L1 on support (log scale), optimal transport on the direction sphere (as in Splat2View) plus a small L1 per bin, L1 on log distance where the splat was seen. Weights 1, 1, 0.1 and 0.3. Mean per scene first, then over the batch, so that big scenes do not win.

### 5.4 Training data and labels

**The label** answers "from which directions, how often and from how far was this splat photographed". For each real camera we render the splat once with a dummy channel and run one backward pass. The gradient of the image sum is exactly the blending weight that each splat got in that photo. We add this weight to the direction bin that points to the camera. A view counts when the weight is at least 0.1 (the DUET rule). No photo is needed for this, only the cameras.

| Kind | Source | Amount | Labels |
|---|---|---|---|
| Streets, parks, mixed sites | [Wanderland](https://huggingface.co/datasets/ai4ce/wanderland), "apache-2.0", finished `3dgs.ply` | 110 scenes (100 train, 10 locked). About 54 GB, streamed and deleted | From the real `sparse/0` cameras, training photos only. No fitting needed |
| Objects with background | [uCO3D](https://github.com/facebookresearch/uco3d), "Attribution 4.0 International", finished splat per video | 300 videos from at least 10 super-categories | From the shipped camera of each frame. No fitting needed |
| Rooms | TartanAir V2 and TartanGround (CC BY 4.0), indoor environments | 20 own fits, 7,000 steps: 10 places, two different camera paths each | Known cameras |
| Part-circle objects | uCO3D videos, only one third of the frames | 12 own fits of 6 objects, front arc and back arc | Known cameras |

**Does the shared collection cover these labels?** Mostly. About 3,000 uCO3D splats, 162 Wanderland scenes and the room pairs (one splat from most photos, one from a narrow part of the path, both with camera lists) are enough for streets, objects and "photographed or not". Missing are front-arc and back-arc fits of 6 uCO3D objects (12 fits, about 0.6 USD, because every shipped uCO3D splat is a full circle), a second good path in 10 rooms (10 fits, about 1 USD, because the narrow path is always a part of the full one), and the held-out photos of the 10 locked Wanderland scenes.

**Wanderland, eight things to know.**
- Take v1 scenes only: 293 of the 335 in the [public list](https://huggingface.co/datasets/ai4ce/wanderland/blob/main/wanderland_public_manifest.csv). The 42 v2 scenes have no normal cameras (`sparse/0`) and no straightened photos.
- Skip the 48 scenes with the tag `nvs_split_assignment_error`. The tag is not explained in the files we read. We take it to mean that the lists of training and held-out photos are wrong. 14 scenes lack a test path. 241 v1 scenes have neither problem, and the 10 locked scenes must come from these.
- Count only the photos in `nvs_split/train.txt`. `transforms.json` holds the fisheye cameras, the normal cameras are in `sparse/0`.
- The splats were trained at 120 degrees field of view, the released photos have 90. Compute the labels at 120.
- The paper adds extra generated views from Difix3D+ during training. The label then means "seen by a real photo", which is what we want. Difix3D itself is non-commercial, although the data set is declared Apache-2.0. That is a licence question to settle (section 7).
- Photo quality is modest: the splats reach 20.37 dB on photos near the path and 17.92 dB further away. So we use them for labels and for ranking tests, not as the final quality test.
- Up is minus y, (0, -1, 0). The mean up direction of the real cameras lies 0.5 to 4.9 degrees off it in seven places (measured).
- The photos named `right_` in the source are wrong. They were made flat with the lens of the left camera, so they are turned by 1 to 9 degrees against their cameras. [docs/training-scenes.md](../docs/training-scenes.md) has them drawn again with their own lens.

### 5.5 How to mix objects and scenes, so that it does not learn "circle around the middle"

The danger is real. In uCO3D the camera always circles one object, on a wavy path. If half of the training is uCO3D, a network can score well with one answer: "a ring, looking at the centre". The centroid rule in Splat2View already reaches 0.327 that way. Seven rules against it:

1. **The network never outputs cameras.** It outputs evidence per splat. The geometry step turns the evidence into cameras. So a ring appears only when the splats themselves point to a ring.
2. **It never sees the middle.** Positions are given relative to a random crop centre, never to the scene centre. Random shift, random scale 0.5 to 2, free turn around the up axis, tilt up to 10 degrees, and a full random rotation in 10% of samples (the up estimate can be wrong). uCO3D also ships an alignment that gives all objects "a horizontal ground plane, similar scale, centring, and orientation". Do not apply it.
3. **Same place, different cameras.** This is the most important rule. Each room is fitted twice with two different paths. Six objects exist as full circle, front arc and back arc. The shape is the same, only the cameras differ. The only way to be right is to read the traces in the splats: blur, needles, holes, size.
4. **Background counts.** uCO3D splats include the background, with a flag per splat. Half of the uCO3D crops are centred on background splats. There the cameras look past the object, and the object is at the edge or missing.
5. **Composites.** Take 2 to 4 objects without background and put them at random places into a Wanderland scene or a room. Each splat keeps its own label. Now there are several small rings and none of them is around the scene centre.
6. **Fixed shares per batch of 4:** two Wanderland scenes, one room, one from the object group. Inside the object group: 40% plain uCO3D, 30% composites, 30% part circles. So the plain full circle is only 10% of what the network sees. Half of all samples are whole scenes thinned to 100,000 splats (layout), half are local crops with all splats (detail).
7. **Pick the checkpoint by the worst kind,** not by the mean over streets, rooms and objects.

**Four tests that catch a ring habit** (all without retraining a splat):
- *Shift test:* move the crop centre by half the scene radius. The median change of the main predicted direction must stay below 10 degrees.
- *Arc test:* on two objects kept out of training, at least 70% of the predicted direction weight must lie on the photographed third. A pure ring answer gets 33%.
- *Beat the centroid rule on each kind,* by at least 0.10 in rank correlation on streets and on rooms.
- *Ring share:* the share of chosen cameras that look at the scene centre (within 10% of its radius) must not exceed the share among the real cameras by more than 10 points on streets and rooms.

### 5.6 What the data job must write

One file per scene, thinned to at most 300,000 splats: position, log scales, rotation, opacity, base colour, view-dependent strength, `trace` (64 values per splat), `views` (number of cameras that saw it), `near` (distance to the nearest of them). Plus the camera list, the kind (street, room, object, arc, composite), the capture style, the up vector and metres per unit where known. About 25 MB per scene, about 12 GB in total. Split by place, never by crop. The two versions of a room and the three versions of an object stay in the same split.

### 5.7 Training and cost forecast

10,000 steps, batch 4 crops of 100,000 splats, AdamW, learning rate 1e-3 with warm-up and cosine decay, mixed precision. Memory: LitePT reports about 2.4 GB per training sample, so about 10 to 12 GB. An A10 with 24 GB is enough. Frozen: gsplat, GeoCalib, the stereo network. Trained: LitePT-S and its heads.

| Job | GPU | Hours | USD |
|---|---|---|---|
| Wanderland labels, 110 scenes at about 35 s | A10 | 1.1 | 1.1 |
| uCO3D labels, 300 objects | A10 | 0.2 | 0.2 |
| Room fits, 20 at about 6 minutes | A10 | 2.0 | 2.0 |
| Arc fits, 12 at about 3 minutes | A10 | 0.6 | 0.6 |
| Network training, 10,000 steps at about 0.6 s | A10 | 1.7 | 1.7 |
| Small tests and restarts | A10 | 0.5 | 0.5 |
| **Sum** | | **6.1** | **about 6** |

These are our estimates. Base: gsplat needs 5 min 35 s for 7,000 steps on a TITAN RTX. If the shared collection pays for the rooms, our own fits shrink to the 10 second paths (1.0 USD) and the 12 part circles (0.6 USD), and the sum falls to about 5 USD. Hard stop at 10 USD. The evaluation is a separate run of 3 to 5 USD.

### 5.8 First results

All of this was measured on 2026-12-24 and 2026-12-26 with the picker without the network. [The model card](../models/splat_to_dataset/README.md) has the short version, the price and the commands that repeat it.

**Four scenes, 100 cameras for every way.** The tricycle is one of the scenes on which we set the limits. The other three were drawn by lot from the `val` part of [the list](../data/scenes.csv) and set none. The street has floaters.

| Scene | Splats | Usable places | Up, degrees off | How sure it is | Mean up of the real cameras, degrees off |
|---|---|---|---|---|---|
| Tricycle, `uco3d/74-1379-27044` | 250,000 | 1,090 | 4.4 | 46% | 4.0 |
| Flamingo, `uco3d/1-73667-47637` | 250,000 | 797 | 2.7 | 91% | 2.2 |
| Room, `wanderland/1lQJRxrfJTHDpuCwvBFzrvhI6zw-2BNw2` | 2,049,847 | 566 | 0.3 | 31% | 1.1 |
| Street with floaters, `wanderland/1XW46xzfgH7yT7f00X1t6Yqs74LMnEOa9` | 2,039,513 | 804 | 0.4 | 90% | 2.2 |

**The 17 scenes that set the limits.** None of the seven places could ever become a `locked` scene, because their source marks them with `nvs_missing_test_trajectory` or `bad_mask`.

| Source | Scenes |
|---|---|
| uCO3D, all `val` | bench `8005-13917-64313`, bun `1-96184-18107`, fighter jet `39-56068-88978`, ginger `357-13400-37576`, handcart `2-57707-33689`, shampoo `381-32447-85491`, shaver `1-36587-8417`, shield `31-31143-81652`, thermos bottle `10-39690-10153`, tricycle `74-1379-27044` |
| Wanderland, `val` | `1Jqb3TruNkoib76iUGNxdSAFT_M_dHZlZ`, `1X-FTet-MHC1ORsj3PgB3hIT5WNYNHasx`, `1Y3LTDhnIjot2H1ya5htGrUi5kzSk6Mvh` |
| Wanderland, `train` | `11RJ4JOdXaDyGqkcyILY-RlltY3pnbPwO`, `1JchhI35-7G_50NBwiqziTcMeebhEPqkU` |
| Wanderland, not on our list | `1SgXNp5ImRjkyo83kXPT6lju6aJJ-79Em`, `1oamAvfZtpNHRRCTajLMU5PD04GY77Xlr` |

What the columns of the next table mean:

- **Pairs:** the part of all pairs of surface and viewing direction that are seen, out of all that a clean place or a real camera can see. **Pairs of the real cameras** counts only those that the real cameras see. **Surface** asks only whether a surface is seen at all.
- **Inside something:** the camera stands in a solid cell, or more than a quarter of its picture lies right in front of it. **Looking at nothing:** less than a tenth of the picture is solid.
- **Broken:** the part of a picture that is half transparent or has colours that cannot be.
- **Known from real photos:** the part of a picture that at least two real photos show too, from a similar side and not from much further away. **Pictures of what no photo shows** have less than 20% of that.

| Scene | Cameras | Pairs | Pairs of the real cameras | Surface | Inside something | Looking at nothing | Broken, mean and worst | Known from real photos | Pictures of what no photo shows |
|---|---|---|---|---|---|---|---|---|---|
| tricycle | Our picker | 45.3% | 73.6% | 77.7% | 0 | 0 | 3.2%, 10.1% | 75.0% | 10 |
| tricycle | Random free places | 2.5% | 3.0% | 27.0% | 0 | 11 | 22.3%, 100.0% | 8.5% | 87 |
| tricycle | Random, after the render check | 23.2% | 45.7% | 67.3% | 0 | 0 | 1.9%, 8.8% | 78.4% | 3 |
| tricycle | Farthest view | 28.5% | 53.1% | 69.8% | 0 | 0 | 2.6%, 10.0% | 73.5% | 6 |
| tricycle | COVER, from an empty grid | 27.5% | 46.3% | 73.8% | 0 | 0 | 3.6%, 10.0% | 70.1% | 7 |
| tricycle | Orbit | 0.3% | 0.6% | 13.2% | 0 | 0 | 17.8%, 42.0% | 14.7% | 72 |
| tricycle | The real cameras | 15.1% | 100.0% | 51.6% | 0 | 0 | 2.6%, 6.2% | 99.1% | 0 |
| flamingo | Our picker | 61.0% | 70.6% | 86.4% | 0 | 0 | 5.2%, 10.4% | 48.4% | 9 |
| flamingo | Random free places | 0.2% | 0.5% | 11.1% | 0 | 8 | 41.6%, 100.0% | 1.5% | 99 |
| flamingo | Random, after the render check | 34.2% | 63.2% | 53.7% | 0 | 0 | 3.0%, 9.8% | 61.5% | 3 |
| flamingo | Farthest view | 39.8% | 66.6% | 62.9% | 0 | 0 | 3.3%, 9.9% | 59.8% | 6 |
| flamingo | COVER, from an empty grid | 36.7% | 54.3% | 66.2% | 0 | 0 | 4.9%, 10.3% | 52.8% | 6 |
| flamingo | Orbit | 0.2% | 0.0% | 8.5% | 0 | 0 | 36.1%, 64.8% | 1.2% | 100 |
| flamingo | The real cameras | 15.3% | 100.0% | 20.1% | 0 | 0 | 2.3%, 9.0% | 96.0% | 0 |
| room | Our picker | 24.8% | 30.9% | 75.4% | 0 | 0 | 0.6%, 4.1% | 62.0% | 2 |
| room | Random free places | 0.3% | 0.1% | 12.3% | 3 | 0 | 47.8%, 90.1% | 0.9% | 99 |
| room | Random, after the render check | 14.3% | 20.1% | 56.0% | 0 | 0 | 0.5%, 3.3% | 59.3% | 7 |
| room | Farthest view | 15.9% | 20.7% | 62.2% | 0 | 0 | 0.4%, 2.5% | 58.4% | 8 |
| room | COVER, from an empty grid | 16.2% | 18.1% | 63.8% | 0 | 0 | 0.4%, 3.3% | 52.6% | 11 |
| room | Orbit | 0.0% | 0.0% | 0.0% | 0 | 0 | 48.8%, 79.4% | 0.0% | 100 |
| room | The real cameras | 9.5% | 100.0% | 54.7% | 4 | 0 | 0.4%, 8.8% | 58.8% | 12 |
| street with floaters | Our picker | 45.3% | 38.6% | 71.1% | 0 | 0 | 3.7%, 10.0% | 44.0% | 27 |
| street with floaters | Random free places | 1.8% | 2.7% | 27.0% | 0 | 0 | 26.9%, 85.8% | 9.1% | 85 |
| street with floaters | Random, after the render check | 22.8% | 40.5% | 49.5% | 0 | 0 | 2.4%, 9.1% | 69.3% | 4 |
| street with floaters | Farthest view | 28.2% | 41.0% | 56.5% | 0 | 0 | 2.5%, 9.4% | 60.9% | 9 |
| street with floaters | COVER, from an empty grid | 27.3% | 26.5% | 56.3% | 0 | 0 | 3.8%, 10.0% | 50.4% | 11 |
| street with floaters | Orbit | 0.0% | 0.0% | 0.0% | 0 | 0 | 24.6%, 69.6% | 0.3% | 100 |
| street with floaters | The real cameras | 13.4% | 100.0% | 52.0% | 3 | 0 | 0.4%, 2.4% | 71.4% | 16 |

How to read it:

- **Our picker is built to win the first column,** so that column alone proves little. What counts more are the pairs of the real cameras, which it does not know, and the test below, which trains new splats.
- Random after the render check, farthest view and COVER all choose from the same 300 pictures that passed our render check. Without that check their cameras would be as useless as the random ones. COVER counts only the splats that are in the picture.
- **The orbit and random free places do not work at all** on a scan of a real place: nearly every picture shows what nobody photographed.
- **The street is our weak spot.** 27 of our 100 pictures show mostly what no real photo shows, and farthest view and random after the check see a little more of what the real cameras see. The program looks for new surface, and the render check cannot tell a smooth flat roof that was never photographed from a photographed one. That is the job of the network in section 5.3.
- Seven of the 400 real cameras count as inside something too. A quarter of the picture right in front of the lens is enough for that.

**A first look at the main question: how much is lost when the cameras come from the file alone?** Three sets of 100 cameras took pictures of the same given splat: our picker, the real cameras, and random free places. All have the lens of the real photos. Nerfstudio's normal splat method learned a new splat from each set in 7,000 steps. We compared the new splats with the given one at every 8th real camera, which no set contains. PSNR, SSIM and LPIPS (AlexNet), measured with `uv run evaluate`:

| Learned from the pictures of | Tricycle, 18 kept-out cameras | Room, 20 kept-out cameras |
|---|---|---|
| Our picker | 32.5 dB, 0.958, 0.042 | **20.4 dB, 0.809, 0.480** |
| The real cameras | **37.9 dB, 0.983, 0.015** | 16.9 dB, 0.764, 0.576 |
| Random free places | 11.8 dB, 0.459, 0.664 | 14.1 dB, 0.684, 0.680 |

Around the tricycle ours is 5.4 dB behind the real cameras, in all 18 pictures. In the room it is 3.6 dB ahead, in 18 of 20 pictures. The worst pictures are in [sheet 1](splat_to_dataset/first_look_1.jpg) and [sheet 2](splat_to_dataset/first_look_2.jpg), where "Baseline" means the real cameras.

**Why ours is behind around the tricycle: each set wins where its own cameras stand.** The photographer walked around the tricycle in a ring: 8 of 10 real cameras are 2.7 to 3.0 units away from the middle. The kept-out cameras stand on this ring too. Ours are spread over 1.9 to 3.8 units. `first_look explain` shows it without a new training, in dB:

| Tricycle, learned from | Kept-out real cameras | 100 clean random places | 100 places of farthest view | Our 100 cameras | The 100 real cameras |
|---|---|---|---|---|---|
| Our picker | 32.5 | **29.6** | **28.9** | **34.5** | 32.3 |
| The real cameras | **38.0** | 27.2 | 25.4 | 23.8 | **38.7** |

| Pictures that show the same spot from within 15 degrees | Median | None | 1 to 2 | 3 to 5 | 6 to 10 | 11 to 20 |
|---|---|---|---|---|---|---|
| Our picker | 3 | 25.3 dB (5% of the pixels) | 32.1 (40%) | 33.9 (49%) | 34.9 (7%) | none |
| The real cameras | 12 | 22.1 dB (1%) | 32.1 (2%) | 35.4 (4%) | 37.3 (24%) | 38.8 (67%) |

- **On the ring the real cameras took four times as many pictures from nearly the same side.** Where both sets have only one or two, both reach 32.1 dB. With 3 to 10 of them the real cameras are 1.5 to 2.4 dB ahead. The plain number of pictures explains less: with equally many from within 60 degrees the real cameras are 2.9 to 6.6 dB ahead. So a picture helps most when it was taken from nearly the same side.
- **Away from the ring ours is better,** by 2.4 dB at the clean random places and by 3.5 dB at those of farthest view. These places lie nearer to our cameras than to the real ones, so this is the same effect from the other side.
- **Ours has more to learn in the same 7,000 steps.** Even its own pictures come back with only 34.5 dB, those of the real cameras with 38.7. We did not separate how much of the gap comes from this and how much from the ring.

**No fixed rule closes this gap, because the file does not say where the photographer walked.** Two cures are open, and none is tested yet: more pictures, or cameras near the path that the splat reader is meant to find.

**Why the room is poor with every set: 100 pictures are far too few for corridors with many corners.** Half of the pixels in the kept-out pictures show a spot that at most 3 of our pictures and 2 of the real ones show from within 60 degrees. For 18% and 25% of the pixels it is none. Where 6 to 10 of our pictures show a spot, it reaches 25.8 dB. So the lead of 3.6 dB says little about quality: 8 of the 20 pictures stay below 20 dB with ours, 13 with the real cameras.

**The other ways to call it** (measured on the tricycle, T4):

| Call | Result |
|---|---|
| The same seed twice | the same 40 cameras. Only the certainty of up differed, by 0.006 |
| 40 cameras | 70% of the surface, 30% of the pairs |
| Until it is enough | it went up to its limit of 600 cameras: 98% of the surface, 92% of the pairs |
| 20 cameras, then 20 more with the first ones as `existing` | 58% of the surface, then 69%. No camera twice. 40 at once reach 70% |
| `weights` for the splats of the object | the object fills 8.2% of the pictures with weight 0, 10.5% with weight 1 and 17.0% with weight 5 |
| 8 cameras around the object as `region` | 92% of its surface. They stand 1.5 units away in the middle, the real cameras stood 2.5 away. All 8 are clean and upright, and the object is whole or nearly whole |
| 32 cameras around the object cut out of its scene, with all its splats as `region` | the whole object in every picture and 99% of its surface, but tilted: up is 95 degrees off, and the picker says that only 30% of the evidence speaks for it |
| The same without `region` | the cameras stand much too near |

What the exchange of step 8 adds is small: with 8 cameras 40.6% to 41.4% of the surface, with 32 nothing, with 100 cameras 77.5% to 78.3%. It takes less than a second.

**Depth on shapes whose depth we know exactly.** Away from edges, 99% of the pixels are off by less than the number in the table. "In mid-air" means more than 5% away from every surface on the ray.

| Scene | First surface | Median | Mean | Median in mid-air | Mean in mid-air | Kept as safe | Kept in mid-air | Surface directions |
|---|---|---|---|---|---|---|---|---|
| Three planes, one behind the other | 0.00% | 0.00% | 0.00% | 0.00% | 2.69% | 97.20% | 0.00% | 0.0 degrees |
| Glass that stops 30% of the light | 0.00% | 0.00% | 17.96% | 0.00% | 37.89% | 62.11% | 0.00% | 0.0 degrees |
| Glass that stops 70% of the light | 0.00% | 0.00% | 42.93% | 0.00% | 38.73% | 61.27% | 0.00% | 0.0 degrees |
| Sphere in front of a wall | 0.69% | 0.52% | 0.51% | 0.00% | 0.12% | 99.88% | 0.00% | 1.1 degrees |
| Thin fence in front of a wall | 0.00% | 0.00% | 0.00% | 0.00% | 11.43% | 86.65% | 0.00% | 0.0 degrees |
| Floor of large splats, 5 cm each | 4.13% | 2.75% | 2.33% | 0.00% | 0.00% | 100.00% | 0.00% | 0.0 degrees |

**How much depth is safe on real scans** depends on the scan. In the room 87% of the pixels are kept. Around the tricycle it is 22% at the usual 75 degrees and 34% with the narrower lens of the real camera, probably because the floor and the cloth there are soft clouds of splats without a clear surface (inferred). The real cameras of the same two scenes reach 88% and 58%.

**Memory.** Looking around needs the most. The picker takes fewer places at once when a splat is large: 8 at once up to 2 million splats, 4 at 4 million, 2 at 8 million. With two scenes of 2 million joined into one, this step needed 5.1 GB. A whole run was only measured up to 2 million splats.

## 6. Evaluation

**Test data, never trained on:** Mip-NeRF 360 (outdoor and indoor), Eyeful Tower (rooms), Zip-NeRF scenes (large). Objects: uCO3D super-categories that we keep out completely.

**Real user files:** [SplatPipe](https://huggingface.co/datasets/akimanje/SplatPipe-3DGS-DataSets) (CC BY 4.0) has phone and tablet captures with cameras and a finished splat that was trained on the device: 11 rooms, 4 buildings, 1 street, 5 objects. The splat reader trains on 11 of the 15 rooms and buildings and locks the other 4. Only those 4 count as test files here, and our 10 locked Wanderland scenes are taken from its 20. All models of this repo use one common locked list.

**Procedure.** Train the original splat with gsplat on 7 of 8 photos. Throw the cameras and photos away. Run each method on the file alone, same number of views, same image size. Train a new splat for 7,000 steps on its output only. Test at the cameras of the held-out photos.

**Metrics.**
- PSNR, SSIM and LPIPS against the **real held-out photos**. This is the main number.
- The same three against renders of the **original splat** at the same cameras.
- Depth error against the original splat and, on synthetic rooms, against true depth.
- **Gap closed:** 0% is random cameras, 100% is the real training cameras.
- Trust maps: AUROC for never photographed pixels, AUSE for error.

**Baselines that really run.**

| Baseline | Code |
|---|---|
| Random cameras in free space, with and without the render check | Runs: [baselines.py](../models/splat_to_dataset/baselines.py) |
| Orbit or half sphere of cameras | Runs there, as `render_multiview` in [TRELLIS](https://github.com/microsoft/TRELLIS), MIT, no weights |
| Farthest view sampling | Runs there, a few lines, no weights |
| Coverage from an empty grid | Runs there, the score of [nbv_gym](https://github.com/chengine/nbv_gym), MIT, no weights |
| Random cameras filtered by an image score | BRISQUE in [opencv_contrib](https://github.com/opencv/opencv_contrib), Apache-2.0, model file included |
| Centroid rule | A few lines |
| Our picker without the network | This is the product if the network fails |
| Our picker with an **untrained** network (random weights) | Shows that the gain comes from training |
| Random cameras inside the zone that the network predicts | A few lines. Shows if careful choice adds anything beyond the zone |
| Real training cameras | The reference (100%), not available to users |

**Step 1, cheap (under 1 USD):** rank views on the 10 locked Wanderland scenes against real photo error, and run the four ring tests. Go on only if the rank correlation is at least 0.40 and at least 0.10 above the best rule.
**Step 2:** retrain on 4 scenes, then on 8.

**Clear win:** the network beats our untrained picker by at least 0.5 dB PSNR on real held-out photos, wins on at least 70% of the scenes, LPIPS not worse. Target for the whole product: at most 1 dB below the original splat on the same photos. With the real cameras the published loss is about 0.5 dB (section 2), so this leaves about 0.5 dB for cameras that we had to guess.

**Kill rule:** if the gain over the untrained picker is below 0.3 dB on average, or if it loses on rooms, streets or objects as a group, we stop and ship the untrained picker. 0.3 dB is the step from random to COVER in the COVER paper, so less is not worth 12.7M weights. Run two seeds first to know the noise.

## 7. Risks and open questions

1. **The main effect is unproven.** Better view ranking is published, a better retrained splat is not.
2. **Training only on renders can be unstable.** COVER and TRELLIS both report bad results. SMERF, RadSplat and GS2Mesh report good ones, but with real cameras.
3. **Different splat makers leave different traces.** Wanderland starts from laser points, uCO3D shows one object per scene, our fits are short. A user file from another tool may look different. We need test files from several tools, and SplatPipe is a first set. uCO3D files are also stored with few bits, so the network could learn the rounding as a sign for "object". We add noise of half a rounding step, as in the encoder note.
4. **Rooms are the thin spot.** Only 20 own fits, all synthetic. The test on Eyeful Tower will show if that is enough. SplatPipe has real rooms with a finished splat, but only 11.
5. **Licence of the Wanderland splats.** The data set says Apache-2.0, but extra training views came from Difix3D+, which is for "research or evaluation purposes only". If this is a problem, we refit some scenes ourselves from the photos.
6. **Never photographed areas stay bad.** We mask them. We do not invent content.
7. **Up direction** can fail on single objects without a floor. The picker then says how little speaks for its answer. It cannot tell by itself that a file holds a lone object (section 5.2).
8. **Edited or compressed splats** may have lost their traces.

## 8. Sources

Read on 2026-12-24 unless noted. Papers were read in full or in the parts named in the text.

Papers: [Splat2View](https://arxiv.org/abs/2612.16209), [Camera Splatting](https://arxiv.org/abs/2509.15677), [COVER](https://arxiv.org/abs/2604.05259), [FreeScale](https://arxiv.org/abs/2604.10512), [ExploreGS](https://arxiv.org/abs/2508.06014), [Genetic frame selection](https://arxiv.org/abs/2609.35573), [Photometric uncertainty](https://arxiv.org/abs/2603.22786), [GS2Mesh](https://arxiv.org/abs/2404.01810), [DUET](https://arxiv.org/abs/2612.34987), [GAVIS](https://arxiv.org/abs/2605.30342), [VCURF](https://arxiv.org/abs/2610.04076), [PRIMU](https://arxiv.org/abs/2508.02443), [TrustGS](https://arxiv.org/abs/2612.03164), [Conformal 3D-GS](https://arxiv.org/abs/2612.15426), [QuantileGS](https://arxiv.org/abs/2611.21253), [SMERF](https://arxiv.org/abs/2312.07541), [RadSplat](https://arxiv.org/abs/2403.13806), [NeRF and GS](https://arxiv.org/abs/2405.09717), [MEGA](https://arxiv.org/abs/2610.01707), [Distilled-3DGS](https://arxiv.org/abs/2508.14037), [RouteBridge](https://arxiv.org/abs/2609.09606), [LightGaussian](https://arxiv.org/abs/2311.17245), [MatchGS](https://arxiv.org/abs/2511.21265), [GaugeLock-GS](https://arxiv.org/abs/2612.32745), [AnyGS2Mesh](https://arxiv.org/abs/2609.03304), [2DGS](https://arxiv.org/abs/2403.17888), [PGSR](https://arxiv.org/abs/2406.06521), [RaDe-GS](https://arxiv.org/abs/2406.01467), [SparseGS](https://arxiv.org/abs/2312.00206), [GS-Filter](https://arxiv.org/abs/2612.12680), [GS-PRM](https://arxiv.org/abs/2610.19541), [Wanderland](https://arxiv.org/abs/2511.20620), [SplatTok](https://arxiv.org/abs/2611.32202), [SplatQ](https://arxiv.org/abs/2610.13503), [Beyond the Captured Views](https://arxiv.org/abs/2612.32675), [uCO3D](https://arxiv.org/abs/2501.07574), [Splat renders for photogrammetry](https://arxiv.org/abs/2508.07483).

Abstract or method section only: [AGILE-GS](https://arxiv.org/abs/2609.34176), [LiTe-GS](https://arxiv.org/abs/2609.30393), [GAPS](https://arxiv.org/abs/2609.23436), [2D GauSS-MI](https://arxiv.org/abs/2609.21516), [MAGICIAN](https://arxiv.org/abs/2603.22650), [PULSE](https://arxiv.org/abs/2608.02304), [SplaTraj](https://arxiv.org/abs/2410.06014), [CapFrame](https://arxiv.org/abs/2608.30342), [SAGO](https://arxiv.org/abs/2607.01628), [R3-RECON](https://arxiv.org/abs/2601.07484), [NanoGS](https://arxiv.org/abs/2603.16103), [Data sets for robots from splats](https://arxiv.org/abs/2512.13411), [3D-Forensics](https://arxiv.org/abs/2612.37198).

Code, data and licences: [gsplat](https://github.com/nerfstudio-project/gsplat), [gsplat speed table](https://docs.gsplat.studio/main/tests/eval.html), [nbv_gym](https://github.com/chengine/nbv_gym), [FreeScale code](https://github.com/mvp-ai-lab/FreeScale), [ExploreGS code](https://github.com/minsu1206/ExploreGS), [3DGS-Uncertainty](https://github.com/Chumsy0725/3DGS-Uncertainty), [gs2mesh](https://github.com/yanivw12/gs2mesh), [splat-transform](https://github.com/playcanvas/splat-transform), [GeoCalib](https://github.com/cvg/GeoCalib) (code Apache-2.0, weights "Creative Commons Attribution 4.0 International Public License", see [LICENSE-WEIGHTS](https://github.com/cvg/GeoCalib/blob/main/LICENSE-WEIGHTS)), [LitePT](https://github.com/prs-eth/LitePT), [Pointcept](https://github.com/Pointcept/Pointcept), [Nerfstudio](https://github.com/nerfstudio-project/nerfstudio), [TRELLIS](https://github.com/microsoft/TRELLIS), [opencv_contrib](https://github.com/opencv/opencv_contrib), [C-Fast-FoundationStereo card](https://huggingface.co/nvidia/c-fast-foundationstereo), [NVIDIA Open Model Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-agreement/), [RAFT-Stereo](https://github.com/princeton-vl/RAFT-Stereo), [Wanderland data](https://huggingface.co/datasets/ai4ce/wanderland), [Wanderland scene list](https://huggingface.co/datasets/ai4ce/wanderland/blob/main/wanderland_public_manifest.csv) (v1.3, 7 Jul 2026), [uCO3D](https://github.com/facebookresearch/uco3d), [uCO3D files](https://huggingface.co/datasets/facebook/uco3d), [SplatPipe captures](https://huggingface.co/datasets/akimanje/SplatPipe-3DGS-DataSets) (credit "Sablesync / Splatpipe"), [Modal prices](https://modal.com/pricing).
