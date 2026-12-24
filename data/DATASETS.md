# Datasets

Every dataset that a model in this repo may be trained or tested on, with its source, licence and use.
A dataset may be used here only when its licence allows commercial use and derived works and has no clause against machine learning.
No dataset file is stored in git. The data lives on Modal volumes, and scripts fetch it from the links below. [test-scenes.json](test-scenes.json) lists the test scenes. [scenes.csv](scenes.csv) lists the training scenes, and training code accepts only scenes from that list. [docs/training-scenes.md](../docs/training-scenes.md) says how many we took from each source and how to add one.

Licences read at the source on 2026-12-24.

## Test only

These scenes are locked. Never train a model on them. Training code must stop with an error when it asks for one of them. [shared/README.md](../shared/README.md#test-scenes) shows how to open a test scene and how the lock works.

| Dataset | Source | Licence | Planned use | Size |
|---|---|---|---|---|
| Mip-NeRF 360 (9 scenes) | [project page](https://jonbarron.info/mipnerf360/) | CC BY 4.0, stated by the authors on the [SMERF page](https://smerf-3d.github.io/) | all 9 scenes, every 8th photo held out | 17.0 GB, of which 2.0 GB are copied |
| Eyeful Tower (20 indoor scenes) | [facebookresearch/EyefulTower](https://github.com/facebookresearch/EyefulTower) | [MIT](https://github.com/facebookresearch/EyefulTower/blob/main/LICENSE), "all content" since 2026-03-11 | apartment, seating_area, office_view2, riverview, lounge_room, workshop2; one whole camera held out per scene | 3.6 GB for these six rooms in `images_8`, of which 1.4 GB are copied |

Copied on 2026-12-24 to the volume `dgfx-models-test-scenes`. [test-scenes.json](test-scenes.json) lists every photo with its checksum.

| Scene | Photos to fit | Held out | Size of the photos | 3D points |
|---|---|---|---|---|
| `mipnerf360/bicycle` | 169 | 25 | 1237 x 822 | 54,275 |
| `mipnerf360/garden` | 161 | 24 | 1297 x 840 | 138,766 |
| `mipnerf360/stump` | 109 | 16 | 1245 x 825 | 32,049 |
| `mipnerf360/flowers` | 151 | 22 | 1256 x 828 | 38,347 |
| `mipnerf360/treehill` | 123 | 18 | 1267 x 832 | 52,363 |
| `mipnerf360/bonsai` | 255 | 37 | 1559 x 1039 | 206,613 |
| `mipnerf360/counter` | 210 | 30 | 1558 x 1038 | 155,767 |
| `mipnerf360/kitchen` | 244 | 35 | 1558 x 1039 | 241,367 |
| `mipnerf360/room` | 272 | 39 | 1557 x 1038 | 112,627 |
| `eyefultower/apartment` | 500 | 180 | 735 to 742 x 1106 to 1124 | 1,543,105 |
| `eyefultower/seating_area` | 500 | 168 | 638 to 827 x 925 to 1160 | 568,663 |
| `eyefultower/office_view2` | 500 | 67 | 734 to 740 x 1105 to 1120 | 967,950 |
| `eyefultower/riverview` | 500 | 48 | 734 to 740 x 1109 to 1121 | 784,473 |
| `eyefultower/lounge_room` | 468 | 36 | 684 to 690 x 456 to 459 | 107,301 |
| `eyefultower/workshop2` | 500 | 126 | 684 to 690 x 456 to 460 | 256,712 |

- Mip-NeRF 360 uses the sizes that published results use: `images_4` outdoors and `images_2` indoors.
- **Never publish a picture of `flowers` or `treehill`, also no render.** The first archive says "We are not permitted to share this scene publicly", but the authors now link both scenes on their project page. We use them for numbers only.
- Credit for Mip-NeRF 360: Barron, Mildenhall, Verbin, Srinivasan and Hedman, CVPR 2022. Credit for Eyeful Tower: Meta Platforms, Inc. and affiliates, from VR-NeRF by Xu and others, SIGGRAPH Asia 2023.

Reserve for later tests: the four Zip-NeRF scenes (alameda, berlin, london, nyc), CC BY 4.0, same page as above.

## Training

| Dataset | Source | Licence | Content | Size |
|---|---|---|---|---|
| BlendedMVS, BlendedMVG | [YoYo000/BlendedMVS](https://github.com/YoYo000/BlendedMVS), release `v1.0.0` | CC BY 4.0, "BlendedMVS and BlendedMVG are licensed under a Creative Commons Attribution 4.0 International License" | about 500 real places and objects as textured meshes, rendered photos with cameras and depth. In three of the 110 places we looked at, some photos show two views on top of each other. In nine others the object turned in front of a still background, so the cameras are right for the object only | 29.5 GB for the 113 BlendedMVS scenes at 768 x 576, as one zip in 16 parts |
| Wanderland | [ai4ce/wanderland](https://huggingface.co/datasets/ai4ce/wanderland), [paper](https://arxiv.org/abs/2511.20620) | Apache-2.0, "released under the Apache 2.0 License" | 335 real city scenes with cameras, many of them indoors; 334 of them ship a finished splat (`3dgs.ply`, SH degree 3, about 2 million splats) and a train/validation split of the photos. The 42 scenes of `v2` have only fisheye photos. In `v1`, nine recordings are there twice, and in 19 scenes the two photo lists hold the same photos. The photos of the right camera were flattened with the lens of the left one, so they are turned by 1 to 9 degrees against their cameras. Our copy draws them again with their own lens. In eight scenes the cameras are 10 to 49 px off against each other. The y axis of its world points down. The authors trained these splats with extra views made by Difix3D+, a tool with a non-commercial licence (paper, section 3.3). So the photos are our targets, and the splats are only inputs and a source of labels | 1.15 TB, of which 152 GB are splats; only parts are used |
| SplatPipe captures | [akimanje/SplatPipe-3DGS-DataSets](https://huggingface.co/datasets/akimanje/SplatPipe-3DGS-DataSets) | CC BY 4.0, "free for any use, including commercial, with attribution to Sablesync / Splatpipe" | 32 handheld iPhone and iPad captures, mostly rooms and corridors; 27 with camera poses, 20 of those with a usable splat (SH degree 1), 11 with LiDAR depth | 26.9 GB |
| NVIDIA PPISP captures | [nvidia/PhysicalAI-NuRec-PPISP](https://huggingface.co/datasets/nvidia/PhysicalAI-NuRec-PPISP) | CC BY 4.0, "ready for commercial/non-commercial use" | 4 real outdoor scenes (huerstholz, struktur28, toro, valiant), each taken with 3 different cameras, about 2,600 photos in COLMAP layout. Each place comes a second time as `_auto`: 59 to 123 of the same photos of two of the cameras, developed again with automatic exposure and white balance | 8.1 GB |
| TartanAir V2, TartanGround | [tartanair.org](https://tartanair.org/), files on [Hugging Face](https://huggingface.co/datasets/theairlabcmu/tartanair2) | CC BY 4.0, "released under the Creative Commons Attribution 4.0 International (CC BY 4.0) license" | about 128 synthetic indoor and outdoor worlds with exact depth and cameras. The sky has a depth as well, up to 16 km, because it is a dome around the world | several TB, only parts are used |
| uCO3D | [facebookresearch/uco3d](https://github.com/facebookresearch/uco3d), files on [Hugging Face](https://huggingface.co/datasets/facebook/uco3d) | CC BY 4.0, "The data are released under the CC BY 4.0 license" | about 170,000 turntable videos of objects with cameras, object masks, captions and one finished splat each (mostly 250,000 splats, at most 15.4 million, SH degree 3, a flag per splat for object or background, which one in seven of our objects lacks, and quality scores on held-out frames). Some photos hide something under a flat or mosaic patch, and a few videos list the same frame twice or out of order | 19.3 TB in 564 parts, only a few parts are used |
| Megalith-10M, the CC0 part | [Spawning/megalith-cc0](https://huggingface.co/datasets/Spawning/megalith-cc0) | CC0 1.0, stated in every row; the card calls it "A CC0-filtered version of the Megalith-10m dataset" | 2.4 million single photos of places, things and people, with captions. The full list `madebyollin/megalith-10m` does not say the licence of a photo, so we do not use it | only parts are used |

A row in this table means "allowed". Each model card lists what its model was really trained on.

Privacy: SplatPipe says "The raw images are not blurred", and the single photos are not blurred either. Wanderland paints black ellipses over heads and number plates, but nobody has checked that it found all of them. Where a source ships masks for people, those masks are always applied. Crops with recognisable people or plates are not shown in samples, renders or model cards.

## Not allowed here

We looked these up and do not use them:

- **Non-commercial terms:** DL3DV-10K, ScanNet, ScanNet++, CO3D v2, Matterport3D, HM3D, Replica, ARKitScenes, Aria Synthetic Environments, InteriorGS, MVImgNet, OmniWorld, SpatialVID, Tanks and Temples, ETH3D, the DroneDeploy NeRF set. Structured3D too, but we read its terms only on a mirror.
- **No rights to the pictures:** RealEstate10K and ACID are lists of links to YouTube videos.
- **No data licence found:** Deep Blending, LLFF, DTU, the Nerfstudio dataset. A licence for the code does not cover the photos.
- **Share-alike:** Hypersim (CC BY-SA 3.0).

Before you add a dataset, open its licence yourself, quote the decisive words in the table, and add the date.
