# Splat to dataset

Turns a finished splat into data to train on. It finds out where a person should stand with a camera, and writes a photo, the depth, the surface directions and a mask for every camera. It needs only the splat file.

**Nothing is trained yet.** Today the cameras come from fixed rules, the [camera picker](../../docs/camera-picker.md) that all our models share. Later a small network, the [splat reader](../splat_reader/README.md), will say from where the splat was photographed.

| | |
|---|---|
| State | in progress |
| Commercial use | yes. The weights of GeoCalib decide it: CC BY 4.0, so name them in your credits |
| Input | one splat as `.ply`. You set how many pictures, their size and the field of view |
| Output | a folder that COLMAP and Nerfstudio open. Everything keeps the axes and the units of the splat |
| Runs on | T4: 48 s to 2.4 min, 0.010 to 0.029 USD and 6.6 to 8.1 GB for 100 pictures (measured on 2026-12-26) |
| Weights | none of ours. `geocalib-pinhole.tar` of GeoCalib, 116 MB. [image.py](../../shared/camera_picker/image.py) downloads it and compares its SHA-256 |

## Call it

It needs an NVIDIA GPU, so it runs inside a function on Modal with the image of [on_modal.py](on_modal.py).

```python
from pathlib import Path

from models.splat_to_dataset.folder import write_folder
from shared.camera_picker.picker import pick_cameras
from shared.splats import read_ply

splat = read_ply(Path("room.ply"))
picked = pick_cameras(splat, count=100)
write_folder(Path("room"), splat, picked)
```

[The page of the picker](../../docs/camera-picker.md) says what else you can pass, for example a region that must be seen. A single object without surroundings needs that.

## The folder

| Path | What it holds |
|---|---|
| `images/` | the photos as PNG, `0001.png` is the most useful one |
| `depths/` | the median depth along the viewing axis, 16 bits, times `depth_unit` from the report. 0 where it is not safe: the pixel shows nothing solid, or more than one surface |
| `depths_expected/` | the mean depth, 0 only where nothing solid is. Near edges and behind glass it lies in mid-air |
| `normals/` | the surface directions with x to the right, y up and z towards the viewer, stored as (n + 1) / 2. Black where they do not fit the depth |
| `masks/` | white where the picture shows something solid |
| `sparse/0/` | the cameras and the start points as a COLMAP model |
| `transforms.json` | the same cameras for Nerfstudio, with the paths of photos, depths and masks |
| `points.ply` | up to 100,000 start points from the safe depth. At least two photos agree on each one within 1% |
| `report.json` | which way is up and how sure that is, what is covered after each camera, how much depth is safe, the warnings in plain words, and the command for Nerfstudio |

**Train with the command in `report.json`.** Without its flags Nerfstudio moves and scales the scene, and no key in our folder can stop that. If it has happened, `dataparser_transforms.json` in the folder of the training has the way back.

**If you let COLMAP find its own points,** give the cameras the photo numbers of the COLMAP database first. COLMAP numbers the photos in its own order and stops with an error when ours differ. `cameras_numbered_as_in` in [prove_folder.py](prove_folder.py) does it.

**Little of `depths/` can be filled.** In a room 87% of the pixels had a safe depth, around a tricycle on a carpet only 22%. The report says how much it is.

## Speed and price

100 pictures of 1024 x 768 pixels on a T4, measured on 2026-12-26. The price is for the card, 2 cores and 12 GiB of memory, without the start of the container.

| | Tricycle, 250,000 splats | Room, 2 million splats |
|---|---|---|
| **From the file to the folder** | **48 s, 0.010 USD** | **145 s, 0.029 USD** |
| Reading the file | 0.6 s | 4.4 s |
| Picking the cameras | 31.9 s, 6.6 GB | 120.1 s, 8.1 GB |
| of that: looking around | 14.3 s | 85.2 s |
| of that: finding up | 7.7 s | 23.8 s |
| of that: counting what every picture shows | 5.2 s | 3.9 s |
| Writing the folder | 15.6 s, 2.1 GB | 20.5 s, 3.8 GB |
| of that: drawing photos, depth and surface directions | 13.3 s | 16.3 s |

**Take the T4, the cheapest card on Modal.** Looking around takes the longest, and it grows with the number of splats. An L4 was about 20% faster on a street of the same size and costs 27% more per second, so both cost the same per scene.

## Result

**How well do 100 cameras cover a place?** Four scenes from the `val` part of [our list](../../data/scenes.csv): two objects, a room, and a street with floaters.

| 100 cameras per scene | Pairs of surface and viewing direction: tricycle | Flamingo | Room | Street | Inside something or looking at nothing | Pictures of what no real photo shows | Up, degrees off |
|---|---|---|---|---|---|---|---|
| **Our picker** | **45%** | **61%** | **25%** | **45%** | 0 of 400 | 48 of 400 | 4.4, 2.7, 0.3, 0.4 |
| Farthest view | 29% | 40% | 16% | 28% | 0 of 400 | 29 of 400 | as ours |
| COVER, from an empty grid | 28% | 37% | 16% | 27% | 0 of 400 | 35 of 400 | as ours |
| Random, after our render check | 23% | 34% | 14% | 23% | 0 of 400 | 17 of 400 | as ours |
| Random free places | 3% | 0% | 0% | 2% | 22 of 400 | 370 of 400 | as ours |
| Orbit, as in TRELLIS | 0% | 0% | 0% | 0% | 0 of 400 | 372 of 400 | gets the right one |
| The real cameras | 15% | 15% | 10% | 13% | 7 of 400 | 28 of 400 | 4.0, 2.2, 1.1, 2.2 |

- Our picker is built to win the first four columns, so they alone prove little. The test below says more.
- Farthest view and COVER choose from pictures that passed our render check. Without it they would start from random places.
- [Section 5.8 of the note](../../research/splat_to_dataset.md#58-first-results) has all columns, what they mean and more tests.

**How much is lost when the cameras come from the file alone?** A first look, long before the real test. Three sets of 100 cameras took pictures of the same given splat. Nerfstudio learned a new splat from each set in 7,000 steps. The table compares the new splats with the given one at real cameras that no set contains: PSNR, SSIM and LPIPS (AlexNet), measured with `uv run evaluate`.

| Learned from the pictures of | Tricycle, 18 kept-out cameras | Room, 20 kept-out cameras |
|---|---|---|
| **Our picker** | 32.5 dB, 0.958, 0.042 | **20.4 dB, 0.809, 0.480** |
| The real cameras | **37.9 dB, 0.983, 0.015** | 16.9 dB, 0.764, 0.576 |
| Random free places | 11.8 dB, 0.459, 0.664 | 14.1 dB, 0.684, 0.680 |

One training per set, so we do not know how much the numbers change from one training to the next.

- **Around the tricycle ours is 5.4 dB behind, because the test stands on the path of the photographer.** From nearly the same side the real cameras took 12 pictures of a spot there, ours 3. At other clean places ours is 2.4 to 3.5 dB better.
- **The file does not say where that path was.** Finding it is the job of the splat reader. That it closes the gap is not tested yet, and neither is taking more pictures.
- **In the room all three sets are poor.** 100 pictures are far too few for corridors with many corners, so the lead of 3.6 dB says little about quality: 8 of the 20 pictures stay below 20 dB with ours, 13 with the real cameras.

[Section 5.8 of the note](../../research/splat_to_dataset.md#58-first-results) has the numbers behind these reasons.

## Method

No part of it is trained by us. GeoCalib is a public network that sees in a picture which way is up. Everything else is geometry.

1. Look around from 1,000 free places near a surface, then from up to 1,360 more near the good ones.
2. Find the floor or the table. GeoCalib judges between the candidates. That gives up.
3. Keep the pictures that are nearly as sharp as the sharpest ones of the same splat. Where nobody stood with a camera, a splat falls apart.
4. Take the camera that shows the most new pairs of surface and viewing direction, again and again. Then exchange cameras until no exchange helps.
5. Draw every picture with the shared renderer. The depth comes from a histogram of 64 steps per pixel. It is safe where the first surface, the median and the mean agree within 5%.

No camera starts from a ray out of the splats, and no area gets more cameras because it is detailed or shiny. [Section 5.2 of the note](../../research/splat_to_dataset.md#52-steps-at-run-time) has every step, its limits and what did not work.

Papers this builds on:

- [COVER](https://arxiv.org/abs/2604.05259), 6 April 2026: choosing cameras by the directions from which something is seen. It counts splats, we count pieces of surface.
- [Camera Splatting](https://arxiv.org/abs/2509.15677), 3 September 2026: refining all cameras together. It moves them by a gradient, we exchange whole cameras.
- GeoCalib, Veicht, Sarlin, Lindenberger and Pollefeys, ECCV 2024: which way is up in a picture. We use the [code and the weights](https://github.com/cvg/GeoCalib).

## Data

| Dataset | Licence | Used for | Scenes |
|---|---|---|---|
| uCO3D | CC BY 4.0 | setting the limits | 10 objects, all `val` |
| Wanderland | Apache-2.0 | setting the limits | 7 places: 3 `val`, 2 `train`, 2 that are not on the list |
| uCO3D | CC BY 4.0 | the comparison | tricycle (it also set limits), flamingo |
| Wanderland | Apache-2.0 | the comparison | room, street with floaters |

[The note](../../research/splat_to_dataset.md#58-first-results) names every scene. The flamingo, the room and the street were drawn by lot and set no limit. We used the splats and the cameras, not the photos. The 15 test scenes and all `locked` scenes stayed closed.

## Training

None yet. The network and its training are planned in [section 5.3 of the note](../../research/splat_to_dataset.md#53-the-network).

## Repeat the proofs

All commands start with `uv run python -m models.splat_to_dataset.` and the name of the script. Each one prints its forecast first.

| Command | What it shows | Result on 2026-12-26 |
|---|---|---|
| `prove_depth` | our depth on shapes that we built, so the right depth is known | 18 of 18 hold. The median is exact on planes behind each other, behind glass and behind a thin fence. Up to 39% of the mean depths lie in mid-air there |
| `prove_folder record` | writes the folder of one scene, for the next two | 100 photos and 93,770 start points |
| `prove_folder colmap` | COLMAP 4.2.1 opens the folder and finds its own points with our cameras | 5 of 5 hold. The cameras are the same. Its 11,656 points lie 0.39 px off, and its depth differs from ours by 0.5% in the middle |
| `prove_folder nerfstudio` | Nerfstudio 1.1.5 loads the folder and trains on it | 9 of 9 hold. With our command no camera moves. With its default settings it reaches 22.9 dB after 2,000 steps on photos that it did not use |
| `prove_cameras tricycle` | the comparison above for one scene | the table above |
| `first_look record`, `fit`, `draw` | the first look above. Then run `uv run evaluate dgfx-models-splat-to-dataset first_look/evaluation <folder>` | ours 32.5 and 20.4 dB, the real cameras 37.9 and 16.9 dB |
| `first_look explain` | why the sets differ, without a new training | the reasons above |
| `measure T4 room` | seconds and memory of each part | the table in Speed and price |

## Limits

- **On the path of the photographer its pictures teach less than the real ones,** 5.4 dB less around the tricycle. The first look above says why.
- **100 pictures are far too few for a building with corridors.** They were enough around an object.
- **It cannot tell a smooth surface that nobody photographed from a photographed one.** In the street 27 of 100 pictures show mostly such places, for example a flat dark roof.
- **It cannot tell a lone object from an object in poor surroundings.** Pass all its splats as `region`. Up is then a guess.
- **Up can be wrong.** On three of the first five objects it was 22 to 24 degrees off, against a truth that is itself rough. `up_certainty` tells you when little speaks for it, but it was also low in the room, where up was right.
- **Very large splats do not count as surface,** for example on a plain wall or a red cloth, because they look the same as places that were never photographed.
- **A splat with more than 2 million splats was never run as a whole.** The step that needs the most memory was tested with 4 million.

Three bad examples, the most broken pictures of our picker in the comparison, not picked by hand. They are in the last row of each sheet:

| Picture | What is wrong | Why |
|---|---|---|
| [Flamingo](../../research/splat_to_dataset/flamingo_ours.jpg), 10.4% broken | the floor is a field of long smears, and only the red feet show at the edge | it looks along the floor, which the photographer never did |
| [Tricycle](../../research/splat_to_dataset/tricycle_ours.jpg), 10.1% broken | the tricycle is cut off at the top, the cloth and the floor in front of it are smeared | the camera stands low and near |
| [Street with floaters](../../research/splat_to_dataset/street_with_floaters_ours.jpg), 10.0% broken | half of the picture is white glare, and the parking lot behind it falls apart | it stands at the edge of what was photographed |

## Licences

| Part | Licence | Commercial use |
|---|---|---|
| GeoCalib, code | Apache-2.0 | yes |
| GeoCalib, weights | CC BY 4.0 | yes, with credit |
| gsplat | Apache-2.0 | yes |
| COVER, nbv_gym. We wrote its score again for the comparison | MIT | yes |
| TRELLIS. We wrote its orbit again for the comparison | MIT | yes |
| COLMAP 4.2.1 and Nerfstudio 1.1.5, only used as tools in the proofs | BSD-3-Clause, Apache-2.0 | yes |
| The splats in the sheets, uCO3D and Wanderland | CC BY 4.0, Apache-2.0 | yes, with credit |

## Checked by eye

On 2026-12-26, by Claude Opus 5.6: all ten sheets in [research/splat_to_dataset](../../research/splat_to_dataset/). `*_ours.jpg` shows our first 16 cameras, the last 8 and the 8 most broken ones. `*_others.jpg` shows the six other ways. `first_look_1.jpg` and `first_look_2.jpg` show the worst pictures of the first look, where "Baseline" means the real cameras.

- **Tricycle.** The first 16 pictures are clean, and about 9 of them show the whole tricycle. Of the last 8, two show only blurred cloth and two are sharp close-ups of the wheels.
- **Flamingo.** You recognise it in most pictures, but it is often cut off, and the floor is made of long smears. One of the first 16 shows only green streaks.
- **Room.** Clean and a little grainy. The first 16 all stand in the dark lobby in front of the lifts, the last ones in the corridors.
- **Street.** The building, the stairs and the parking lot are clear. Two of the first eight cameras stand above a flat dark roof that no photo shows.
- **The other ways.** Random free places and the orbit show smears, splinters or black. The three ways that use our render check look much like ours, but COVER sees mostly floor and cloth around the tricycle. The real cameras stand nearer to the subject, and their pictures are cleaner.

- **First look, room,** five pictures: shards and smears stand where the corridor should be. The real cameras fail there too, but in two of the five you still recognise the lockers. With ours you do not.
- **First look, tricycle,** four pictures: in the worst one a dark piece of furniture in the corner is wrong, with both sets. In the other three I could not tell ours from the given splat at normal size.

No people and no readable number plates are in the sheets.
