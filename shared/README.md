# Shared code

What all models use. Import it as `shared`.

## Splats

```python
from pathlib import Path

from shared.converter import read_splat, write_splat
from shared.splats import SplatFileError

splat = read_splat(Path("room.spz"))
positions = splat.columns(("x", "y", "z"))
redder = splat.with_columns(["f_dc_0"], splat.columns(["f_dc_0"]) + 0.1)
write_splat(Path("room.ply"), redder)
```

- `read_ply` and `write_ply` in `shared/splats.py` keep every bit, every extra property, every comment and the order of the splats. Use them when a model must prove that it left some splats alone. Tables that follow the splats in a PLY get lost, for example the camera in files made by Apple's ml-sharp.
- `read_splat` and `write_splat` in `shared/converter.py` also handle the other formats, through the official converter [splat-transform](https://github.com/playcanvas/splat-transform). It reads `.compressed.ply`, `.sog`, `.spz`, `.splat` and `.ksplat`. It writes `.compressed.ply`, `.sog` and `.spz`. It cannot write `.splat` and `.ksplat`.
- A file that is broken, too large or of another kind ends in a `SplatFileError` with one sentence for the person who uploaded it. The limits are 4 GiB for the file, 6 GiB of memory and 10 minutes for the converter. 1 GiB of the disk always stays free.
- `splat.drawing` is the drawing setting a splat was trained with. It is stored as a comment in the PLY. [Drawing settings](#drawing-settings) explains them.

## Cameras

```python
from pathlib import Path

from shared.cameras import pinhole_cameras, read_colmap, write_nerfstudio

scene = read_colmap(Path("scene/sparse/0"))
cameras = pinhole_cameras(scene)
write_nerfstudio(Path("scene/transforms.json"), scene)
```

One convention everywhere: x points right, y down and z forward, and `world_to_camera` turns a point of the world into a point seen from the camera. Pixel (0, 0) is the corner of the picture, so the middle of the first pixel is (0.5, 0.5). `read_nerfstudio` turns Nerfstudio's axes into ours, and `write_nerfstudio` turns them back.

`pinhole_cameras` refuses photos with lens distortion. `read_colmap` and `write_colmap` keep them.

## Renderer

`render` draws a splat as a camera sees it. A loss on any part of the result can train the splat.

```python
from pathlib import Path

from shared.renderer import render, to_tensors
from shared.splats import read_ply

splat = to_tensors(read_ply(Path("room.ply")))
view = render(splat, camera, "web-viewer", background=(1, 1, 1), strongest=4)
```

It needs an NVIDIA GPU and gsplat. `gpu_image` in `shared/gpu_image.py` is an image for Modal that has both torch and gsplat. Add your own packages behind it, and `.add_local_python_source("shared")` last.

| Part of the result | What it holds |
|---|---|
| `drawing` | the setting that made the picture, see below. Write it into every result |
| `colour` | three numbers per pixel, over the `background`. They can be above 1 |
| `alpha` | how much of the pixel is covered, 0 to 1 |
| `depth` | the mean distance along the z axis of the camera, 0 where nothing is. `uv run evaluate` takes it as it is |
| `normals` | the direction of the surface in the axes of the world, turned towards the camera. For each splat it is the shortest axis |
| `features` | your own numbers per splat, handed over as `features` and blended like the colours |
| `rows`, `weights` | with `strongest=4`: the four splats that give the pixel the most, front to back, and how much each gives. A row of -1 means that there is no further splat. With `classic`, `antialiased` and `web-viewer-fast`, gsplat keeps them in a small memory that holds about 15 |

One backward pass tells how much of a picture every splat fills, in pixels:

```python
marks = torch.zeros(len(splat.positions), 1, device="cuda", requires_grad=True)
render(splat, camera, features=marks).features.sum().backward()
pixels_filled = marks.grad[:, 0]
```

Two smaller calls leave out what you do not need, which counts when you train:

```python
from shared.renderer import render_colour, render_features

colour = render_colour(splat, camera, "web-viewer-fast", background=(1, 1, 1))
numbers, alpha = render_features(splat, cameras, features)
```

- `render_colour` draws the same colours as `render` and nothing else.
- `render_features` blends only your own numbers, for one or many cameras of one picture size. `classic` and `antialiased` draw all cameras in one go: 48 pictures of 128 x 128 with 1 million splats take 0.3 seconds on a T4, one `render` for each camera 2.1 seconds. All of them are in memory at once. Those 48 took 8 GB, and with 4.4 million splats they did not fit on the card.
- `splat.pick(rows)` gives the same splats with only these rows, for example without the invisible ones.
- `seen_colours(splat, world_to_camera(splat, camera))` gives the colour of every splat as one camera sees it. It can be below 0, and `render` and `render_colour` cut it there.

### Drawing settings

Every program draws the same file a little differently, so a number without its drawing setting says nothing.

| Setting | What it does |
|---|---|
| `as-trained` | Takes the setting that is noted in the file, and `classic` if there is none. This is the default |
| `classic` | gsplat as it comes. Makes every splat wider by 0.3 square pixels and keeps its opacity, so small and far splats look stronger |
| `antialiased` | The antialiased mode of gsplat, wider by 0.1 square pixels. The opacity goes down by as much as the splat got larger |
| `web-viewer` | Radix 0.0.2 (`@sparkjsdev/radix`), which shows splats in the browser. Wider by 0.3 square pixels, and the opacity goes down. Opacity above 1 counts as 1 |
| `web-viewer-fast` | The rule of `web-viewer` drawn by gsplat, about as fast as `classic`. gsplat drops faint splats a little earlier, draws the edge of strong ones a little further out and lets no splat cover more than 99% of a pixel |
| `converter` | splat-transform 3.13.1. Opacity above 1, which it writes when it merges splats, becomes a solid core. Draws files with the antialiased mark by the rule of `antialiased` and all others by the rule of `classic` |

- Train with `classic` or `antialiased`, or with `web-viewer-fast` when the file is made for the browser only. Note the setting in the file with `splat.with_drawing("antialiased")`.
- Judge with `web-viewer` what people will see in the browser, never with `web-viewer-fast`.
- Compare two methods only when both were drawn with the same setting.
- A splat that comes too near to the camera is not drawn. `classic` drops it below a distance of 0.01, `web-viewer` and `web-viewer-fast` below 0.1, `antialiased` and `converter` below 0.2, all in units of the scene. In a very small scan, 0.2 can cut something off that `classic` still draws.
- The antialiased mark is a comment in a PLY and a bit in an `.spz`. Brush, Postshot and the converter use it, and we read and write it too. Radix 0.0.2 sets the bit in every `.spz` it writes, however the splat was trained. For such a file `as-trained` can be wrong.

How far the settings are apart, as PSNR in dB at 1280 x 960. A higher number means that they are closer:

| Near view / far view | Lizard, 786,233 splats | Lizard, merged to 10,000 | Raccoons, 932,560 splats | Raccoons, merged to 10,000 |
|---|---|---|---|---|
| `classic` and `antialiased` | 38.6 / 33.9 | 56.1 / 46.6 | 27.1 / 19.1 | 51.1 / 24.2 |
| `classic` and `web-viewer` | 37.9 / 33.8 | 19.1 / 17.9 | 27.2 / 23.4 | 23.2 / 14.9 |
| `classic` and `converter` | 48.1 / 45.8 | 28.2 / 27.0 | 26.1 / 16.7 | 32.3 / 16.2 |
| `antialiased` and `web-viewer` | 44.0 / 42.6 | 19.1 / 17.9 | 35.5 / 22.5 | 23.3 / 16.4 |
| `antialiased` and `converter` | 39.1 / 34.3 | 28.2 / 27.0 | 42.1 / 27.5 | 32.5 / 19.9 |
| `web-viewer` and `converter` | 38.1 / 34.3 | 21.7 / 20.4 | 33.9 / 19.8 | 25.1 / 18.2 |
| `web-viewer` and `web-viewer-fast` | 55.1 / 55.6 | 49.8 / 49.5 | 51.4 / 52.0 | 49.7 / 48.0 |

"Merged" files were made smaller by the converter and are the only ones here with opacity above 1.

Two things bring `web-viewer-fast` so close. It takes over the opacity and size rule of Radix, and it sorts the splats by their distance from the camera, where gsplat sorts them by depth. Which of the two counts more depends on the scene. On four large test scenes (bicycle, garden, stump and room, 1.5 to 5.1 million splats, eight views each), `classic` is 24 to 39 dB away from `web-viewer`. With the opacity and size rule it is 34 to 47 dB, and with the order as well 48 to 56 dB.

What a setting costs, for 932,560 splats at 1280 x 960 on a T4:

| Setting | `render` | `render` and train | `render_colour` | `render_colour` and train | Memory of `render` |
|---|---|---|---|---|---|
| `classic` | 23 ms | 57 ms | 10 ms | 34 ms | 0.9 GB |
| `antialiased` | 23 ms | 56 ms | 10 ms | 34 ms | 1.1 GB |
| `web-viewer-fast` | 26 ms | 62 ms | 12 ms | 38 ms | 1.2 GB |
| `web-viewer` | 383 ms | 1,290 ms | 370 ms | 1,271 ms | 3.1 GB |
| `converter` | 626 ms | 2,279 ms | 612 ms | 2,257 ms | 4.1 GB |

`uv run check-renderer` prints both tables and compares `converter`, `web-viewer` and `web-viewer-fast` with pictures of the two programs. Each row of this sheet shows the picture of the program, ours, and the difference times ten:

![Two scans drawn by the converter, by Radix and by us, with the differences](renderer-check.webp)

Scans: `hornedlizard` and `racoonfamily` from the [spz repository](https://github.com/nianticlabs/spz) of Niantic Labs, MIT.

## Fitting

`Fit` turns photos with cameras into a splat. It trains with gsplat on an NVIDIA GPU, in the image `gpu_image`.

```python
from pathlib import Path

from shared.fitting import Fit, read_photos, splat_from_points
from shared.splats import write_ply

photos = read_photos(scene.photos, scene.cameras)
start = splat_from_points(scene.points["position"], scene.points["colour"], 1_000_000)
fit = Fit(photos, start, steps=15_000, max_splats=1_000_000)
fit.train()
write_ply(Path("garden.ply"), fit.splat())
```

| Argument | What it is |
|---|---|
| `photos` | a list of `FitPhoto(picture, camera)`. The picture has 8 bits per colour and the size of its camera. Two more fields are optional: `weight`, where a photo with 2 counts twice as much as one with 1, and `mask`, which is true for the pixels that count |
| `start` | the splats to start from. `splat_from_points` makes them from 3D points with colours. A finished splat works too |
| `steps` | how long to train. The learning rates and the growth of the number of splats stretch with it. The default is 30,000, as in the published results |
| `max_splats` | the most splats that the result may have. Without it the number grows by the published rule, and nobody knows the end beforehand |
| `frozen` | one true or false per splat of `start`. Frozen splats stay the same bit for bit |
| `trained` | the values that may change: `positions`, `sizes`, `rotations`, `opacities` and `harmonics`, which are the colours. The default is all of them |
| `checkpoint` | a `Checkpoint` from `shared/modal_jobs.py`. The fit saves itself there, and after a stop the same call goes on from there |

- **To add splats beside others that must not change,** hand over all splats as `start`, mark the others as `frozen` and set `max_splats`. The frozen ones come first in the result, in their old order and with all their extra values.
- **To train only some values,** name them in `trained`, for example `["harmonics"]`. Then no splat is added, removed or moved to another row, and all other values stay the same bit for bit.
- The fit draws with the setting of `start`, which is `classic` or `antialiased`, and notes it in the result. For the second one, hand over `start.with_drawing("antialiased")`.
- The scale of the scene does not matter. The routine takes it from the places of the cameras.
- If there are no points, start from random places in the scene, as `random_start` in `shared/check_fitting.py` does.
- A fit with a limit makes splats smaller and fainter in every step, so that useless ones die and come back where they are needed. This is the published rule with one change: it touches only the splats that the photo of the step shows. With all splats, as published, the fit of a building fell apart, because each photo showed only a fifth of them.
- Input that cannot work ends in a `FitError` with one sentence.
- Two equal fits do not end in the same splat, because the GPU adds up in another order each time. The same small fit in `uv run check-fitting`, 5,000 splats for a made-up scene, ended between 35 and 40 dB in seven runs.
- `fit_with_gsplat` in `shared/fit_test_scenes.py` is a whole job on Modal that survives a restart.

### Against the published numbers

Fitted the way gsplat publishes it, without a limit, and measured on the held-out photos:

| Scene | Steps | | PSNR | SSIM | LPIPS alex | Splats |
|---|---|---|---|---|---|---|
| `bonsai` | 30,000 | ours | 32.05 | 0.940 | 0.129 | 1.26 million |
| | | [published](https://docs.gsplat.studio/main/tests/eval.html) | 32.06 | 0.941 | 0.132 | 1.25 million |
| `stump` | 30,000 | ours | 26.53 | 0.769 | 0.153 | 4.86 million |
| | | published | 26.53 | 0.768 | 0.153 | 4.81 million |
| `bonsai` | 7,000 | ours | 29.84 | 0.922 | 0.158 | 1.14 million |
| | | published | 29.66 | 0.922 | 0.162 | 1.17 million |
| `stump` | 7,000 | ours | 25.71 | 0.723 | 0.250 | 3.78 million |
| | | published | 25.62 | 0.720 | 0.253 | 3.71 million |

### What a fit costs

A fit of `bonsai` with 1 million splats, 255 photos of 1559 x 1039:

| Card | 1,000 steps | 15,000 steps | Price of the 15,000 steps |
|---|---|---|---|
| L4 | 32 s | 8.1 min | 0.13 USD |
| A10 | 24 s | 6.0 min | 0.12 USD |
| L40S | 12 s | 3.2 min | 0.12 USD |

The 15,000 steps are measured on the L40S and calculated for the other two. Reading the photos and preparing the start take another 0.5 to 1 minute. So all three cards cost the same, and the L40S is the fastest. The fit takes less than 2 GB of its memory. Without a limit, 30,000 steps cost 0.27 USD for `bonsai` and 0.63 USD for `stump`.

### InstantGS, only for test scenes

[InstantGS](https://github.com/jonggul2/InstantGS) is a second engine. On an L4 it trains a scene in 3 to 28 seconds. `fit_with_instantgs` in `shared/instantgs.py` starts it and gives back a normal splat with the drawing setting `antialiased`. It refuses every scene that is not one of the test scenes below. Parts of its code match code that forbids commercial use, so what it makes never trains a model and is never shipped. [context/DECISIONS.md](../context/DECISIONS.md) has the details.

## One photo to a thin splat

`DepthModel` finds the depth of one photo. `lift_photos` turns the photo into a splat of thin discs, one per pixel. `look_from` draws that splat from another camera and paints everything the photo does not show in pure green, which the [fill and repair model](../models/fill_and_repair/README.md) can fill.

```python
from dataclasses import replace

import numpy as np
from PIL import Image

from shared.photo_depth import DepthModel
from shared.photo_lift import lift_photos, look_from

model = DepthModel()
seen = model(Image.open("room.jpg"))
splat = lift_photos([seen])

aside = np.eye(4)
aside[0, 3] = -0.2 * np.median(seen.depth[~seen.sky])
camera = replace(seen.camera, world_to_camera=aside)
picture, known = look_from(splat, [seen], camera)
```

This looks from a camera that stands a little to the right of the photo. It needs an NVIDIA GPU. `photo_image` in `shared/photo_image.py` is `gpu_image` with the code and the weights of Depth Anything 3 in it.

| Part of `seen` | What it holds |
|---|---|
| `photo` | the photo, turned upright as its EXIF data say |
| `camera` | its lens. The camera stands in the origin and looks along z |
| `depth` | the distance along the viewing axis for every pixel, in metres. It means nothing where `sky` is true |
| `sky` | true where the photo shows the sky |
| `focal_from` | where the focal length comes from: `given`, `exif` or `guessed` |

- **Say the focal length if you know it:** `model(photo, focal=1200)`, in pixels of the photo. A cropped photo needs it, because its EXIF data still describe the whole photo. Without EXIF data the model guesses, and on photos 90 degrees wide the guess is 32 to 81% too long.
- **The depth is an estimate.** After one scale per photo it is 4.1% off, the mean over 28 places of the median error. In 19 of the 20 places with a known size, the true size was 0.9 to 1.4 times ours.
- **If you know the true camera,** move the photo there with `replace(seen, camera=true_camera, depth=seen.depth * scale)`.
- **With exact depth,** for example from a training scene, build a `PhotoDepth` yourself. A depth of 0 means that it is not known.
- **Make a photo smaller if its longer side has more than about 1,024 px.** Every pixel becomes a disc, and the depth networks only see 504 px anyway.
- **Two photos of one place:** `lift_photos([first, second])`. The second one adds only what the first one leaves unknown. If their exposure differs, bring their colours together first.
- The columns `photo`, `pixel_x` and `pixel_y` of the splat say which pixel a disc comes from.

`known` is true where the discs cover at least 95% of a pixel and its ray does not pass close behind something in the photo. The unseen side of that thing could be in the way there. With exact depth 2.6% of the known pixels were in truth covered by something nearer, and with this rule it is 1.7%. In return 0.9% of the right pixels turn green. `look_from(splat, [], camera)` leaves the rule out.

The discs are made for the setting `classic`, and they stay closed in `web-viewer` too. Seen from a second true camera, the visible part is 0.5 px off with exact depth (0.6 px in `web-viewer`) and 6.2 px with the depth of `DepthModel`. On a T4, depth, lift and one view together take about 0.5 s for a photo of 768 x 576 px and 0.8 s for one of 1,024 x 768 px.

![Six places: the photo, its lift from the side, the same with the rule, and the true photo from there](photo-lift-check.jpg)

This sheet shows the lift with exact depth. Photos: BlendedMVS, Yao et al., CVPR 2020, and TartanAir-V2, Wang et al., doi.org/10.57967/hf/8938, both CC BY 4.0.

The recipe of one flat disc per pixel follows [splat-repair](https://github.com/NicolasDrum/splat-repair) (Apache-2.0). No code is copied from it. All measurements are in [research/image_to_splat.md](../research/image_to_splat.md#depth-and-lift-measured).

## Test scenes

All models are measured on the same 15 scenes: nine of Mip-NeRF 360 and six rooms of Eyeful Tower. They are on the Modal volume `dgfx-models-test-scenes`. [data/test-scenes.json](../data/test-scenes.json) describes them: source, licence, photos, photo sizes and the SHA-256 checksum of every file.

```python
from shared.locked_scenes import open_test_scene

scene = open_test_scene("mipnerf360/garden", "evaluate")
for name, camera in scene.cameras.items():
    photo = scene.photos / name
```

The second argument says what you want to do, and it decides which photos you get:

| Purpose | Photos in `scene.cameras` |
|---|---|
| `"fit"` | the photos that may be used to make a splat of this scene |
| `"evaluate"` | the held-out photos |
| `"train"` | none, it ends in a `LockedSceneError` |

- `scene.cameras` holds a `Camera` for each photo, already in the size of the photo. The cameras of one room have different sizes, because each camera of the rig was corrected for its own lens. In `seating_area` the widths go from 638 to 827 pixels.
- `scene.points` holds the 3D points of the source, with `position` and `colour`.
- Up is not the same direction in all scenes, and we did not turn any of them. In the six rooms up is (0, 1, 0). The nine scenes of Mip-NeRF 360 state no up direction. Their photos say minus y, tilted by 14 to 46 degrees. A model that looks for a floor or for free space has to find up first.
- `scene.splat` and `scene.reference` are the paths of the two splats we make ourselves. `splat.ply` has the size in which people bring their scans, and `reference.ply` has at most 1 million splats. They are made from the `"fit"` photos only.

The job needs the volume and the list:

```python
import modal

from shared.locked_scenes import SCENE_LIST

volume = modal.Volume.from_name("dgfx-models-test-scenes")
image = (
    modal.Image.debian_slim()
    .uv_pip_install("numpy")
    .add_local_python_source("shared")
    .add_local_file(SCENE_LIST, "/root/data/test-scenes.json")
)
app = modal.App()


@app.function(
    image=image,
    volumes={"/test-scenes": volume.with_mount_options(read_only=True)},
)
def evaluate() -> None: ...
```

**Training code calls `refuse_test_scenes(*scenes)` with the names or paths of its scenes before it loads anything.** It stops with one sentence when one of them belongs to Mip-NeRF 360 or Eyeful Tower, in any common spelling. It knows names and not pictures, so a renamed copy of a photo gets through.

A scene folder on the volume, for example `mipnerf360/garden/`:

| Path | What it holds |
|---|---|
| `images/` | the photos to fit and the held-out photos, byte for byte as the authors publish them |
| `sparse/0/` | the cameras as a COLMAP model in the size of the photos, and the 3D points. The list of photos that see a point is left out |
| `splat.ply`, `reference.ply` | our two splats, described below |

### The two splats of each scene

- `splat.ply` is made with InstantGS, with the quality settings of its authors but with whole splats. It is an `antialiased` file. InstantGS decides the number of splats itself. In four rooms (`seating_area`, `office_view2`, `lounge_room` and `workshop2`) these are fewer than in `reference.ply`.
- `reference.ply` is made with our routine: 15,000 steps, at most 1 million splats. It is a `classic` file.

In each cell the first number belongs to `splat.ply` and the second one to `reference.ply`. They are measured on the held-out photos, each with the drawing setting of its file: all of them in Mip-NeRF 360, and every third one in the rooms. `splat.ply` was made on an L4 and `reference.ply` on an L40S. The last column is about `reference.ply` alone: the share of its splats that are dead, which means an opacity under 0.005.

| Scene | PSNR | SSIM | LPIPS alex | LPIPS vgg | Splats | Minutes | USD | Dead |
|---|---|---|---|---|---|---|---|---|
| `mipnerf360/bicycle` | 25.92 / 24.95 | 0.792 / 0.749 | 0.156 / 0.224 | 0.189 / 0.245 | 5,147,428 / 1,000,000 | 0.9 / 3.1 | 0.016 / 0.113 | 1.8% |
| `mipnerf360/garden` | 28.18 / 26.60 | 0.874 / 0.838 | 0.078 / 0.123 | 0.104 / 0.153 | 4,343,717 / 1,000,000 | 0.8 / 2.7 | 0.015 / 0.099 | 0.3% |
| `mipnerf360/stump` | 27.46 / 26.23 | 0.809 / 0.762 | 0.132 / 0.199 | 0.183 / 0.245 | 4,434,141 / 1,000,000 | 0.8 / 3.0 | 0.015 / 0.110 | 1.0% |
| `mipnerf360/flowers` | 22.66 / 21.51 | 0.654 / 0.594 | 0.267 / 0.363 | 0.284 / 0.360 | 5,005,009 / 1,000,000 | 1.0 / 3.3 | 0.018 / 0.122 | 1.4% |
| `mipnerf360/treehill` | 23.66 / 22.91 | 0.668 / 0.640 | 0.281 / 0.388 | 0.286 / 0.350 | 5,303,712 / 1,000,000 | 0.7 / 2.8 | 0.014 / 0.102 | 1.7% |
| `mipnerf360/bonsai` | 32.95 / 31.74 | 0.945 / 0.943 | 0.118 / 0.126 | 0.192 / 0.200 | 1,276,484 / 1,000,000 | 0.8 / 4.0 | 0.016 / 0.144 | 4.6% |
| `mipnerf360/counter` | 29.69 / 28.86 | 0.911 / 0.911 | 0.145 / 0.150 | 0.191 / 0.193 | 1,355,003 / 1,000,000 | 0.8 / 3.7 | 0.015 / 0.134 | 3.0% |
| `mipnerf360/kitchen` | 32.27 / 30.83 | 0.931 / 0.926 | 0.090 / 0.101 | 0.121 / 0.131 | 1,413,668 / 1,000,000 | 0.8 / 4.4 | 0.016 / 0.158 | 1.3% |
| `mipnerf360/room` | 32.46 / 31.60 | 0.926 / 0.925 | 0.151 / 0.153 | 0.204 / 0.206 | 1,507,505 / 1,000,000 | 0.6 / 3.1 | 0.012 / 0.113 | 4.8% |
| `eyefultower/apartment` | 25.62 / 25.94 | 0.857 / 0.857 | 0.316 / 0.309 | 0.296 / 0.292 | 1,094,808 / 1,000,000 | 0.8 / 2.8 | 0.016 / 0.102 | 17.5% |
| `eyefultower/seating_area` | 33.22 / 32.07 | 0.945 / 0.944 | 0.135 / 0.120 | 0.184 / 0.164 | 905,237 / 1,000,000 | 0.7 / 4.0 | 0.012 / 0.147 | 3.9% |
| `eyefultower/office_view2` | 23.31 / 23.77 | 0.817 / 0.827 | 0.308 / 0.268 | 0.294 / 0.268 | 825,315 / 1,000,000 | 0.6 / 3.5 | 0.011 / 0.126 | 4.9% |
| `eyefultower/riverview` | 25.99 / 22.68 | 0.848 / 0.838 | 0.262 / 0.267 | 0.274 / 0.260 | 1,188,274 / 1,000,000 | 1.0 / 3.7 | 0.019 / 0.136 | 4.4% |
| `eyefultower/lounge_room` | 36.74 / 34.68 | 0.971 / 0.975 | 0.069 / 0.050 | 0.120 / 0.090 | 254,106 / 1,000,000 | 0.2 / 2.8 | 0.003 / 0.100 | 25.0% |
| `eyefultower/workshop2` | 29.64 / 29.46 | 0.922 / 0.936 | 0.112 / 0.075 | 0.149 / 0.102 | 545,983 / 1,000,000 | 0.2 / 2.3 | 0.004 / 0.085 | 5.6% |

All 15 files `reference.ply` are older than [today's rule](../context/DECISIONS.md) for fits with a limit of splats. `lounge_room` (25.0%) and `apartment` (17.5%) were made with the old rule and are weak references.

On the seven scenes for which InstantGS has published numbers, `splat.ply` has a mean of 29.85 dB, and the authors have 29.63 dB. `reference.ply` has 28.69 dB there. gsplat publishes 29.18 dB for the same limit of 1 million splats, but with 30,000 steps, twice as many as ours. We did not fit with a limit and 30,000 steps, so the routine with a limit is not compared with its published number.

This sheet shows the worst view of three scenes: `splat.ply` under "Ours", `reference.ply` under "Baseline" and the photo under "Truth". We looked at such sheets of all 15 scenes. The faults sit in far trees, at the edges of the picture, behind windows, and on smooth tables and doors seen from close by. `reference.ply` has more of them. In `riverview` the landscape outside the windows is blurred, more so in `reference.ply`, which is 3.3 dB below `splat.ply` there.

![The worst held-out views of riverview, garden and stump, drawn from both splats, beside the photo](test-scenes-check.jpg)

To make them again:

```sh
uv run fit-test-scenes fit large
uv run fit-test-scenes fit reference
uv run fit-test-scenes compare outputs/test-scenes large reference
uv run fit-test-scenes publish
uv run check-test-scenes --record-splats
```

Names of scenes behind `large`, `reference` or `publish`, or behind `--scenes` for `compare`, choose some of them. `fit published` fits the way gsplat publishes it, and `compare` then also checks the result against the numbers of the authors. The picture sheets of `compare` show flowers and treehill too, so never commit those.

### Copy and check

`uv run copy-test-scenes` copies the scenes that have no checksums in the list yet. With names behind it, it copies those scenes again and complains if the result differs from the list. After you put splats on the volume, `uv run check-test-scenes --record-splats` writes their checksums into the list. Name the scenes to record only some of them.

## Training scenes

`shared/training_scenes.py` chooses and opens the scenes that models learn from. [docs/training-scenes.md](../docs/training-scenes.md#use-the-scenes-in-training) shows how.

## Jobs on Modal

Start every job through `run_job`:

```python
import modal

from shared.modal_jobs import Job, paid, run_job

app = modal.App()
image = modal.Image.debian_slim().add_local_python_source("shared")


@app.function(image=image)
@paid
def double(number: int) -> int:
    return 2 * number


def main() -> None:
    job = Job(
        name="double",
        work="compressor",
        note="doubles three numbers",
        gpu="L4",
        expected_minutes=1,
        max_minutes=5,
        containers=3,
    )
    print(run_job(job, double, [(1,), (2,), (3,)]))
```

What `run_job` does:

1. It reads today's prices from Modal and prints what the run is expected to cost and what it costs at worst.
2. It refuses the run if the worst case is above 10 USD, or if it could bring the month above 50 USD. The month is what Modal has billed for our apps plus the worst case of every run that has started and is not billed yet. These runs are kept in one place on Modal, so runs of other sessions and branches count too.
3. It adds a row to `gpu_runs.csv` and fills in the actual cost at the end. The name of a run ends with eight random characters, so two runs that start in the same second get a reservation, a row and a bill each.
4. It ends every container when `max_minutes` are over, retries included. Containers stop 10 seconds after their last input.
5. When inputs fail, it still finishes the others and closes the run with its cost. Then it raises `FailedInputsError`. `error.answers` holds the good answers by their place in the input, and `error.exceptions` says what went wrong.

Modal also bills the time in which it builds an image, and the forecast does not know about it. The first run with `gpu_image` cost about 0.07 USD more for that. The finished image stays on Modal for all later runs.

Name the GPU, cores and memory in the `Job` and not in `@app.function`. A long job saves its state with `Checkpoint`, looks for that file when it starts, and goes on from there when Modal restarts it.

Two things on Modal can cost more than you expect:

- A container that dies because it has too little memory is started up to 8 times, and every try is billed. Only `max_minutes` ends it.
- The answers of a run travel to the command that started it. When that command dies, they are lost, although the run goes on and is billed. Write results that are worth more than a few cents to a volume.

`uv run modal-spend` shows this month's cost and everything of ours that still exists on Modal. Three hours after a run it also replaces the cost in `gpu_runs.csv` with the amount that Modal billed. Storage on volumes is not part of the sum, because Modal's billing report leaves it out.

The sum covers one Modal workspace. Runs on another account do not count, so stay on the account that is active.

## Runs that the web app starts

`shared/app_jobs.py` holds the steps, the progress and the locked commands of a run that the web app starts for a person. [docs/add-a-model-page.md](../docs/add-a-model-page.md) shows how a job function uses it. These runs do not go through `run_job`, because the server has its own limits and counts their cost.

## Evaluation

One command measures every model, so that all model cards use the same numbers:

```sh
uv run evaluate <volume> <folder> <output>
```

It reads the pictures from a folder on a Modal volume, measures them on a T4 and writes the result into a local folder. The start, the cost limits and the run log are those of `run_job`.

### What goes in

Write the pictures to the volume of your model and put `evaluation.json` beside them. This code writes the file, and all paths in it count from its folder:

```python
from shared.evaluation import Evaluation, Method, View, write_evaluation

evaluation = Evaluation(
    work="compressor",
    held_out="every 8th photo",
    credit="Photos: Mip-NeRF 360 by Jonathan T. Barron and others, CC BY 4.0",
    methods={
        "start": Method("Untrained start", drawing="classic"),
        "baseline": Method("SPZ 4.0, MIT", drawing="classic"),
        "ours": Method("Ours", drawing="classic", usd_per_run=0.002),
    },
    views=(
        View(
            scene="counter",
            name="DSCF5857",
            distance="near",
            truth="counter/DSCF5857.JPG",
            pictures={
                "start": "counter/DSCF5857-start.png",
                "baseline": "counter/DSCF5857-baseline.png",
                "ours": "counter/DSCF5857-ours.png",
            },
            depths={"ours": "counter/DSCF5857-ours.npy"},
            camera=camera,
        ),
    ),
)
(folder / "evaluation.json").write_bytes(write_evaluation(evaluation))
```

| Name | What it is |
|---|---|
| `work` | the name of the row in `PLAN.md` |
| `methods` | `ours` is required. `baseline` gets its own column on the picture sheets. Other names are free |
| `drawing` | the drawing setting that made the pictures, or `None` if no splat was drawn |
| `distance` | `near` or `far`, seen from what the model got as input. Both get their own table and sheets |
| `truth` | the held-out photo. `None` on purpose if there is none. The view then counts only for the agreement |
| `pictures` | one picture per method, 8 bits per colour, in the size of the truth, without see-through pixels. `None` if the method made none, which counts as a failure |
| `depths` | optional, for the agreement: a `.npy` file with one number per pixel, the distance along the z axis of the camera in the units of the cameras. 0 or not a number means unknown |
| `camera` | a `Camera` in the size of the picture, needed for the agreement. Use `camera.resized` if the pictures are smaller than the photos. The cameras of `open_test_scene` already have the size of the photos |
| `input` | optional: the photo that the model got, shown on the sheets |
| `mask` | optional: a grey picture in the size of the truth, white where the model had to work |
| `splat` | optional: the name of the splat that was drawn. Needed only if a scene has several, for example one per input photo, because views of different splats are not compared with each other |

### What comes out

- `result.json`: every number per view, per scene and over all scenes, the sample size of each number, the failures with their reasons, the drawing settings, the versions and what each number means.
- `table.md`: the tables for the model card, with the sample size, the difference to each other method and its range over the scenes, the failures and the three worst views. You write what went wrong in them.
- `sheet-near-1.jpg`, `sheet-far-1.jpg` and so on: input, ours, baseline and truth, 1,600 pixels wide and under 300 KB. The first sheet shows the three worst views of ours. The next ones show the worst view of every other scene, and more views if there are few scenes. A line shows the edge of the mask in every picture but the input, which may come from another camera. Pictures of the scenes flowers and treehill never go into git.

### How to read the numbers

- PSNR, SSIM and `lpips_alex` are the numbers that gsplat publishes. `lpips_vgg` is the one in the published tables of Gaussian splatting, which leave the colours at 0 to 1 for it. Compare a number only with one that was made the same way.
- Inside a mask, only the pixels inside count. The truth is put in place of everything outside first, because SSIM and LPIPS also look at the surroundings of a pixel.
- DreamSim is the ensemble of three networks that its authors recommend, version 0.2.1. It squeezes a picture to 224 x 224 pixels and says how alike two pictures look as a whole. It does not see fine detail, so read it next to LPIPS.
- DreamSim has no map of errors. So inside a mask it compares the smallest square around the mask, at least 224 pixels wide, with the truth put in place of everything outside the mask. In a whole picture a small mask would always look nearly right. Compare this number only with one that was made the same way.
- The agreement moves each pixel into the nearest other view of the same splat. `Agreement` compares the colours where both views see the same surface. `Conflicts` is the part of the pixels where the other view looks through that surface. `Seen twice` is the part of the picture that could be compared. A blurred picture agrees easily, so never read the agreement alone.
- A mean goes first over the views of a scene and then over the scenes. It counts only views where every method delivered, so that a method cannot gain by failing on hard views.
- A broken, missing or wrongly sized picture of a method is a failure of that method, and the run goes on. A problem with the truth, the input, the mask or `evaluation.json` ends the run in one sentence.

### Measure inside your own job

A test with hundreds of fits need not write its pictures to a volume first. `with_picture_metrics` adds the same networks to your image:

```python
from shared.evaluate import with_picture_metrics
from shared.gpu_image import gpu_image

image = with_picture_metrics(gpu_image).add_local_python_source("shared")
```

`PictureMetrics("cuda").compare(picture, truth)` from `shared/picture_metrics.py` then returns PSNR, SSIM and both LPIPS of one picture, as the command does. DreamSim comes only from the command. The arrays hold 8 bits per colour. The table of a model card still comes from the command, or is compared with it.

## Checks

Each command compares our code with something from outside and prints one line per statement.

| Command | What it compares with | Where it runs |
|---|---|---|
| `uv run check-files` | the official converter, sample files of its authors, files broken on purpose | here |
| `uv run check-cameras` | camera files of two real scenes, written by COLMAP and Nerfstudio | here |
| `uv run check-on-modal` | the same two checks, and COLMAP itself reading our files | Modal, less than 0.02 USD |
| `uv run check-renderer` | answers known by hand, pictures drawn by the official converter and by the web viewer Radix, two real scans | Modal, less than 0.10 USD |
| `uv run check-fitting` | the loss of gsplat's own trainer, a made-up scene that is known exactly, frozen splats and values bit for bit, a fit that stops and goes on | Modal, less than 0.03 USD |
| `uv run check-photo-lift` | walls, a floor and a post known by hand, exact depth and true second cameras in twelve places, the time per photo | Modal, less than 0.05 USD |
| `uv run check-test-scenes` | the committed checksums of all test scenes, the held-out photos that the sources name, a scene damaged on purpose, training code that asks for a test scene | Modal, less than 0.02 USD |
| `uv run check-evaluation` | torchmetrics as gsplat uses it, scikit-image, the example that the authors of DreamSim publish, answers known by hand, and the whole command on real photos | Modal, less than 0.05 USD |
| `uv run check-training-scenes` | the list of the training scenes, their scene files, OpenCV, points carried from photo to photo | Modal, less than 0.05 USD |
| `uv run check-jobs` | two runs that start in the same second, a run that dies, a run that never ends, a run in which one input fails, runs above the limits | Modal, less than 0.01 USD |
