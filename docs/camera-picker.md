# Camera picker

A finished splat goes in. Out come the places where a person should stand with a camera to record all of it. It needs no photos, no real cameras and no training.

## Call it

It runs on an NVIDIA GPU. `with_camera_picker` adds what it needs to the shared image for Modal:

```python
from shared.camera_picker.image import with_camera_picker
from shared.gpu_image import gpu_image

image = with_camera_picker(gpu_image).add_local_python_source("shared")
```

Inside the job:

```python
from pathlib import Path

from shared.camera_picker.picker import pick_cameras
from shared.splats import read_ply

splat = read_ply(Path("room.ply"))
picked = pick_cameras(splat, count=128)
```

`picked.cameras` are cameras as in [shared/README.md](../shared/README.md#cameras), so `render(splats, camera)` takes them as they are.

| You may also say | What it does | Without it |
|---|---|---|
| `count` | how many cameras you want | it stops when 50 more cameras would add less than 1%, or at 600. We tried it on one scene, the tricycle, and there it went up to 600 |
| `size`, `field_of_view` | width and height in pixels, and the angle from the left to the right border in degrees | 1024 x 768, 75 degrees |
| `region` | the part that must be seen, as the row numbers of its splats or as a `Box(low, high)` from `shared.camera_picker.explore` | the whole splat |
| `existing` | cameras that you have already. What they see counts as done, and they do not come back in the answer | none |
| `weights` | one number per splat, 0 or more. A part with twice the weight counts twice | all the same |
| `seed` | another number gives another set of the same kind | 0 |

The answer, `Picked`, holds:

| Part | What it is |
|---|---|
| `cameras` | the cameras in the order in which they were chosen, the most useful first. The first 32 of 128 are a good small set |
| `surface` | after each camera: the share of the surface that some camera sees |
| `directions` | after each camera: the share of all pairs of surface and viewing direction that are seen |
| `up`, `up_certainty` | which way is up in the axes of the file, and how much of the evidence speaks for it, 0 to 1 |
| `warnings` | what you should know, in plain words. Show them to the user |

It raises `CameraPickerError` when no place in the splat shows anything worth a photo.

## What to pass for each job

| Job | Call |
|---|---|
| Record a whole place | `pick_cameras(splat)` |
| A fixed number of pictures | `pick_cameras(splat, count=64)` |
| Around one painted spot | `pick_cameras(splat, count=8, region=rows)` with the row numbers of the painted splats. It stands around the spot, looks at its middle and keeps the way free |
| A single object without surroundings | `pick_cameras(splat, count=64, region=np.arange(len(splat)))`. Without the region the cameras stand much too near. Nothing below the object says which way is up, so the pictures may be tilted, and a warning says so |
| More cameras for a set that is too small | `pick_cameras(splat, count=20, existing=cameras)` |
| Leave out a part, or look at it more often | `weights` with 0 for the splats of that part, or with 2 |

## Time, memory and price

100 cameras of 1024 x 768 pixels, measured on a T4 on 2026-12-26. The price is for the card, 2 cores and 12 GiB of memory.

| | Tricycle, 250,000 splats | Room, 2 million splats |
|---|---|---|
| All | 32 s, 0.006 USD | 120 s, 0.024 USD |
| Looking around | 14 s | 85 s |
| Up | 8 s | 24 s |
| Counting what every picture shows | 5 s | 4 s |
| Choosing and exchanging | 1 s | 1 s |
| Most memory on the card | 6.6 GB | 8.1 GB |

The number of cameras hardly matters, because nearly all of the time goes into looking around. **Take the T4.** An L4 was about 20% faster and costs about as much more. The table holds up to 2 million splats. The step that needs the most memory was also tested with 4 million, where it takes 5.1 GB.

## How it works

1. It looks around at 1,000 free places near a surface, in all directions at once.
2. It finds the floor or the table. GeoCalib, a public network, judges between the candidates by looking at test pictures. That gives up.
3. It keeps the places and the pictures that look nearly as good as the best ones of the same splat, and tries up to 1,360 more places near them. Where nobody stood with a camera, a splat falls apart, so the sharp pictures lie where the photographer walked.
4. It takes the camera that shows the most new pairs of surface and viewing direction, again and again. Then it exchanges cameras until no exchange helps.

A detailed or shiny area gets no more cameras than a plain wall. [Section 5.2 of the research note](../research/splat_to_dataset.md#52-steps-at-run-time) has every step with its limits, and what did not work.

**The same splat and the same seed give the same cameras** on the same kind of card. Only `up_certainty` can differ a little.

## What it cannot do

- It cannot say how many pictures a training needs. 100 were enough around an object and far too few for a building with corridors: half of what you see there was in at most 3 pictures from a similar side.
- It does not know where the photographer walked. Around a tricycle, a splat learned from its pictures was 5.4 dB worse on that path than one learned from the real cameras, and 2.4 to 3.5 dB better at other clean places.
- It cannot tell a smooth surface that nobody photographed from a photographed one. On a street, 27 of 100 pictures showed mostly such places, for example a flat dark roof.
- It cannot tell a lone object from an object in poor surroundings. Pass all its splats as `region`.
- It can be wrong about up. Look at `up_certainty`, or turn the splat before you call it.
- It does not count very large splats as surface, for example those of a plain wall, because places that were never photographed look the same.

[The model card of splat to dataset](../models/splat_to_dataset/README.md#result) compares it with six other ways to place cameras.

## Credits

The weights of [GeoCalib](https://github.com/cvg/GeoCalib) (Veicht, Sarlin, Lindenberger and Pollefeys, ECCV 2024) are under CC BY 4.0. Name them wherever you ship something that uses the picker.
