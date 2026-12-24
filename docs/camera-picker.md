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
| `count` | how many cameras you want | it stops when 50 more cameras would add less than 1%, or at 600 |
| `size`, `field_of_view` | width and height in pixels, and the angle from the left to the right border in degrees | 1024 x 768, 75 degrees |
| `region` | the part that must be seen, as a `Box(low, high)` or as the row numbers of its splats | the whole splat |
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
| More cameras for a set that is too small | `pick_cameras(splat, count=20, existing=cameras)` |
| Leave out a part, or look at it more often | `weights` with 0 for the splats of that part, or with 2 |
