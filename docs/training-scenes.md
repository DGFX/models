# Training scenes

Our models train on the scenes in [data/scenes.csv](../data/scenes.csv) and on nothing else. The files are on one Modal volume, `dgfx-models-training-scenes`, so nobody has to download or convert a scene again. [data/DATASETS.md](../data/DATASETS.md) says why we may use each source.

## How much there is

| Source | Scenes | train / val / locked | Photos | Splats | GB | USD |
|---|---|---|---|---|---|---|
| uCO3D | 1,300 | 1,070 / 130 / 100 | 85,602 | 1,300 | 90.0 | 0.57 |
| Wanderland | 271 | 150 / 101 / 20 | 49,820 | 270 | 160.3 | 1.10 |
| BlendedMVS | 109 | 92 / 11 / 6 | 17,654 | 0 | 19.0 | 0.36 |
| SplatPipe | 25 | 18 / 3 / 4 | 7,334 | 19 | 2.5 | 0.07 |
| TartanAir V2 | 44 | 36 / 4 / 4 | 8,548 | 0 | 4.0 | 0.06 |
| NVIDIA PPISP | 8 | 6 / 2 / 0 | 2,585 | 0 | 1.1 | 0.01 |
| Megalith | 3,000 | 2,800 / 100 / 100 | 3,000 | 0 | 1.0 | 0.21 |
| Work for several sources | | | | | | 0.39 |
| **Together** | **4,757** | **4,172 / 351 / 234** | **174,543** | **1,589** | **278** | **2.78** |

"Splats" counts the scenes that come with a finished splat. GB is the size on the volume. USD is what Modal billed for the copy, the trials and the checks.

1,385 scenes show an object, 154 a street, 110 a room, 69 nature and 39 a building. The other 3,000 are single photos.

## Files of a scene

Every scene has one folder on the volume, `<source>/<scene>/`. A part that the source does not have is left out.

| Path | What it holds |
|---|---|
| `scene.json` | What the scene is, see below. It is written last, so a folder without it is not finished |
| `images/<photo>` | The photos as JPEG, at most 1,024 px on the long side, without lens distortion |
| `masks/<photo>.png` | A mask in the size of its photo, 0 or 255. `scene.json` says what white means. In a few scenes only some of the photos have one, and then `notes` says so |
| `depth/<photo>.tif` | 32-bit float: the distance along the viewing axis of the camera, in the units of the scene. 0 means no value. The map can have fewer pixels than the photo, but it shows the same view |
| `sparse/0/` | The cameras of these photos as a binary COLMAP model: pinhole, x right, y down, z forward, world to camera. `points3D.bin` is empty |
| `sparse/all/` | The cameras of the whole recording, when the source has more of them than we have photos. They have the size of the photos or the video at the source |
| `points.ply` | The 3D points of the source: `x`, `y`, `z` as float and `red`, `green`, `blue` as uchar |
| `splat.ply` | The finished splat of the source with every value at full precision. Splats of objects have one more property, `object`: 1 for the object, 0 for the background. In 190 of the uCO3D objects the source does not mark them, and then `notes` says so |
| `splats/<name>.ply` | A splat that we fitted to the photos ourselves, see [our own splats](#our-own-splats). Every value is a 32 bit float |
| `splats/<name>.json` | How we made it: the settings, the photos that trained it, and the numbers of each photo that judged it |
| `splats/<name>.jpg` | Three of the photos that judged it, the last one is the worst. Below them is what the splat shows |

`<photo>` is the full file name, so the mask of `images/kf_000001.jpg` is `masks/kf_000001.jpg.png`. This is the rule of COLMAP. The names of the PPISP photos start with a folder for each camera, for example `nikon/DSC_3893.jpg`. Photos, cameras, points and splat share one world.

## `scene.json`

| Field | What it holds |
|---|---|
| `source`, `scene`, `url`, `revision`, `licence`, `credit` | Where the scene comes from, and the words to print when we show it |
| `kind` | `object`, `room`, `building`, `street`, `nature` or `single photo` |
| `units` | `metres` or `unknown` |
| `up` | The up direction of the world as three numbers, or `null` when it is not known |
| `defects` | The defects that the source itself names |
| `notes` | What we found ourselves, for example that a splat is cropped |
| `mask_white` | `object`: white is the object. `keep`: white is safe to use, black hides something that does not belong to the place. That can be a whole person, or only a head or a number plate that the source painted over. `notes` says so |
| `roles` | `train`, `val` or `unknown` for each photo of the recording: whether it trained the splat of the source |
| `splat_scores` | How well the splat of the source shows the photos that did not train it: the mean `psnr`, `ssim`, `lpips_alex` and `lpips_vgg`, and the number of these photos |
| `captions`, `scores` | What the source says about the scene and about the quality of its splat |
| `counts` | The number of photos, masks, depth maps, splats and points, and the size in bytes |
| `camera_check` | For each part of the scene whether it fits the photos, with the error we measured, and the photos to leave out, see below |

## Splits

Each scene has one split, and only the list knows it.

- `train`: models learn from these scenes.
- `val`: for choosing settings.
- `locked`: the last exam, the same for all models. Never train on these scenes and never choose anything with them.

The split belongs to the place. Two scenes of the same place have the same value in the column `place` and the same split. A split never changes. A new scene can join `train` or `val`, but not `locked`.

`pnpm test` checks the list: every scene has a licence we allow, a kind and a split, no place is in two splits, and the locked scenes are still the ones we chose. It also checks [data/splats.csv](../data/splats.csv), the list of our own splats: each has at most a million splats, the good one is there, and nothing in it comes from another split. Two columns are only for this check. `tier` is the group into which Wanderland sorts its scenes, and `photo_roles` says whether we know which photos a splat was made from.

## Use the scenes in training

`shared/training_scenes.py` chooses and opens the scenes, so no model has to know how our files are named. It needs only NumPy and Pillow, which `gpu_image` has.

```python
import modal

from shared.gpu_image import gpu_image
from shared.modal_jobs import Job, paid, run_job
from shared.training_scenes import (
    choose_training_scenes,
    open_training_scene,
    scene_volume,
    with_scene_lists,
)

app = modal.App(image=with_scene_lists(gpu_image.add_local_python_source("shared")))


@app.function(volumes={"/scenes": scene_volume})
@paid
def look(name: str) -> tuple[int, float]:
    scene = open_training_scene(name, "train")
    (splat,) = scene.splats
    photo = splat.fair_photos[0]
    brightness = photo.read_picture()[photo.read_usable_mask()].mean()
    return len(splat.fair_photos), float(brightness)


def main() -> None:
    names = choose_training_scenes(
        "train", sources=["wanderland"], needs=["splat"], count=3
    )
    job = Job("look", "training scenes", "example", expected_minutes=1, max_minutes=5)
    print(run_job(job, look, [(name,) for name in names]))
```

**Choose.** `sources`, `kinds` and `needs` narrow the choice, and all of them can be left out. `count` takes a share by chance. The same `seed` gives the same scenes again, and a larger share contains the smaller one. `needs` knows these words:

| Word | The scene has |
|---|---|
| `cameras` | photos with cameras. Single photos have none, and 701 uCO3D objects have only a splat |
| `depth`, `splat`, `points`, `up` | depth maps, a finished splat, 3D points, a known up direction |
| `mask` | masks that show where the object is |
| `own splats` | a good splat and bad ones that we fitted ourselves |

**Open.** `open_training_scene` reads only the small scene file. Everything else is read when you ask for it.

| You write | You get |
|---|---|
| `scene.photos` | The photos in the order of their names. The ones in `wrong_photos` never come out |
| `photo.camera` | Its camera, in the size of the photo. `None` for single photos |
| `photo.read_picture()` | Red, green and blue as `uint8` |
| `photo.read_depth()` | `values`, where 0 means no value, and a `camera` in the size of the depth map. `None` when there is no depth. The sky in TartanAir has a very large value |
| `photo.read_usable_mask()` | True for the pixels that may be used. False where the source hides something, and in the nine BlendedMVS places with a turning object also where there is no depth. A photo without a mask is true everywhere |
| `photo.read_object_mask()` | True where the object is, or `None` |
| `scene.splats` | A list with the splat that came with the scene, or an empty one |
| `scene.own_splats` | A list with the splats that we fitted to its photos, the good one first |
| `splat.path`, `count`, `drawing` | Its file, the number of splats, and the setting in which it was trained and has to be drawn. The file has a mark for this setting, so `read_ply` knows it too |
| `splat.name`, `made` | `source`, `good` or the name of its flaw, and one sentence on how it was made |
| `splat.training_cameras` | The names of all cameras that trained it, also of photos that we do not have. `None` when nobody knows |
| `splat.trained_on` | Our photos that trained the splat. `None` when nobody knows |
| `splat.fair_photos` | The photos that are fair for judging the splat, because it was not trained on them. Empty when nobody knows, as in SplatPipe. All splats in `own_splats` of a scene have the same ones |
| `splat.scores` | The mean PSNR, SSIM and LPIPS (AlexNet and VGG16) on the fair photos. Empty when it was not judged |
| `scene.read_points()` | The 3D points with `position` and `colour`, or `None` |
| `scene.recording_cameras` | The cameras of the whole recording by name, also of photos that we do not have. They can have another picture size than our photos |
| `scene.up`, `units`, `notes`, `defects`, `verdicts`, `licence`, `credit` | What this page says about them |

- **Parts with the verdict `no` stay out**, and `choose_training_scenes` prints how many scenes it left out for that. Name the parts in `accept_wrong`, in both calls, to get them anyway. Parts with `unknown` come out.
- **The first word is the split that you want**, `"train"` or `"val"`. A scene of another split does not open. The locked scenes open only with `"final table"`. Use it once, for the final table of a finished model.
- **Many scenes at once need more containers, not more threads.** A container needs 0.06 to 0.08 seconds for each scene that it opens, with 4 threads and also with 32. The first read of a photo or a depth map takes about 0.1 seconds, of all cameras or the 3D points 0.2, and of a splat 0.4. The slowest took 3 seconds.
- `uv run check-training-scenes` opens every scene of `train` and `val` on Modal and compares it with the list and its scene file. In some scenes of every source it also compares the pixels with OpenCV and carries points from photo to photo. It costs less than 0.05 USD.

## How we checked the cameras

A wrong axis would spoil every model later. So `uv run check-scene-cameras <source> --write` tests each scene that has cameras, and gives each part its own verdict:

1. It takes ten photos spread over the scene and finds the same points in a photo next to each of them. If the cameras do not fit, or too few photos match, it tries up to 40 more photos.
2. It carries the points from the first photo to the second with our cameras. It does the same with the depth maps, the splat and the 3D points. The error is the distance to the place where the second photo really shows the point: the median over all pairs, in pixels of our photos.
3. For objects it counts how many of the opaque splats of the object land on the object mask.
4. It compares the stored up direction with the mean up direction of the photos.
5. It repeats the steps with mistakes made on purpose: y and z turned over, camera to world read as world to camera, and another up axis for the splat and the 3D points. A part must fit clearly better without the mistake.

| Verdict | What it means |
|---|---|
| `yes` | The error is at most 10 px. For the mask, at least 80 % of the object splats are on it. For up, the angle is at most 45 degrees |
| `no` | The error is over the limit, or the part fits clearly better with a mistake. For up, the angle is over 75 degrees |
| `unknown` | It could not be judged, and `reason` says why. Mostly fewer than four pairs of photos show the part, or the camera was not held level, so the photos do not say where up is |

`data/scenes.csv` repeats the verdicts in the columns that end in `_fit`. An empty column means that the scene has no such part. The check of the list refuses a scene whose cameras do not fit or were not checked.

This is what it found, as numbers of scenes with `yes` / `no` / `unknown`. Each sheet shows splats, 3D points or depth drawn into the photos.

| Source | Cameras | Depth | Splat | 3D points | Mask | Up | Error of the cameras | Sheet |
|---|---|---|---|---|---|---|---|---|
| uCO3D | 588 / 0 / 712 |  | 513 / 33 / 754 |  | 488 / 6 / 105 | 140 / 0 / 1,025 | 0.5 px, at most 2.8 | [uco3d.jpg](training-scenes/uco3d.jpg) |
| Wanderland | 269 / 0 / 2 |  | 216 / 51 / 3 | 241 / 28 / 2 |  | 263 / 0 / 8 | 2.3 px, at most 6.3 | [wanderland.jpg](training-scenes/wanderland.jpg) |
| BlendedMVS | 109 / 0 / 0 | 109 / 0 / 0 |  |  |  |  | 0.2 px, at most 4.8 | [blendedmvs.jpg](training-scenes/blendedmvs.jpg) |
| SplatPipe | 25 / 0 / 0 | 11 / 0 / 0 | 19 / 0 / 0 | 21 / 4 / 0 |  | 8 / 0 / 5 | 0.8 px, at most 2.9 | [splatpipe.jpg](training-scenes/splatpipe.jpg) |
| TartanAir V2 | 44 / 0 / 0 | 44 / 0 / 0 |  |  |  | 44 / 0 / 0 | 0.3 px, at most 0.4 | [tartanair.jpg](training-scenes/tartanair.jpg) |
| NVIDIA PPISP | 8 / 0 / 0 |  |  | 8 / 0 / 0 |  |  | 0.3 px, at most 0.4 | [ppisp.jpg](training-scenes/ppisp.jpg) |

- **`no` for a splat or for 3D points does not always mean that the part is wrong.** The check reads the depth from the centres of the splats. Through a near or plain surface with few centres it sees what lies behind. All 33 uCO3D splats with `no` belong to objects that the source rates as good, with a PSNR above 30. Of the 51 in Wanderland we looked at eight, and everything lay on the right things. The other parts with `no`: the 3D points of four SplatPipe captures are 11 to 30 px off, because they are first guesses of the phone. In 6 uCO3D objects the masks are right, but the source marks the wrong splats as `object`.
- `unknown` for cameras: 701 uCO3D objects have no photos to compare: 700 were chosen that way, and one lost all its photos because of a painted patch. In 11 more of them too few photos match, because they are plain things on a plain floor. Their masks prove the cameras: the rays through the middle of the masks of all photos meet in one point, 1 to 7 px off. In two Wanderland scenes too few photos match as well, but in one the splat fits the photos and in the other the 3D points do.
- `wrong_photos` in `camera_check` names photos whose camera disagrees with all photos around it. Leave them out of training. There are 9 in 7 scenes. The check sees only 10 to 50 photos of a scene, so there can be more.
- `photos_up` says where up is in the photos and how level the camera was held, also for scenes that store no up direction.
- Single photos have no cameras to check.

## What we left out

| Source | Left out | Why |
|---|---|---|
| uCO3D | 4,398 of 90,000 photos, from 217 of 600 objects | The source hides something in them under a painted patch, or they are next to such a photo. By eye, about 69 of these objects are false alarms: lids, mugs, eggs, lamps mirrored in a table. They cost about 1,660 good photos. Pictures of everything we left out are in `left_out/uco3d/` on the volume |
| uCO3D | The photos of 700 of the 1,300 objects | Splats and cameras are enough there. This is how the choice was made, not a fault |
| Wanderland | 42 scenes of `v2` | They have only fisheye photos |
| Wanderland | 12 scenes of `v1` | The source tags them `pose_scale` or `bad_mask` |
| Wanderland | 10 scenes of `v1` | In eight the photos are 10 to 49 px off against each other. In two the photos share too little to prove the cameras |
| Wanderland | The photos of the right camera in 14 scenes | In 11 of them they still miss their cameras after our correction. In 3 the source names no right photo in its lists |
| BlendedMVS | 3 of 113 places | They have only 14 to 16 photos |
| BlendedMVS | One doll, and 12 photos of two other places | They show pieces of two views on top of each other. In one place a camera is wrong at the source, in the doll and the other place the texture of the 3D model is |
| SplatPipe | 5 of 32 captures | They have no cameras |
| SplatPipe | 2 captures | One is a recording of a screen, the other has broken colours |
| SplatPipe | 6,759 photos of the captures we took | The source has no camera for them |
| SplatPipe | 22,079 photos in 11 captures | We take at most 400 of one capture, evenly spread. The cameras of the others are in `sparse/all` |
| TartanAir | 42 of 74 worlds and all other paths | We wanted 12 indoor worlds with two paths and 20 other worlds with one. Paths in which half of the photos or more are almost black were not chosen |
| Megalith | 468 photos that we passed over | 224 are gone, and 244 are another file than the list says |

From NVIDIA PPISP nothing is missing.

## Copy a source again

```
uv run copy-scenes blendedmvs --first 5
uv run copy-scenes blendedmvs
```

The command starts on Modal through `run_job`, so it prints a forecast and writes the cost into `gpu_runs.csv`. It copies only the scenes that are not finished on the volume, checks sizes or checksums against the source, and names every scene that failed. Run it again after an interruption.

To copy one scene again, delete its folder first with `uv run modal volume rm -r dgfx-models-training-scenes blendedmvs/<scene>`. This also deletes our own splats of the scene. Copy it again, check its cameras, make the splats again with `uv run fit-scenes blendedmvs/<scene>`, and run `uv run update-scene-list`, which puts the kind back into the new scene file.

## Add a source

1. Read the licence yourself and add a row to [data/DATASETS.md](../data/DATASETS.md).
2. Write `data/<source>.py` and add its name to `SOURCES` in `data/sources.py`. `data/blendedmvs.py` is the shortest example. `data/scene.py` writes the files of a scene, and `data/copying.py` runs the copy on Modal.
3. Copy one scene, then five. Look at the forecast, then copy the rest.
4. Check the cameras with `uv run check-scene-cameras <source> --write`. Draw a sheet with `uv run draw-scenes overlay <source> --out sheet.jpg` and look at it.
5. Add the scenes to the list with `uv run update-scene-list`. Look for scenes of the same place with `uv run find-same-place <source> <folder>` and with your own eyes on the sheets of `uv run draw-scenes contact <source> --out <folder>`. Fill in `kind`, `place` and `split`, and run `pnpm test`.
