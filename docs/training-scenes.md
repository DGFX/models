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
| [Our own splats](#our-own-splats) | of 102 of these | 76 / 14 / 12 | | 292 | 15.4 | 3.9 |
| **Together** | **4,757** | **4,172 / 351 / 234** | **174,543** | **1,881** | **293** | **6.7** |

"Splats" counts the finished splats: at most one that came with a scene, and those that we fitted ourselves. GB is the size on the volume. USD is what Modal billed for the copies, the fits, the trials and the checks.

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
| `splats/<name>.json` | How we made it: the settings, the photos that trained it, and the numbers of each photo that judged it. With the rule `shown pay` also the loss after every 500 steps |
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

`pnpm test` checks the list: every scene has a licence we allow, a kind and a split, no place is in two splits, and the locked scenes are still the ones we chose. It also checks [data/splats.csv](../data/splats.csv), the list of our own splats: each has at most a million splats and at most 10 % dead ones, the good one is there and has at least 17 dB, and nothing in it comes from another split. Two columns are only for this check. `tier` is the group into which Wanderland sorts its scenes, and `photo_roles` says whether we know which photos a splat was made from.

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
- `uv run check-training-scenes` opens every scene of `train` and `val` on Modal and compares it with the list and its scene file. In some scenes of every source it also compares the pixels with OpenCV and carries points from photo to photo. It draws some of our own splats again and compares their PSNR with the stored one. It costs about 0.06 USD.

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

## Our own splats

BlendedMVS, TartanAir and PPISP came as photos only, so we fitted their splats ourselves, all with gsplat through `shared/fitting.py`. [data/splats.csv](../data/splats.csv) lists them and says how each one was made. A scene has one good splat and one to three bad ones in the same coordinates, and the same photos judge all of them. From such pairs a model learns to repair a bad splat.

| Source | Scenes | train / val / locked | Good: PSNR | SSIM | LPIPS Alex / VGG | Dead splats, % | Bad ones | PSNR |
|---|---|---|---|---|---|---|---|---|
| BlendedMVS | 49 | 35 / 9 / 5 | 23.1 (17.2 to 30.8) | 0.75 | 0.24 / 0.29 | 1.6 (0.3 to 5.1) | 77 | 13.4 (8.4 to 26.0) |
| TartanAir V2 | 43 | 35 / 4 / 4 | 22.5 (17.2 to 31.9) | 0.73 | 0.30 / 0.33 | 1.6 (0.1 to 6.6) | 95 | 13.8 (6.6 to 29.5) |
| NVIDIA PPISP | 4 | 3 / 1 / 0 | 22.5 (19.4 to 23.7) | 0.73 | 0.37 / 0.38 | 1.8 (1.7 to 2.4) | 6 | 13.4 (8.1 to 20.4) |
| uCO3D | 6 | 3 / 0 / 3 | 27.8 (24.4 to 28.8) | 0.90 | 0.19 / 0.23 | 6.0 (0.9 to 9.3) | 12 | 17.3 (16.4 to 19.7) |
| **Together** | **102** | **76 / 14 / 12** | 23.1 (17.2 to 31.9) | 0.75 | 0.26 / 0.30 | 1.8 (0.1 to 9.3) | **190** | 14.0 (6.6 to 29.5) |

PSNR and dead splats are the middle one of the scenes, then the lowest and the highest. SSIM and LPIPS are the middle ones. The good splats of locked scenes are in here too, but nothing was chosen with them.

Each bad splat has one flaw:

| Name | What trained it | Steps | Most splats | How many | PSNR below the good one |
|---|---|---|---|---|---|
| `good` | All photos but the ones held out | 4,000 | 300,000 | 102 |  |
| `narrow` | Only 6 to 24 photos that stand and look almost the same way, at most 13 % of all | 1,000 | 150,000 | 96 | 11.5 (4.9 to 19.3) |
| `few` | Only 6 to 16 photos, spread over the path | 2,000 | 150,000 | 41 | 9.7 (3.3 to 15.9) |
| `cameras` | All photos, but every camera is turned and moved, together by about 3 pixels | 4,000 | 300,000 | 11 | 2.9 (1.8 to 5.4) |
| `blurred` | All photos, each with a motion blur of 6 to 18 pixels in some direction | 4,000 | 300,000 | 11 | 2.2 (0.4 to 4.5) |
| `dark` | All photos, up to 3 stops too dark and with the noise that comes with it | 4,000 | 300,000 | 10 | 8.6 (4.8 to 13.4) |
| `moving` | All photos, with an object of uCO3D in a quarter to half of them. In 7 places it floats through twelve times, each time before the eyes of a few neighbouring photos. In 2 places it is somewhere else in every photo | 4,000 | 300,000 | 9 | 0.4 (0.0 to 1.4) |
| `front` | uCO3D: only the photos from the front third of the circle | 2,000 | 150,000 | 6 | 8.9 (6.8 to 12.0) |
| `back` | uCO3D: only the photos from the back third | 2,000 | 150,000 | 6 | 10.5 (7.5 to 11.3) |

- **Moving things cost little on average**, because the ghosts hang in a few spots only. A photo with a ghost in it loses up to 11 dB, and `splats/moving.json` has the PSNR of each photo. The ghosts are easy to see in `CoalMine_P004`, `Hospital_P009` and `RetroOffice_P000`, and faint in `AmericanDiner_P002`, `ShoreCaves_P008` and `58d36897f387231e6c929903`. In `Office_P000` we found none. These splats also show an object of uCO3D, so credit that source too when you show one, as `draw-scenes` does.
- **A narrow splat is black in many of the held-out photos**, because none of its own photos looked there. Choose the photos in which it shows something when a model has to repair it.
- **All 12 indoor worlds of TartanAir have a good splat of each of their two camera paths.** Each path is a scene of its own, and its splats know only the photos of that path.
- **10 scenes are fitted in the `antialiased` mode of gsplat**, because Postshot does this by default and files of users look like that. Column `drawing` of the list and the file itself say so. Drawn as `classic`, their small splats are too bright, so take `splat.drawing` or let `read_ply` find it.
- **The three pictures of each splat** are in `splats/<name>.jpg`. One sheet for each source shows its best, a typical and its worst place: [BlendedMVS](training-scenes/splats-blendedmvs.jpg), [TartanAir](training-scenes/splats-tartanair.jpg), [PPISP](training-scenes/splats-ppisp.jpg), [uCO3D](training-scenes/splats-uco3d.jpg). For uCO3D these are splats of the source, and the last row shows three of ours. We looked at all splats of `train` and `val`, and not at those of locked scenes.

### Which settings are good enough

A splat of our [test scenes](../shared/README.md#the-two-splats-of-each-scene) costs 0.09 to 0.16 USD. We looked for something cheaper on a room (`tartanair/House_P002`), a statue (`blendedmvs/5b3b353d8d46a939f93524b9`) and a car (`ppisp/valiant_auto`). PSNR on the held-out photos, and the price of one fit on an A10:

| Steps | Most splats | Room | Statue | Car | USD |
|---|---|---|---|---|---|
| 15,000 | 1,000,000 | 31.30 | 24.21 | 23.80 | 0.083 to 0.100 |
| 7,000 | 500,000 | 30.36 | 24.12 | 23.38 | 0.020 to 0.030 |
| 4,000 | 500,000 | 28.94 | 23.95 | 22.87 | 0.012 to 0.016 |
| **4,000** | **300,000** | **28.65** | **23.97** | **22.72** | **0.008 to 0.011** |
| 4,000, photos of half the size | 300,000 | 27.84 | 21.04 | 22.26 | 0.009 to 0.011 |
| 2,000 | 300,000 | 25.60 | 23.53 | 21.10 | 0.006 to 0.010 |

We took 4,000 steps and 300,000 splats. In the table the fits follow the rule `all pay`, see [below](#fits-that-fell-apart), and start from the depth maps of 60 photos. The final ones use up to 200, which brings the room to 29.47 dB. More fits at once do not make a card faster. They only fill the time in which photos are read and judged, so two scenes share one A10.

### Which photos judge a splat

- **Our own splats:** every 8th photo, at most 25 of them, spread over the whole path. No splat of the scene was trained on them.
- **uCO3D: every tenth camera, starting with the first.** The source holds photos out but does not say which. We measured it. On 60 objects its splats are worse on these photos than on those of any other regular choice. On 60 other objects they were 0.64 dB worse again, in 90 % of the objects. Of the photos that we have, 2 to 18 of an object are fair, mostly 15.
- **Wanderland:** its own lists of photos.
- **SplatPipe:** nobody knows which photos trained its splats, so they have no scores.

### How good the splats of uCO3D are

We measured all 599 objects that have photos. The numbers are in `splat.scores` and in `splat_scores` of each scene file. The other 701 objects have no photos to judge them with.

| | PSNR | SSIM | LPIPS Alex | LPIPS VGG |
|---|---|---|---|---|
| Middle | 28.4 | 0.913 | 0.187 | 0.236 |
| Worst | 14.6 | 0.395 | 0.484 | 0.421 |
| Best | 34.7 | 0.981 | 0.045 | 0.098 |

- The 33 splats with the verdict `no` are as good as the others: 27.9 dB in the middle, against 28.5 dB for `yes`. The 53 with `unknown` have 24.5 dB.
- The worst one, `uco3d/1-36962-81382`, shows only plain grey. Its file is broken at the source. Choose by `splat.scores` when you need good splats.

### Fits that fell apart

gsplat calls a splat dead when its opacity is under 0.005, and moves it to another place. When many are dead at the end, or when the loss rises again after its best step, the fitting routine broke the splat and not its photos. Such a splat says nothing about real captures, so none is in our list. `fit-scenes` does not keep a fit with more than 10 % dead splats, or with a loss that ends more than 5 % above its best. The check of the list refuses the first kind too.

Column `dead_splats` of the list has the number for each splat, next to its PSNR. Column `rule` says which rule of the routine made it. With `all pay` every splat paid for its size and opacity in every step. With `shown pay` only those pay that the photo of the step shows, see [the decision](../context/DECISIONS.md).

The rule changed after most of our splats were made. So we counted the dead splats in the files of all 300 that we had then. For the 64 fits in doubt we drew a training photo of the best logged step and one of the last step again. Three fits showed one of the two signs, and we made them again:

| Splat | Sign | PSNR before | after | Dead before | after |
|---|---|---|---|---|---|
| `uco3d/94-70024-96907/good` | dead splats | 28.7 | 27.9 | 10.8 % | 3.4 % |
| `tartanair/ArchVizTinyHouseDay_P000/blurred` | dead splats | 26.0 | 26.0 | 10.3 % | 4.3 % |
| `uco3d/40-61012-65840/good` | loss 5 % above its best | 25.0 | 24.4 | 10.0 % | 4.1 % |

- **Fewer dead splats do not always mean a better splat.** The two objects of uCO3D lost 0.6 and 0.8 dB with the new rule, in one fit each. We did not look for the reason. One guess: around an object each photo shows most of the splats, so the old rule did little harm there.
- **The other 272 splats keep the old rule.** None of them has more than 9.3 % dead splats. In 7 more places we fitted a sound good splat again, together with its `moving` one. The new rule changed it by -0.2 to +0.3 dB, +0.06 on average, and its dead splats fell from 2.8 to 0.5 %.

### Splats that we threw out

A good splat needs 17 dB. We looked at the weakest ones of `train` and `val`: below this limit blobs and smears cover most views, above it the place is right and the faults stay in a few spots. The bad splats of these places went too, because they are of no use without a good one.

| Place | Good splat | Why |
|---|---|---|
| `blendedmvs/5947b62af1b45630bd0c2a02`, val | 14.7 dB | The background and the people in it changed from photo to photo. Dark blobs hang in front of the statue |
| `tartanair/SeasonalForestSpring_P002`, train | 15.9 dB | Thin leaves close to the camera turn into smears |
| `blendedmvs/5947719bf1b45630bd096665`, train | 16.8 dB | The brightness changes from photo to photo, and fog covers the statue |
| `uco3d/410-51171-46013`, train | 20.2 dB | A plant pot. The splat of the source has only 20.7 dB, where uCO3D has 28.4 in the middle. A box of mugs took its place |

Seven `moving` splats differed by less than 0.3 dB from the good one, because the object was somewhere else in every photo and hardly left a trace. Now it floats through twelve times, and we fitted these places again, the good splat too, so that both follow the same rule. Four of them are still less than 0.3 dB apart on average.

### Make more of them

```
uv run fit-scenes blendedmvs/<scene>
uv run update-scene-list
uv run draw-scenes splats blendedmvs --out sheet.jpg
uv run judge-splats uco3d
```

`fit-scenes` without a name goes through its whole plan and leaves out what is finished. `update-scene-list` writes the new splats into `data/splats.csv`. `judge-splats` measures the splats that came with a source.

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
| BlendedMVS | Our own splats of 60 of the 109 places | In 9 the object turns and the background does not, so no splat fits both. 13 have fewer than 40 photos, and then even the good splat has holes. 36 of `train` were over our limit of money, `uv run fit-scenes` makes them for about 0.5 USD. 2 were [too hard](#splats-that-we-threw-out) |
| SplatPipe | 5 of 32 captures | They have no cameras |
| SplatPipe | 2 captures | One is a recording of a screen, the other has broken colours |
| SplatPipe | 6,759 photos of the captures we took | The source has no camera for them |
| SplatPipe | 22,079 photos in 11 captures | We take at most 400 of one capture, evenly spread. The cameras of the others are in `sparse/all` |
| TartanAir | 42 of 74 worlds and all other paths | We wanted 12 indoor worlds with two paths and 20 other worlds with one. Paths in which half of the photos or more are almost black were not chosen |
| TartanAir | Our own splats of one path | It was [too hard](#splats-that-we-threw-out) |
| NVIDIA PPISP | Our own splats of the 4 scenes without `_auto` | Their photos differ by 4 to 5 stops of light, on purpose |
| Megalith | 468 photos that we passed over | 224 are gone, and 244 are another file than the list says |

From NVIDIA PPISP every scene and every photo is there.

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
