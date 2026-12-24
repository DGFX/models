# Training scenes

Our models train on the scenes in [data/scenes.csv](../data/scenes.csv) and on nothing else. The files are on one Modal volume, `dgfx-models-training-scenes`, so nobody has to download or convert a scene again. [data/DATASETS.md](../data/DATASETS.md) says why we may use each source.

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
| `splat.ply` | The finished splat of the source with every value at full precision. Splats of objects have one more property, `object`: 1 for the object, 0 for the background |

`<photo>` is the full file name, so the mask of `images/kf_000001.jpg` is `masks/kf_000001.jpg.png`. This is the rule of COLMAP. Photos, cameras, points and splat share one world.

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
| `roles` | `train`, `val` or `unknown` for each photo: what the source used it for when it made the splat |
| `captions`, `scores` | What the source says about the scene and about the quality of its splat |
| `counts` | The number of photos, masks, depth maps, splats and points, and the size in bytes |
| `camera_check` | The errors we measured, see below |

## Splits

Each scene has one split, and only the list knows it.

- `train`: models learn from these scenes.
- `val`: for choosing settings.
- `locked`: the last exam, the same for all models. Never train on these scenes and never choose anything with them.

The split belongs to the place. Two scenes of the same place have the same value in the column `place` and the same split. A split never changes. A new scene can join `train` or `val`, but not `locked`.

`pnpm test` checks the list: every scene has a licence we allow, a kind and a split, no place is in two splits, and the locked scenes are still the ones we chose. Two columns are only for this check. `tier` is the group into which Wanderland sorts its scenes, and `photo_roles` says whether we know which photos a splat was made from.

## How we checked the cameras

A wrong axis would spoil every model later. So `uv run check-scene-cameras` tests each scene that has cameras:

1. It takes ten photos spread over the scene and finds the same points in a photo next to each of them.
2. It carries the points from the first photo to the second with our cameras. Where the source has depth maps, a splat or 3D points, it does the same with them. The error is the distance to the place where the second photo really shows the point. We keep the median over all pairs, in pixels of our photos.
3. For objects it also counts how many of the opaque splats of the object land on the object mask.
4. It repeats all of this with three mistakes made on purpose: y and z turned over, camera to world read as world to camera, and another up axis. An error counts only when it grows over the limit with each of these mistakes.

`ok` means that every error is at most 10 px and at least 80 % of the object splats are on the mask. `cannot decide` means that fewer than four pairs of photos show the same thing, or that a mistake made on purpose was not noticed. The numbers are in `camera_check` of each scene file.

## Copy a source again

```
uv run copy-scenes blendedmvs --first 5
uv run copy-scenes blendedmvs
```

The command starts on Modal through `run_job`, so it prints a forecast and writes the cost into `gpu_runs.csv`. It copies only the scenes that are not finished on the volume, checks sizes or checksums against the source, and names every scene that failed. Run it again after an interruption.

To copy one scene again, delete its folder first with `uv run modal volume rm -r dgfx-models-training-scenes blendedmvs/<scene>`. Copy it again, check its cameras, and run `uv run update-scene-list`, which puts the kind back into the new scene file.

## Add a source

1. Read the licence yourself and add a row to [data/DATASETS.md](../data/DATASETS.md).
2. Write `data/<source>.py` and add its name to `SOURCES` in `data/sources.py`. `data/blendedmvs.py` is the shortest example. `data/scene.py` writes the files of a scene, and `data/copying.py` runs the copy on Modal.
3. Copy one scene, then five. Look at the forecast, then copy the rest.
4. Check the cameras with `uv run check-scene-cameras <source> --write`. Draw a sheet with `uv run draw-scenes overlay <source> --out sheet.jpg` and look at it.
5. Add the scenes to the list with `uv run update-scene-list`. Look for scenes of the same place with `uv run find-same-place <source> <folder>` and with your own eyes on the sheets of `uv run draw-scenes contact <source> --out <folder>`. Fill in `kind`, `place` and `split`, and run `pnpm test`.
