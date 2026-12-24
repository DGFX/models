# Training scenes

Our models train on the scenes in [data/scenes.csv](../data/scenes.csv) and on nothing else. The files are on one Modal volume, `dgfx-models-training-scenes`, so nobody has to download or convert a scene again. [data/DATASETS.md](../data/DATASETS.md) says why we may use each source.

## Files of a scene

Every scene has one folder on the volume, `<source>/<scene>/`. A part that the source does not have is left out.

| Path | What it holds |
|---|---|
| `scene.json` | What the scene is, see below. It is written last, so a folder without it is not finished |
| `images/<photo>` | The photos as JPEG, at most 1,024 px on the long side, without lens distortion |
| `masks/<photo>.png` | One mask per photo in the same size, 0 or 255. `scene.json` says what white means |
| `depth/<photo>.tif` | 32-bit float: the distance along the viewing axis of the camera, in the units of the scene. 0 means no value. The map can have fewer pixels than the photo, but it shows the same view |
| `sparse/0/` | The cameras of these photos as a binary COLMAP model: pinhole, x right, y down, z forward, world to camera. `points3D.bin` is empty |
| `sparse/all/` | The cameras of the whole recording, when the source has more of them than we have photos |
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
| `mask_white` | `object`: white is the object. `keep`: white is safe to use, black hides people and other things that moved |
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
