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
- `splat.drawing` is the drawing setting a splat was trained with. It is stored as a comment in the PLY.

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
| `splat.ply`, `reference.ply` | our two splats, once they exist |

`uv run copy-test-scenes` copies the scenes that have no checksums in the list yet. With names behind it, it copies those scenes again and complains if the result differs from the list. After you put splats on the volume, `uv run check-test-scenes --record-splats` writes their checksums into the list. Name the scenes to record only some of them.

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
3. It adds a row to `gpu_runs.csv` and fills in the actual cost at the end.
4. It ends every container when `max_minutes` are over, retries included. Containers stop 10 seconds after their last input.

Name the GPU, cores and memory in the `Job` and not in `@app.function`. A long job saves its state with `Checkpoint`, looks for that file when it starts, and goes on from there when Modal restarts it.

`uv run modal-spend` shows this month's cost and everything of ours that still exists on Modal. Three hours after a run it also replaces the cost in `gpu_runs.csv` with the amount that Modal billed. Storage on volumes is not part of the sum, because Modal's billing report leaves it out.

The sum covers one Modal workspace. Runs on another account do not count, so stay on the account that is active.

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
        "start": Method("Untrained start", drawing="as trained"),
        "baseline": Method("SPZ 4.0, MIT", drawing="as trained"),
        "ours": Method("Ours", drawing="as trained", usd_per_run=0.002),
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
- The agreement moves each pixel into the nearest other view of the same splat. `Agreement` compares the colours where both views see the same surface. `Conflicts` is the part of the pixels where the other view looks through that surface. `Seen twice` is the part of the picture that could be compared. A blurred picture agrees easily, so never read the agreement alone.
- A mean goes first over the views of a scene and then over the scenes. It counts only views where every method delivered, so that a method cannot gain by failing on hard views.
- A broken, missing or wrongly sized picture of a method is a failure of that method, and the run goes on. A problem with the truth, the input, the mask or `evaluation.json` ends the run in one sentence.

## Checks

Each command compares our code with something from outside and prints one line per statement.

| Command | What it compares with | Where it runs |
|---|---|---|
| `uv run check-files` | the official converter, sample files of its authors, files broken on purpose | here |
| `uv run check-cameras` | camera files of two real scenes, written by COLMAP and Nerfstudio | here |
| `uv run check-on-modal` | the same two checks, and COLMAP itself reading our files | Modal, less than 0.02 USD |
| `uv run check-test-scenes` | the committed checksums of all test scenes, the held-out photos that the sources name, a scene damaged on purpose, training code that asks for a test scene | Modal, less than 0.02 USD |
| `uv run check-evaluation` | torchmetrics as gsplat uses it, scikit-image, answers known by hand, and the whole command on real photos | Modal, less than 0.05 USD |
| `uv run check-jobs` | a run that dies, a run that never ends, runs above the limits | Modal, less than 0.01 USD |
