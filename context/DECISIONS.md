# Decisions

Add an entry when you decide something that the next agent would otherwise have to decide again. Newest date first.

## 2026-12-24: server of the test app

- **The server is a small Modal web server with no database.** Records are in a Modal Dict, uploads and results in two volumes. It must be two, because Modal cannot mount one volume twice in one function: the job sees the folder of its input read-only and may write only to the folder of its run.
- **Files of strangers are opened only in a container of their own.** It has no network and no access to Modal, and the program that reads the file runs as the user `nobody` without the keys that Modal puts into every container.
- **Floaters are removed on the processor.** The filter of splat-transform needs a graphics card with Vulkan, which Modal does not offer on our plan. `models/compressor/floaters.mjs` follows the same rule with the same default numbers. On four scenes with 2,000 to 10,000 splats it kept exactly the splats that the real filter kept.
- **The compressor page writes SPZ and not SOG.** A SOG file stores the colours that change with the direction as a palette. Without a graphics card splat-transform looks for the palette on one processor core, and a real scan with 500,000 splats did not finish within 7 minutes. By our measurement of one step it would need hours. With a palette small enough for 90 seconds these colours are off by 9.7 of 255 levels. SPZ takes 5 seconds and is off by 6.6, but the file is twice as big (13.2 against 6.6 MB). Compare our own compressor with SOG files made on a machine with a graphics card too.
- **Above 2,097,152 splats the reduction is `--decimate`, below it is `--decimate-adaptive`.** The adaptive one does not work on bigger files without a graphics card.
- **A run is never started twice.** Modal starts a container again when it dies. The second start ends the run with a sentence instead, so its cost stays below the money that was held back.
- **Money is held back before it is spent.** A file and a run hold back the most they can cost, and the time of the web server until midnight counts too. So the app stays below 2 USD per UTC day even when many people start at once.
- **Traffic counts at list price from the first byte.** Modal gives 1 TiB per month for free to the whole account, but we cannot know what other apps use of it. Visitors who are not signed in share 0.25 USD per day (6.25 GiB), signed-in people 0.35 USD. Both shares are held back from the money for runs. So a visitor cannot use up what signed-in people need.
- **Traffic is written down before it is sent.** The server takes 8 MiB at a time from the share and gives back the rest when it stops. After a crash it has counted too much and never too little.
- **The month's total on the page leaves the traffic out.** Both shares together are at most 465 GiB in a month, so the app alone stays inside the free TiB. Modal's report per app still lists the traffic at list price. The summary for the account takes it off again.
- **Runs that somebody starts from a machine go through `run_job`, runs that the app starts do not.** `run_job` needs a person who reads the forecast, writes a row into `gpu_runs.csv`, and knows only the limits per run and month. The app checks 2 USD per day before every start and keeps the cost in its own records. Modal's bill holds both, so both count for the limit of the month.
- **A number setting can start at a share of the splats of the file (`share_of_splats` in `page.json`).** The compressor starts at half. A fixed 100,000 kept one of twenty splats of a scan with 2 million, and the result looked bad. Only the pages do this. A request over HTTP without the setting still gets the `default`.
- **The first sample on the compressor page is the scan of a park from Wanderland (Apache-2.0).** The scan of a street from the same folder of the dataset was tried too. It shows parked cars with number plates close to the camera, and [data/DATASETS.md](../data/DATASETS.md) does not allow that in a sample. The README of the dataset says that y points up. Pictures from the positions of the photos show y down, as in our own files, so the file is used as it is. `transforms.json` has z up: a point `(x, y, z)` there is `(y, -z, -x)` in the splat file. The checksum in `page.json` pins the file.
- **The viewer draws a file by the rule of `classic` in the shared renderer, not by the rule of `web-viewer`.** `blurAmount` is 0 and `preBlurAmount` is 0.3, because normal files are trained with a blur of 0.3 that keeps the opacity. `web-viewer` copies the defaults of Radix, which lower the opacity and make small and far splats fainter. Opacity above 1 is turned into size before a file is shown.
- **An own file opens inside a place and outside an object.** It is a place when more than a third of its splat area belongs to splats over 8 times the usual size, because sky and far surroundings are made of them. In the 12 whole scans we measured this share was at least 68%, in a single object, the Island and a cut-out piece at most 5%. A place opens where the splats around the camera are small for their distance, close all around, and leave room to move. The spread of the positions does not tell the two apart: a long street has the same spread as an object.
- **A link made by the command lasts 7 days, a link made for a QR code 15 minutes.** The second one is shown on a screen and used at once.

## 2026-12-24: fill and repair model

- **One model for all jobs: FLUX.2 [klein] 4B with one shared LoRA.** Its one rival, GLD, is not tested. GLD could only win at repairs with the user's own photos, it needs much new code, and most of its training pictures come from collections that our rules exclude. [research/fill_and_repair.md](../research/fill_and_repair.md) has the comparison and the plan.
- **We use the plain pipeline of diffusers and put the known part back ourselves.** Its inpaint pipeline misses thin parts of a mask, and a green hole colours the pixels next to it. It also puts our own pixels back after the last step, and then nobody can measure what the model moved.
- **Training pairs hold pictures and not encoded pictures.** Encoding takes 7 to 9% of a training step. In return the loader can recolour a pair anew each time.
- **Each training pair is one zip file, and the facts of a place lie beside them in `pairs.jsonl`.** Modal volumes fetched our files whole, even for a few bytes. With the facts inside, every start would first download all pictures: 9 to 29 minutes of a paid GPU for 10,000 pairs.
- **Stage 2 of the training takes over the weights of stage 1 and nothing else.** It has another model, another loss and another learning rate, so the memory of the optimiser would not fit.
- **Two equal training runs end with slightly different weights.** The GPU rounds in another order each time. To force the order costs 18% more time on an A100 and 62% on an L40S, so only `check-resume` does it.
- **L40S in use, H100 for training.** A picture costs a third less on the L40S than on an A10. A training sample costs a quarter less on the H100 than on the L40S, and only the H100 has room for the text encoder beside the training.
- **The training loss has its own LPIPS, from safetensors files.** `uv run evaluate` stays the ruler for every result. The two count the inside of a mask in different ways, so never compare their numbers.
- **Licences of what we added, all only installed on Modal:** `diffusers`, `transformers`, `peft`, `accelerate` and `safetensors` Apache-2.0. The LPIPS weights are BSD-2-Clause by their authors and Apache-2.0 in the copy we load, and those of VGG16 are BSD-3-Clause. Both only train and measure and are never shipped.

## 2026-12-24: renderer

- **Training draws with gsplat. Two more settings copy the web viewer and the converter.** gsplat has no switch for the way these two programs end a splat, or for opacity above 1. We read their rules in their source, which is MIT in both cases, and wrote them anew in Python. They take 17 to 41 times longer per picture, so they are for judging and not for training.
- **Every drawing carries the name of its setting, and a file carries the setting it was trained with.** In our check two settings drew the same scan so differently that the PSNR between the two pictures was only 16.7 dB, and 14.9 dB for a merged scan. Without the name, a difference in drawing would pass for a difference in quality. The table is in [shared/README.md](../shared/README.md#drawing-settings).
- **`with_drawing("antialiased")` also writes the mark that Brush and splat-transform use.** Without it the converter draws our antialiased splats by the wrong rule, and an `.spz` loses the setting.
- **gsplat is a pinned commit of its main branch, built with CUDA 13.0.** It does not build with CUDA 12.6, which has no `cuda::ceil_div`. We leave out its parts for 2D splats and ray tracing and build only six numbers of values per splat. That takes about 5 minutes instead of more than 25. The renderer fills its values up to one of these numbers.
- **The converter draws opacity above 1 as a solid core, the web viewer draws it as 1.** So a merged file looks thinner in the browser than in the converter. A model that writes such opacities has to look at its result with `web-viewer`.
- **Licences of what we added, all only installed on Modal:** `gsplat` Apache-2.0, `ninja` Apache-2.0, `nvtx` Apache-2.0 with the LLVM exception, `jaxtyping`, `rich`, `setuptools` and `wheel` MIT, the base image `nvidia/cuda` under the NVIDIA Deep Learning Container License. Only for the check: `three` MIT, `@sparkjsdev/radix` MIT, `playwright` Apache-2.0, which downloads Chromium (BSD-3-Clause). The two scans are samples of `nianticlabs/spz`, MIT.

## 2026-12-24: evaluation

- **One command, `uv run evaluate`, reads finished pictures from a Modal volume.** It knows nothing about splats or renderers, so models that make pictures without a splat can use it too. The drawing setting is a required name per method and lands in the result.
- **`lpips_vgg` keeps the colours at 0 to 1.** That is a known slip in the first code for Gaussian splatting, but every published table since then has it. `lpips_alex` scales them to -1 to 1, as the authors of LPIPS intend and as gsplat does.
- **Inside a mask, the truth replaces everything outside before SSIM and LPIPS look at the picture.** Otherwise an error next to the mask would change the number for the inside.
- **Agreement comes with a share of conflicts.** The colours can be compared only where both depths match. Colours alone would hide a surface that jumps from view to view, because those pixels would drop out.
- **Means go over scenes, and only over views where every method delivered.** The template for model cards asks for the same photos in every row. The failures stand beside the mean, so nothing is hidden.
- **Equal pictures get 100 dB.** The true value is infinite, which has no mean and no place in JSON.
- **Pictures are files with 8 bits per colour.** By calculation, rounding to 8 bits lowers a PSNR of 30 dB by less than 0.01 dB.
- **The LPIPS weights are saved anew while the image is built.** `lpips` 0.1.4 and `torchmetrics` 1.9.0 ship them in a format that torch 2.16 refuses. Their checksums are pinned, and torch keeps its protection for every other file.
- **The check uses photos of Mip-NeRF 360 and a stand-in instead of a model.** The stand-in moves one photo into other views with the depth of COLMAP's points. It has real errors, depth and cameras, and needs no training.
- **Licences of what we added, all only installed on Modal:** `torch` BSD-3-Clause with parts under Apache-2.0, MIT and similar licences, NVIDIA's CUDA packages under NVIDIA's own terms, `torchvision` BSD-3-Clause, `torchmetrics` Apache-2.0, `lpips` BSD-2-Clause, `pillow` MIT-CMU. Only for the check: `scikit-image` BSD-3-Clause, `scipy` BSD-3-Clause, `remotezip` MIT.

## 2026-12-24: test scenes

- **The test set is 15 scenes on the volume `dgfx-models-test-scenes`, and [data/test-scenes.json](../data/test-scenes.json) describes all of it.** The file is both the order for the copy and its receipt. A copy that differs from the committed checksums does not change the file.
- **A scene is opened with a purpose.** `"fit"` gives the photos a splat may be made from, `"evaluate"` gives the held-out ones, and `"train"` is an error. A fitting routine can then not see a held-out photo by accident.
- **The lock covers both datasets as a whole.** `data/DATASETS.md` marks both as test only, so the 14 rooms we did not copy are refused too. The lock compares names and paths. It does not compare pictures.
- **`flowers` and `treehill` stay in, for numbers only.** `360_v2.zip` says "We are not permitted to share this scene publicly", but the authors now link both scenes on their project page, and the SMERF page puts the whole dataset under CC BY 4.0. No picture or render of them is ever published or committed.
- **At most 500 photos to fit per room.** A few hundred are enough, and `apartment` has 3,624. They are taken evenly along the positions of the camera rig, so every room stays covered. All photos of the held-out camera are kept.
- **Rooms use `images_8`,** the smallest size the authors offer.
- **24 photos of the rooms see no 3D point:** 23 in `seating_area`, 3 of them held out, and one in `riverview`. We keep them. Their cameras cannot be compared with points, but the authors' rig is rigid: in both rooms every camera keeps its place relative to the others in every shot, to four decimals.
- **The cameras on the volume have the size of the photos, and the sightings of the 3D points are left out.** Every COLMAP reader then works without scaling, and the camera files of `apartment` shrink from 643 to 79 MB. The points come from all photos, held-out ones included. Published results on Mip-NeRF 360 do the same.
- **Do not compare cameras with the errors stored in the COLMAP files of Mip-NeRF 360.** They are out of date: `garden` states 1.2833 pixels, and COLMAP itself computes 1.3560 from the same file, as we do. In Eyeful Tower all stored errors are 0.
- **Licence of what we added:** `pillow` MIT-CMU, only installed on Modal.

## 2026-12-24: what we build, and in which order

- **The three models for Sorcery are light that behaves, living splats and the smart camera.** We compared twelve ideas by five points: the value for a person who edits a scan in the browser, how it looks in a short video, whether we can train it, the licences of the data, and cost. Light that behaves won because every light effect needs the direction of the surface and a colour without old light, and both are only guessed today. Living splats has the strongest short video, and we found no method that looks at a finished scan and says within seconds what moves. The smart camera has free training labels, and it opens a scan upright. The full comparison comes into `research/editor_three.md` with the first of the three.
- **Phone video to splat is the first follow-up and not one of the three.** Its value is the highest of all, but in the papers its trained part gains little, and that part is our fill and repair model.
- **Selecting an object by click or text comes without training.** Untrained methods are already strong. It is built as a part of inpainting.
- **Two shared networks carry most of the models.** The splat reader answers questions about every splat of a scan. The fill and repair model is one open image model with one LoRA. To train each of them once costs less than to start every model from zero.
- **All models share one split into `train`, `val` and `locked`, by scene.** A model opens `locked` once, for its own final table.

## 2026-12-24: files, cameras and jobs

- **We read and write PLY ourselves, and every other splat format goes through splat-transform.** Its PLY writer computes every opacity anew, which changed 66 % of them by up to 1.2e-7. A model that must prove that it left splats alone can therefore only use our reader and writer.
- **`.splat` and `.ksplat` come in but do not go out.** The converter has no writer for them, and `.ply`, `.sog` and `.spz` hold more.
- **The drawing setting of a splat is a comment in its PLY.** The converter keeps comments, and other programs skip them.
- **A run counts with its worst case until it ends.** After that it counts with the measured time, and a few hours later with the amount on Modal's bill. The limit is then safe when several sessions start runs at the same time, but it can refuse a run although the month would have ended below it.
- **Every container ends itself when the time of its run is over.** Modal's own timeout counts from the start of each attempt, so retries could cost several times the forecast.
- **Volumes are not part of the monthly sum.** Modal's billing report leaves storage out, so we cannot tell which part is ours.
- **Licences of what we added:** `modal` Apache-2.0, `numpy` BSD-3-Clause, `@playcanvas/splat-transform` MIT with `playcanvas` MIT, `webgpu` MIT and `@adobe/spz` ISC. `pycolmap` (BSD-3-Clause) is only installed on Modal, for `check-on-modal`.

## 2026-12-24: setup

- **One `package.json` and one `pyproject.toml`, both at the root.** Each check is then one command for both languages. There is one app and one Python package, so a workspace would add nothing.
- **The shared Python package is `shared/`.** The name `common/` was in use by another pull request at that time.
- **A model folder has the same name as its research note, in lower case with underscores.** Python cannot import a folder with a dash in its name.
- **`pnpm test` has no unit tests.** The owner does not want agents to write them. The command checks the run log and builds the web app. Models are proven by the measurements in `GOAL.md`, and the test app gets a check in a real browser when it exists.
- **The run log is `gpu_runs.csv`.** The estimate is written before the run, so a limit stops a run before it costs money. The limits are checked only for runs without an actual cost. Otherwise one expensive month would make every later pull request fail.
- **Private tools stay out of git.** `scripts/install-agent-tools.sh` puts them back. `skills.lock` pins the commit of the skills. They are for running models on Modal, for 3D in the browser, for the design of the web app and its use on Apple devices, for clean code and plain text, and for checking work. The hooks and the agents `reviewer`, `three-implementer` and `worker` come from the local copies of the private repos, so nothing pins them. The harness adds two more agents on its own.
- **No GitHub workflow.** The harness runs the checks on the machine of the agent and accepts only a release workflow in the repo.
- **No `tasks/` and `handoffs/` folders, although `harness doctor` asks for them.** Nothing would be in them. `PLAN.md` holds the state of the work.
- **No `packageManager` field in `package.json`.** With a pinned version, pnpm downloads that version of itself before every command, and this hung on our machine. `pnpm-lock.yaml` still pins every package.
- **Image to splat ships only on `DA3MONO-LARGE` or `DA3METRIC-LARGE`.** Both are Apache-2.0 on their Hugging Face card and in the model table of [the authors' README](https://github.com/ByteDance-Seed/Depth-Anything-3). `DA3-LARGE-1.1` is for comparison only until the authors settle its licence: its card says Apache-2.0, but the same table says CC BY-NC 4.0, which rules out commercial use. Both places were read on 2026-12-24. By that table the two models we may ship do not estimate camera poses, and `DA3-LARGE-1.1` does.
- **The model card template is `models/model-card-template.md`.** An author sees it in the folder where the new model goes. The state in a card uses the same words as `PLAN.md`.
- **`4danyone/` stands in the repo as it was tested, and our checks skip it.** It is a wrapper around copies of 4DAnyone and GVHMR with its own pins, so our rules for code do not fit it, and every change would need a new paid test. It is for research only: GVHMR, the Turbo weights (CC BY-NC-SA 4.0) and the SMPL-X body model rule out commercial use. The models hub from pull request 2 was not merged, on the owner's word.
