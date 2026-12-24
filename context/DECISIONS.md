# Decisions

Add an entry when you decide something that the next agent would otherwise have to decide again. Newest date first.

## 2026-12-24: splat reader

- **Train on an A10 with our own sparse convolution.** A whole step is only 1.14 to 1.15 times slower than with spconv, and the note sets the limit at 2 times. The last wheels of spconv are from December 2024 and for CUDA 12.6, where PyTorch ends at 2.14. Ours needs only torch. Both use the same weights, so a later change is one argument.
- **16 bits means fp16 with a loss scaler.** spconv does not know bf16, and on an L4 bf16 was not faster.
- **Training files hold two axes of a splat and not its quaternion.** One multiplication turns or mirrors an axis with the scene. A quaternion cannot be mirrored that way.
- **Labels are made once, for the full scene.** A thinned scene and a piece of it keep them. A piece that we damage counts as a new scene, with its own unit and its own ranks.
- **Scenes lie in ten random tenths, each sorted along a curve, and batches come straight from the volume.** A thinned scene is then a few tenths, and a piece is a few reads. To copy the files to the disk of the container first was slower.
- **A run starts with 4 scenes, and a new one joins every third step.** With all 160 scenes from the start, opening them took 27 s, and the first 50 steps took 2.0 s each instead of 0.3 s.
- **The reader works 16 batches in advance.** They take 1.6 GB of memory. With 8 a step waited 0.025 s for its data, with 16 it waits 0.014 s, measured without a GPU at one batch every 0.33 s.
- **A loss is divided by its running mean, but never by less than 0.01.** A solved head otherwise blows up the 16-bit gradients of all heads.
- **The direction loss keeps its blur of 0.1 although it reads 10 to 21% low.** With a blur of 0.02 it is within 2%, but only after 400 rounds instead of 20. Every direction error that we report comes from an exact solver.
- **No surface label where the nearest camera sees the plane from its edge.** Its side is a coin toss there. The real labels need the same care.
- **The interruption check on the CPU fixes the instruction set.** Modal hands out processors with AVX2 and with AVX512, and they round differently. On a GPU two equal runs differ anyway, so there we compare with a second run.
- **The Wanderland scene `10T6pHE4lTzb8CxretC33lWF3PLiHGmod` belongs to `train`.** `data/scenes.csv` has it there. We chose settings while looking at it, so it must never move to `val` or `locked`.
- **Licences of what we added, all only installed on Modal:** `torch` BSD-3-Clause with parts under Apache-2.0, MIT and similar licences, `numpy` BSD-3-Clause. Only for the checks: `scipy` BSD-3-Clause, `spconv` Apache-2.0 with `cumm`, `pccm` and `ccimport` MIT, `torch-scatter` MIT, `timm` Apache-2.0, `addict` MIT, `colorhash` MIT, and the code of LitePT, MIT.

## 2026-12-24: training scenes

- **One volume, `dgfx-models-training-scenes`, with one layout for all sources.** [docs/training-scenes.md](../docs/training-scenes.md) describes it. It is a Modal volume of version 2, because many containers write to it at the same time.
- **The code is in `data/`, one file per source.** The data never touches our machines, only Modal reads and writes it. Archives are read where they are and never stored.
- **The split is only in the list.** The scene file on the volume does not repeat it, so the two cannot disagree.
- **Photos are JPEG with quality 95 and full colour resolution.** A photo that is already a JPEG of at most 1,024 px is copied as it is. Depth is a 32-bit float TIFF, which OpenCV and Pillow read back bit for bit and which is a third smaller than NumPy's own format.
- **Single photos come from `Spawning/megalith-cc0`.** The list `madebyollin/megalith-10m` has no licence column, so nobody can tell which rows are CC0. The other list holds only the CC0 rows of the same photos, with the licence and a checksum for each one.
- **uCO3D: a good object** has a splat score and a camera score above 1 and a PSNR above 30. **A bad one** has a splat score below -0.12, which is the worst tenth, and a camera score above 0.9. So the splat is bad and the cameras are still right.
- **uCO3D: a whole kind belongs to one split.** Locked are guitar, hair_dryer, seashell, stapler_stapling_machine and umbrella. They come from five groups, have no kind that looks almost the same, and each has at least three bad objects. Of each kind we take 17 good and 3 bad ones.
- **Wanderland scenes with the tag `nvs_split_assignment_error` go to `val`, and the roles of their photos are `unknown`.** Nobody can say which of their photos the splat has already seen. Five of our scenes without the tag have nearly the same photos in both lists, so we treat them in the same way.
- **Wanderland has nine recordings twice**, under two names and with two different splats. We keep both and give them the same place. A splat with floaters next to one without them, from the same photos, is a good test.
- **Wanderland: we draw the photos of the right camera again.** The source flattened them with the lens of the left camera, so points of the scene land 14 to 50 px beside the place where the photo shows them. The turn between the two lenses stands in `transforms.json`. With it the right photos fit as well as the left ones. A scene in which they still do not fit keeps only its left photos.
- **BlendedMVS: locked are six of the seven places that the authors use for validation.** Networks that others trained with the official lists have not seen them, so our exam stays fair when we start from such a network. The seventh, a doll on a pavement, goes to `val` with the other dolls that were photographed there.
- **SplatPipe: at most 400 photos of one capture, evenly spread.** Some captures have up to 7,390 frames of a video.
- **NVIDIA PPISP: we take both versions of each place.** The version with `_auto` in its name holds no new views. It has some of the photos of two of the three cameras once more, developed with automatic exposure and white balance. Such pairs show one view in two exposures, and no other source of ours has them. Both have the same place and the same split.
- **TartanAir: a world is one place, also when it comes as day and night or in several seasons.** We take only one version of such a world, and none in which things move.
- **The list has two columns more than the scene files need: `tier` and `photo_roles`.** Without them the check could not see that a locked Wanderland scene comes from the tiers `showcase` or `evaluation_ready`, and that a Wanderland scene with unknown photo roles stays out of `train`. The tier is read from the address of the scene.
- **Two scenes show the same place when the search finds a proof for it and our eyes agree.** `uv run find-same-place` compares the photos of all scenes of a source and counts the points that two photos have in common. In BlendedMVS the photos of different places had at most 15. Strong proof is 25 points or more in at least three photos, weak proof is more than 15 points in one. We looked at every pair with a proof. The search cannot see that two objects stood in front of the same plain background, so four dolls of BlendedMVS share a place only because we saw it.
- **Wanderland: a weak proof is enough to share a place.** That also joins rooms of the same building that have only their lockers or posters in common. A place too large costs a few scenes of `train`, a place too small would spoil the exam. Two pairs were wrong, a sign and the bars of a fence, and four more were right without a proof. For one pair the pictures do not decide it, so its two scenes share a place as well.
- **Wanderland: no scene of `train` was recorded within 45 minutes of a locked one.** The recordings are parts of long walks, and two of them can show the same street from its two ends without one photo in common. So the 20 locked scenes come from 20 different walks, and the rest of these walks is in `val`.
- **Wanderland: "without a quality tag" does not mean "without any tag".** `nvs_split_assignment_error` and `nvs_missing_test_trajectory` speak about the photo lists, `instruction_placeholder` about the text for a robot and `navmesh_segmentation` about its map. A scene with only these tags counts as one without a quality tag. With the strict reading at least 19 more scenes would have to leave `train`.
- **Wanderland: up is (0, -1, 0).** The request and the first version of our files said (0, 1, 0). The photos of all 263 scenes with a level camera say the opposite, and in the other 8 scenes they cannot tell.
- **uCO3D: eleven objects stay although too few of their photos match to judge the cameras.** They are plain things on a plain floor. Their masks prove the cameras instead: the rays through the middle of the masks of all photos meet in one point, 1 to 7 px off. That is as good as in 60 objects whose cameras the check has proven. With a wrong axis, or with the cameras of the photos mixed up, they miss it at least four times as far.
- **Every part of a scene has its own verdict in the camera check.** A splat that does not fit says nothing about the cameras. So only wrong cameras throw a scene out, and for every other part the list says whether it fits.
- **Wanderland: ten scenes are out because of their cameras.** In eight the photos are 10 to 49 px off against each other. In the other two the photos share too little to prove anything. Most of these photos look right one by one, so nobody would notice the fault on a sheet.
- **Wanderland: a scene stays when only its splat or its 3D points do not fit, but it is never locked.** The check reads the depth from the centres of the splats, and through a near surface with few centres it sees what lies behind. In the eight such scenes that we looked at, everything lay on the right things.
- **BlendedMVS: photos that show two views at once are out.** These are twelve photos of two places. A doll went out with all its photos, because 47 of the 107 show the fault on the doll itself.
- **BlendedMVS: nine objects that turn in front of a still background stay.** Their cameras follow the object, so they are wrong for the background. The depth maps cover the object and hardly anything behind it, so they serve as masks. `notes` says so in each of the nine scenes.
- **Megalith: all photos of the 300 most similar pairs go to `train`.** Only 29 of these pairs have a strong proof. Many of the others are chance, but a photo in none of them has no near twin, so `val` and `locked` take only such photos.
- **uCO3D: we leave out painted photos and the ones next to them.** The source hides something in some photos under a flat or mosaic patch. The patch stays for many photos in a row, and in some of them it has nearly the colour of its surroundings and cannot be found. So the photo before and after a found patch goes as well, and all photos between two of them that are at most six photos apart.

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
