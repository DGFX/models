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
- **The real places on the compressor page are two scans of Wanderland (Apache-2.0).** The README of the dataset says that y points up. Pictures from the positions of the photos show y down, as in our own files, so the files are used as they are. `transforms.json` has z up: a point `(x, y, z)` there is `(y, -z, -x)` in the splat file. The checksum on the page pins the file.
- **A link made by the command lasts 7 days, a link made for a QR code 15 minutes.** The second one is shown on a screen and used at once.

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
