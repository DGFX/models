# DGFX models

This repo is where we will train models for 3D work and build one web app to test them. Most of the planned models work on Gaussian splats, which are 3D scenes made of many small soft blobs of colour.

**Real state: the setup, the training data and the shared code exist. Work on the first models has started and none is trained.** The web app runs one public tool on the compressor page, and says that it is not our model.

## Planned models

| Model | What it should do | State |
|---|---|---|
| Splat to dataset | Turn a splat into data to train on | in progress |
| Compressor | Make a splat file smaller | in progress |
| Image to splat | Turn an image into a splat, starting from a depth model of Depth Anything 3 | planned |
| Fixer with brush | Repair the parts of a splat that you mark with a brush | planned |
| Inpainting | Fill in the missing parts of a splat | planned |
| Style changer | Change the look of a splat | planned |
| Light that behaves | Find the direction of every surface and take the old light out of the colours, so that new light looks right | planned |
| Living splats | Make water, leaves, cloth, fire and steam in a finished scan move in a loop | planned |
| Smart camera | Set a scan upright and find camera moves that stay where it looks good | planned |

The last three are for Sorcery. Most models share two networks, the splat reader and the fill and repair model, which have their own rows in the plan.

[GOAL.md](GOAL.md) says when a model is done. [PLAN.md](PLAN.md) has the next step and the money spent for each piece of work.

## Folders

| Path | What it holds |
|---|---|
| `shared/` | The Python package that all models share. It reads and writes splats and cameras, opens the test scenes and the training scenes, runs jobs on Modal within a cost limit, draws splats, fits them to photos, turns one photo into a thin splat, finds out [where to stand with a camera](docs/camera-picker.md) to record a splat, and measures the pictures of a model. `app_jobs.py` is for a run that the web app starts: its steps, its progress and its locked commands. [shared/README.md](shared/README.md) shows how to use it |
| `server/` | The server of the web app: sign-in, files, limits, jobs and cost. It runs on Modal |
| `docs/` | [The job interface](docs/job-interface.md), [how to add a model page](docs/add-a-model-page.md), [how to call the camera picker](docs/camera-picker.md) and pictures of the web app |
| `models/<model>/page.json` | The page of a model in the web app |
| `web/` | The web app, in TypeScript and React |
| `models/<model>/` | One folder per model: `train.py`, `infer.py`, `evaluate.py` and `README.md`, which is the model card. So far [fill and repair](models/fill_and_repair/README.md), the [splat reader](models/splat_reader/README.md) and the [compressor](models/compressor/README.md), all three still without `evaluate.py`, and [splat to dataset](models/splat_to_dataset/README.md), which has nothing to train yet |
| `models/model-card-template.md` | The template for a model card |
| `research/<model>.md` | The research notes for that model, and pictures in a folder of the same name. So far [fill and repair](research/fill_and_repair.md), [image to splat](research/image_to_splat.md), the [splat reader](research/splat_reader.md), the [compressor](research/compressor.md) and [splat to dataset](research/splat_to_dataset.md) |
| `data/DATASETS.md` | The datasets our models may use, with source, licence and size, and the ones they may not use. The data itself never goes into git |
| `data/test-scenes.json` | The 15 test scenes that all models are measured on: source, licence, photos and checksums. The scenes are on a Modal volume and are never used for training |
| `data/scenes.csv` | Every training scene with its source, licence, kind, place and split. Training code accepts only scenes from this list |
| `data/splats.csv` | Every splat that we fitted to a training scene ourselves, how it was made, and its numbers |
| `data/*.py` | The commands that copy the training scenes to a Modal volume, fit our own splats to them, check them and keep the lists up to date |
| `docs/training-scenes.md` | What the training scenes look like, how many there are, how to use them and how to add a source |
| `gpu_runs.csv` | The run log: the expected and the actual cost of every run on Modal |
| `context/DECISIONS.md` | What was decided and why |
| `scripts/` | The command that sets up the tools of our own agents |
| `4danyone/` | A test page on Modal for 4DAnyone, a public model from another team. It turns a video of one person into videos from more sides. It is not trained by us, and parts of it may not be used commercially. [4danyone/README.md](4danyone/README.md) shows how to run it |

`<model>` is the same name in both places, in lower case with underscores, for example `fill_and_repair`.

## Run the checks

You need Node 22.12 or newer, pnpm 11 or newer and [uv](https://docs.astral.sh/uv/). You need no private tool and no GPU.

```sh
pnpm install
pnpm lint
pnpm typecheck
pnpm test
```

Each command covers both languages. `uv` installs the Python tools the first time.

| Command | TypeScript | Python |
|---|---|---|
| `pnpm lint` | Biome, rules and formatting | Ruff, rules and formatting |
| `pnpm typecheck` | `tsc` | `ty` |
| `pnpm test` | Builds the web app | Checks the run log against the cost limits, the list of training scenes and the page of every model |

`pnpm dev` starts the web app on your machine and prints its address. [shared/README.md](shared/README.md) lists the checks that compare the shared code with COLMAP, Nerfstudio, the official splat converter and a web viewer. Each model card lists the checks of its model.

## Sign in to the web app

Everyone may look at the app and its samples. Starting a run needs a signed-in device, because it costs money. This command prints a link that works once and stays valid for 7 days. Put a name behind it for another person. The part of the link before `/sign-in` is the address of the app. It holds the name of our Modal account, so it is not written down in this repo.

```sh
uv run python -m server.sign_in_link
```

## More

- [AGENTS.md](AGENTS.md): the rules for everyone who changes this repo.
- [SKILLS.md](SKILLS.md): the outside skills our agents use, and the rule for picking them.
- Licence: none yet, because the owner has not chosen one.
