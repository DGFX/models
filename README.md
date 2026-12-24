# DGFX models

This repo is where we will train models for 3D work and build one web app to test them. Most of the planned models work on Gaussian splats, which are 3D scenes made of many small soft blobs of colour.

**Real state: every model is planned and none is trained.** The web app runs one public tool on the compressor page, and says that it is not our model.

## Planned models

| Model | What it should do | State |
|---|---|---|
| Splat to dataset | Turn a splat into data to train on | planned |
| Compressor | Make a splat file smaller | planned |
| Image to splat | Turn an image into a splat, starting from a depth model of Depth Anything 3 | planned |
| Fixer with brush | Repair the parts of a splat that you mark with a brush | planned |
| Inpainting | Fill in the missing parts of a splat | planned |
| Style changer | Change the look of a splat | planned |
| Three models for Sorcery | Not chosen yet | planned |

[GOAL.md](GOAL.md) says when a model is done. [PLAN.md](PLAN.md) has the next step and the money spent for each piece of work.

## Folders

| Path | What it holds |
|---|---|
| `shared/` | The Python package that all models share: the run log, the frame of a job (`jobs.py`) and the tools for splat files (`splat_tools/`) |
| `server/` | The server of the web app: sign-in, files, limits, jobs and cost. It runs on Modal |
| `docs/` | [The job interface](docs/job-interface.md) and [how to add a model page](docs/add-a-model-page.md) |
| `models/<model>/page.json` | The page of a model in the web app |
| `web/` | The web app, in TypeScript and React |
| `models/model-card-template.md` | The template for a model card |
| `data/DATASETS.md` | The datasets our models may use, with source, licence and size, and the ones they may not use. The data itself never goes into git |
| `gpu_runs.csv` | The run log: the estimated and the actual cost of every GPU run |
| `context/DECISIONS.md` | What was decided and why |
| `scripts/` | The command that sets up the tools of our own agents |

These do not exist yet. Each one is added together with its first real file.

| Path | What it will hold |
|---|---|
| `models/<model>/` | One folder per model: `train.py`, `infer.py`, `evaluate.py` and `README.md`, which is the model card |
| `research/<model>.md` | The research notes for that model |

`<model>` is the same name in both places, in lower case with underscores, for example `image_to_splat`.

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
| `pnpm test` | Builds the web app | Checks the run log against the cost limits |

`pnpm dev` starts the web app on your machine and prints its address.

## Sign in to the web app

Everyone may look at the app and its samples. Starting a run needs a signed-in device, because it costs money. This command prints a link that works once and stays valid for 7 days. Put a name behind it for another person.

```sh
uv run python -m server.sign_in_link
```

## More

- [AGENTS.md](AGENTS.md): the rules for everyone who changes this repo.
- [SKILLS.md](SKILLS.md): the outside skills our agents use, and the rule for picking them.
- Licence: none yet, because the owner has not chosen one.
