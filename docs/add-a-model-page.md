# Add a model page

One file gives a model its page: `models/<model>/page.json`. The server reads it, checks every run against it and sends it to the pages. Nothing in `web/` or `server/` changes. `uv run python -m server.pages` checks all pages without network.

| Field | What it holds |
|---|---|
| `name` | The name on the page |
| `summary` | One sentence: what the model does |
| `order` | The place on the start page, 1 comes first |
| `state` | `planned`, `training` or `ready`. This is the state of our own model, also when a baseline runs on the page |
| `baseline` | Only while the page runs something that is not our model: its `name`, its `url` and one sentence of `text` that says so |
| `input` | `types` (file endings), `max_bytes` and `max_splats` |
| `settings` | A list. Each setting has an `id`, a `label`, a `type` and a `default`. A `number` also has `min`, `max` and `step`. With `share_of_splats`, for example `0.5`, a `number` starts on the page at this share of the splats of an own file, on the nearest step inside its limits, and for a sample at the value of its finished run. A value set by hand stays until the person chooses another file. Without it, and over plain HTTP, the start value is always the `default`. A `choice` has `choices`, each with a `value` and a `label`. A `switch` needs nothing more |
| `samples` | A list with `id`, `name`, `credit` and `credit_url`. The file comes from one of two places: `script` is a Node script in this repo that writes a PLY file to the path it gets, `download` has the `url` of a PLY file and its `sha256`. `settings` are the settings of the finished run where they differ from the defaults. `camera` is optional: `position` and `target`, three numbers each, in the coordinates of the file. Without it the page finds the first view from the splats, as it does for an own file |
| `numbers` | Measured results of our model as a list of `label` and `value` |
| `job` | `app` and `function` on Modal, the `cores` and `memory_gib` that the function asks for, and `seconds` for the forecast: `start`, `per_million_splats` of the input, and `per_million_of` a number setting, below zero when a higher number is less work |

A page without `job` says that the model does not exist yet.

## The job function

`models/compressor/job.py` is the example to copy. The server calls the function with four arguments:

| Argument | What it holds |
|---|---|
| `file` | The name of the input in `/input`, a folder that holds only this file and cannot be written |
| `splats` | The number of splats in it, already checked |
| `settings` | Every setting of the page, already checked |
| `most_seconds` | The job has to end by itself after this many seconds |

The function wraps its work in `finish_job` of `shared/app_jobs.py`, which reports the steps and the time. The work does this:

1. Read the file only through `progress.run(command, sentence)`. It runs a program that reads a file of a stranger without keys, without rights and only in `/tmp/work`.
2. Call `publish(made, name)` for `input-view` and `result-view`, the copies for the viewer, and for the result. `shared/splat_tools/view.mjs` makes a viewer copy that follows the rules of the viewer.
3. Return `result` (the file name), `bytes` and `splats`. If it cannot go on, raise `JobFailed` with one sentence for people.

Keep these settings of `@app.function`: `cpu` and `memory` as a pair of equal numbers, which makes the cost exact, and `block_network`, `restrict_modal_access` and `single_use_containers`, because the file comes from a stranger. The forecast knows only processor and memory. The first model that needs a GPU adds its price to `server/money.py` and `gpu` to the `job` of the page.

## Publish

```sh
pnpm test
uv run modal deploy -m models.<model>.job
uv run modal deploy -m server.app
uv run python -m server.publish_sample <model> <sample>
```

`pnpm test` also builds the pages. The last command makes the sample or downloads it on Modal, runs the job on it and shows the finished run to everyone. Run it again after a change of the sample in `page.json`, also when only the `camera` changed. A download with another checksum is refused. To take a sample away, delete its entry in `page.json` and deploy `server.app` again. The daily clean-up removes its files. Measure `seconds` with a few runs of different size.
