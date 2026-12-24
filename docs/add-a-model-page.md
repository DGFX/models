# Add a model page

One file gives a model its page: `models/<model>/page.json`. The server reads it, checks every run against it and sends it to the pages. Nothing in `web/` changes.

| Field | What it holds |
|---|---|
| `name` | The name on the page |
| `summary` | One sentence: what the model does |
| `state` | `planned`, `training` or `ready`. This is the state of our own model, also when a baseline runs on the page |
| `baseline` | Only while the page runs something that is not our model: its `name`, its `url` and one sentence of `text` that says so |
| `input` | `types` (file endings), `max_bytes` and `max_splats` |
| `settings` | A list. Each setting has an `id`, a `label`, a `type` and a `default`. A `number` also has `min`, `max` and `step`. A `choice` has `choices`, each with a `value` and a `label`. A `switch` needs nothing more |
| `samples` | A list with `id`, `name`, `credit` and `credit_url` |
| `numbers` | Measured results of our model as a list of `label` and `value` |
| `job` | How the server starts the job and what a second of it costs |

A page without `job` says that the model does not exist yet.
