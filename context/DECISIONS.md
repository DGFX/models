# Decisions

Add an entry when you decide something that the next agent would otherwise have to decide again. Newest date first.

## 2026-12-24: setup

- **One `package.json` and one `pyproject.toml`, both at the root.** Each check is then one command for both languages. There is one app and one Python package, so a workspace would add nothing.
- **The shared Python package is `shared/`.** The name `common/` is taken by an open pull request.
- **A model folder has the same name as its research note, in lower case with underscores.** Python cannot import a folder with a dash in its name.
- **`pnpm test` has no unit tests.** The owner does not want agents to write them. The command checks the run log and builds the web app. Models are proven by the measurements in `GOAL.md`, and the test app gets a check in a real browser when it exists.
- **The run log is `gpu_runs.csv`.** The estimate is written before the run, so a limit stops a run before it costs money. The limits are checked only for runs without an actual cost. Otherwise one expensive month would make every later pull request fail.
- **Private tools stay out of git, and `skills.lock` pins their commit.** `scripts/install-agent-tools.sh` puts them back. The list in `skills.lock` has the skills for running models on Modal, for 3D in the browser, for clean code and plain text, and for checking work. The agents are `reviewer`, `three-implementer` and `worker`.
- **No GitHub workflow.** The harness runs the checks on the machine of the agent and accepts only a release workflow in the repo.
- **No `tasks/` and `handoffs/` folders, although `harness doctor` asks for them.** Nothing would be in them. `PLAN.md` holds the state of the work.
- **No `packageManager` field in `package.json`.** With a pinned version, pnpm downloads that version of itself before every command, and this hung on our machine. `pnpm-lock.yaml` still pins every package.
- **Image to splat starts from the weights `DA3-LARGE-1.1`.** They are Apache-2.0. The older `DA3-LARGE` is CC BY-NC 4.0, which rules out commercial use.
