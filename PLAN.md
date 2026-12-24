# Plan

Read this first after a restart. There is one row per piece of work, in the order we do them. Update a row in the same PR as the work it describes.

- State is `planned`, `in progress`, `done`, or `parked` with the reason. A model is `done` only when it meets every point in [GOAL.md](GOAL.md).
- Spent is the total that `uv run gpu-runs` prints for that piece of work.

| Work | State | Next step | Spent (USD) |
|---|---|---|---|
| setup | done | None | 0 |
| training scenes | in progress | Copy the training data onto one Modal volume, check the cameras, and commit the list of scenes with its three splits | 0 |
| shared base | planned | Start after the setup is merged. Get the scope from the next task, then build it in `shared/` | 0 |
| test app | planned | Start after the shared base. Replace the page in `web/` with the app | 0 |
| splat to dataset | planned | Write `research/splat_to_dataset.md`: papers, public baselines, data and licences | 0 |
| compressor | planned | Write `research/compressor.md` | 0 |
| image to splat (Depth Anything 3 Large) | planned | Write `research/image_to_splat.md`. Start from the weights `depth-anything/DA3MONO-LARGE` or `depth-anything/DA3METRIC-LARGE`. Use `DA3-LARGE-1.1` for comparison only, because its licence is not settled (see [context/DECISIONS.md](context/DECISIONS.md)) | 0 |
| fixer with brush | planned | Write `research/fixer_with_brush.md` | 0 |
| inpainting | planned | Write `research/inpainting.md` | 0 |
| style changer | planned | Write `research/style_changer.md` | 0 |
| three models for Sorcery (not chosen yet) | planned | Choose the three models, then give each one its own row | 0 |
