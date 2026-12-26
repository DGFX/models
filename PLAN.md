# Plan

Read this first after a restart. There is one row per piece of work, in the order we do them. Update a row in the same PR as the work it describes.

- State is `planned`, `in progress`, `done`, or `parked` with the reason. A model is `done` only when it meets every point in [GOAL.md](GOAL.md).
- In progress means that somebody works on the branch of that row right now. Look at the branch and its pull request before you start anything, so that no work is done twice.
- Limit is the most that a piece of work may cost on Modal. All work together may cost 50 USD per calendar month, and a single run 10 USD.
- Spent is the total that `uv run gpu-runs` prints for that piece of work.

| Work | State | Branch | Next step | Limit (USD) | Spent (USD) |
|---|---|---|---|---|---|
| setup | done | | None | 0 | 0 |
| shared base | done | | None. [shared/README.md](shared/README.md) shows how to use every part. One comparison is left out, because it would go over the limit: the fit with a limit of splats against its published number, seven scenes, about 1.7 USD. DreamSim in `uv run evaluate` cost 0.09 USD, which counts against the limit of the fill and repair model | 6 | 6.14 |
| training scenes | done | | None. 4,757 scenes of seven sources are on the Modal volume, checked, and listed with fixed splits in `data/scenes.csv`. 102 of them also have good and bad splats of our own, listed in `data/splats.csv`. All models choose and open both with `shared/training_scenes.py` (see [docs/training-scenes.md](docs/training-scenes.md)). Left out for money: our own splats of 36 more places, `uv run fit-scenes` makes them for about 0.5 USD, which is more than this row has left | 7 | 6.72 |
| test app | in progress | `web/test-app` | The compressor page runs the best public tool until our own model is ready. Then the brush | 1.5 | 0.90 |
| splat reader | in progress | `model/splat-reader` | The network that several models share. It says for every splat from where it was photographed, how much it matters, whether it is broken and which way its surface faces. The network, its input, its losses and its training loop work and are checked with stand-in labels. Next: real labels, then a pilot, then the full training | 9 | 0.99 |
| splat to dataset | in progress | `model/splat-to-dataset` | The camera picker that all models share and the data set folder work without training and are measured on four scenes ([model card](models/splat_to_dataset/README.md)). Next: the whole chain in one command against real photos, then the trained picker | 9 | 2.01 |
| compressor | in progress | `model/compressor` | The chain without a network works. With 500,000 splats and equal file size it is 1.9 dB better than the best public tool, as the mean of four development scenes, but it loses on one of them. Next: cameras that also see narrow places, then the 15 test scenes, then the trained step that merges splats | 8 | 2.45 |
| fill and repair model | in progress | `model/photo-lift` | The call, the training script and the loader for training pairs work and are measured with the untrained model. One photo becomes a thin splat, which leaves green where nothing is known ([shared/README.md](shared/README.md#one-photo-to-a-thin-splat)). Next: the pairs of the three jobs, then one shared LoRA | 14 | 2.74 |
| image to splat (Depth Anything 3 Large) | planned | `model/image-to-splat` | Starts after the first part of the fill and repair model. Start from the weights `depth-anything/DA3MONO-LARGE` or `depth-anything/DA3METRIC-LARGE`. Use `DA3-LARGE-1.1` for comparison only, because its licence is not settled (see [context/DECISIONS.md](context/DECISIONS.md)) | 8 | 0 |
| fixer with brush | planned | `model/fixer-with-brush` | Starts after the first part of image to splat and the brush in the test app | 7 | 0 |
| inpainting | planned | `model/inpainting` | Starts after the first part of the fixer, which turns brush strokes into a set of splats | 8 | 0 |
| style changer | planned | `model/style-changer` | Starts after the first part of the fill and repair model and the camera picker of splat to dataset | 12 | 0 |
| light that behaves (for Sorcery) | planned | `model/light` | Starts after the pilot of the splat reader. For every splat: the direction of its surface, the old light in its colour, and its colour without that light | 6 | 0 |
| living splats (for Sorcery) | planned | `model/living-splats` | Starts after the training scenes. Water, leaves, cloth, fire and steam of a finished scan move in a loop without a seam | 5 | 0 |
| smart camera (for Sorcery) | planned | `model/smart-camera` | Starts after the full training of the splat reader and our own fits. Which way is up, where the floor is, a good first view, and camera moves that stay where the scan looks good | 2 | 0 |

After these: phone video to splat, as soon as the fill and repair model has passed its test.
