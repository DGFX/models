# \<Model name>

<One sentence: what goes in, what comes out, who needs it.>

| | |
|---|---|
| State | the same word as in `PLAN.md`: planned, in progress, done, or parked with the reason |
| Commercial use | yes or no, and the one licence that decides it |
| Input | file types, size limits, what the user sets |
| Output | file types, coordinate convention |
| Runs on | GPU, memory used, seconds and USD per run (measured, with date) |
| Weights | where they are, size, checksum |

## Result

<The one table that answers "is it better?". Same test photos, same sizes, same metric code for every row. If we ship a method without training, add the row of the trained version that did not help.>

| Method | Main number | Second number | Failures | USD per run |
|---|---|---|---|---|
| Untrained start | | | | |
| Strongest public baseline: <name, version, licence> | | | | |
| Ours | | | | |

Test set: <scenes, number of photos, how they were held out>. Seeds: \<n>. Difference to the baseline: <mean and range over scenes, not only the mean>.

## Method

<Half a page. What the model is, what was trained, what stayed frozen, which loss, and why this way and not the runner-up. Link to `research/<model>.md`.>

Papers this builds on: <title, date, link, what was taken from it>.

## Data

| Dataset | Licence | Used for | Scenes or pairs |
|---|---|---|---|

Split: <by scene, fixed on which date, file with the list>.

## Training

<One row per run. The costs are the ones in `gpu_runs.csv`.>

| Run | GPU | Steps | Hours | USD estimate | USD actual |
|---|---|---|---|---|---|

How to repeat it: \<one command per step>.

## Limits

<Where it fails, how often, and what the user sees then.>

Three bad examples, chosen as the worst of the test set, not picked by hand:

1. <picture, scene, what went wrong>
2.
3.

## Licences

| Part | Licence | Commercial use |
|---|---|---|

## Checked by eye

<Date, who looked, which views (also far from the input camera), what was seen.>
