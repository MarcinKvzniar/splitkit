# splitkit

**Leakage-free train/val/test splits that keep every class balanced.**

Many datasets are grouped: several images per patient, many tiles per slide, many
photos per person. Every item of a group must land in the same split, or the model
is tested on data it has effectively seen. Keeping groups whole makes class balance
hard, especially with rare classes and uneven group sizes. splitkit states the
split as an optimisation problem, solves it directly, and then measures how
balanced the result actually is.

- Groups never cross splits, by construction.
- Any ratios and any number of splits: `{"train": 0.7, "val": 0.15, "test": 0.15}`.
- Single-label, multi-label, and count data (such as pixel counts per class).
- Numbers for the balance you got, not just a split: class-share, prevalence and
  size errors from `result.metrics()`, comparable across tools.
- An exact solver that reports a lower bound on the cost, so you can see how far
  from optimal a split could be. It proves optimality only if it finishes in time.
- Works on DataFrames, plain arrays, or CSV files from the command line.

If you already use scikit-learn's `StratifiedGroupKFold`, splitkit covers the
cases it is not built for: unequal splits rather than equal folds, multi-label
and count targets, and a balance you can put a number on.

## Install

```bash
pip install splitkit
```

This covers everything except two optional extras:

| extra | adds | for |
|---|---|---|
| `splitkit[viz]` | matplotlib | `splitkit.viz` plots |
| `splitkit[sklearn]` | scikit-learn | the `sgkf` baseline strategy |
| `splitkit[all]` | both | |

## Quickstart

```python
import numpy as np
import pandas as pd

import splitkit

# Example data: 2,000 images from 300 patients; melanoma is rare.
rng = np.random.default_rng(0)
df = pd.DataFrame({
    "image": [f"img_{i:04d}.jpg" for i in range(2_000)],
    "patient_id": rng.integers(0, 300, 2_000),
    "diagnosis": rng.choice(["benign", "nevus", "melanoma"], 2_000, p=[0.80, 0.15, 0.05]),
})

result = splitkit.split(df, group_col="patient_id", label_col="diagnosis", seed=0)
print(result.summary())

train, val, test = result.indices.astuple()     # row positions into df
df_train, df_val, df_test = df.iloc[train], df.iloc[val], df.iloc[test]
```

```text
====================================================================
Split: dataset  (3 splits, 299 groups, 3 classes)
Strategy: annealing   cost: 0.0469014
Evaluations: 300,000   time: 1.34s
--------------------------------------------------------------------
split           groups       items   requested    achieved
train              196       1,400      70.0%       70.0%
val                 49         300      15.0%       15.0%
test                54         300      15.0%       15.0%
--------------------------------------------------------------------
Worst class balance: 'melanoma' in 'val' off target by 1.6%
Class shares off target by at most 0.53 pp, 0.14 pp on average
====================================================================
```

For your own data, replace the example `df` with your table. The next section
explains what it needs.

## Preparing your data

splitkit never reads your images or files. It needs a table with **one row per item**
(an image, a tile, a visit) and two kinds of columns:

- **A group column**: the unit that must stay whole, such as a patient, slide or
  case. Choose it carefully. If one patient appears under two IDs (for example the
  folders `case7_0` and `case7_1`), map both to one ID first, or that patient can
  leak across splits.
- **Labels**, in one of three forms:

| your labels | argument | example |
|---|---|---|
| one class per item | `label_col="diagnosis"` | classification |
| several 0/1 (or -1/1) indicators per item | `label_cols=["smiling", "male"]` | multi-label attributes |
| an amount of each class per item | `count_cols=["tumor", "stroma"]` | pixel counts from segmentation masks |

```python
splitkit.split(df, group_col="identity", label_cols=attributes)
splitkit.split(df, group_col="slide", count_cols=["tumor", "stroma"])
splitkit.split(groups=patient_ids, y=labels)                  # plain arrays, no DataFrame
splitkit.split(df, {"train": 0.8, "test": 0.2}, group_col=..., label_col=...)
```

Group IDs and labels must not be missing; drop or fill those rows first. Other
columns, such as file paths, are carried along untouched.

### Segmentation masks

Count the pixels of each class in every mask, then split on those counts. Each class
then gets the same share of its pixels in every split, so every split keeps the
overall class proportions. This example reads RGB masks stored as
`masks/<case>/<tile>.png` (it needs Pillow):

```python
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import splitkit

PALETTE = {"background": (0, 0, 0), "healthy": (66, 135, 245), "cancer": (245, 66, 66)}
colours = np.array(list(PALETTE.values()))

rows = []
for path in sorted(Path("masks").glob("*/*.png")):
    pixels = np.asarray(Image.open(path).convert("RGB")).reshape(-1, 3).astype(int)
    nearest = ((pixels[:, None] - colours) ** 2).sum(axis=2).argmin(axis=1)
    counts = np.bincount(nearest, minlength=len(colours))
    rows.append({"case": path.parent.name, "mask": str(path), **dict(zip(PALETTE, counts))})
df = pd.DataFrame(rows)

result = splitkit.split(df, group_col="case", count_cols=["healthy", "cancer"])
df = result.assign_column(df, "case")       # adds a "split" column next to each path
```

Matching each pixel to the nearest palette colour also handles blended colours at
region edges, which resized masks often have. For masks that store class indices
(0, 1, 2, ...) instead of colours, use
`np.bincount(np.asarray(Image.open(path)).ravel(), minlength=n_classes)`. Leave
background out of `count_cols` unless its share matters to you.

## Working with the result

`result.groups` gives group ids per split, `result.assign_column(df, "patient_id")`
adds a split column, and `splitkit.evaluate(dataset, assignment)` scores a split
made elsewhere on the same objective.

`result.metrics()` measures the split independently of the objective: class-share
errors in percentage points, class prevalence relative to the whole dataset, split
sizes, and classes missing from a split. `splitkit.split_metrics(dataset, assignment,
ratios)` does the same for any split, so different tools can be compared fairly.

Pass `progress=True` for a live progress bar, and use `rich.print(result)` to print
the report as a formatted panel.

## Command line

```bash
splitkit data.csv --group-col patient_id --label-col diagnosis --seed 0 -o split.csv
```

This writes `data.csv` back unchanged plus a `split` column. In a terminal it shows a
progress bar and then the quality report on stderr; `-q` silences both. Run
`splitkit --help` for all options.

## Strategies

| strategy | when to use it |
|---|---|
| `annealing` (default) | Any size. Simulated annealing whose schedule adapts to the budget. |
| `exact` | Up to a few thousand *distinct* groups, when you want a bound on the cost. Mixed-integer programming via HiGHS: the best split found plus a lower bound, and a proof of optimality if it finishes in time. Do not count on the proof: in 20 s it finished on one of the eight benchmark datasets it ran on, the one with 56 groups, and at 96 groups the bound was still far from the cost. Identical groups are merged, so 70k single-visit patients may be only a few hundred types. Above 10,000 types it warns and uses annealing. |
| `evolution` | Very large datasets, when minutes are acceptable. Differential evolution; it reaches a lower cost than annealing on CelebA's 10k groups under an equal *evaluation* budget, but not under an equal time budget. |
| `random`, `sgkf` | Baselines: random search and scikit-learn's `StratifiedGroupKFold` (`sgkf` needs `splitkit[sklearn]`). |

```python
splitkit.split(df, ..., strategy="exact", time_budget=30)
splitkit.split(df, ..., max_evals=50_000)       # any strategy also accepts time_budget=
```

## How it works

Each group is summarised as a vector of class counts. For every split `s` and class
`c` there is a target count, the class total times the split's ratio. splitkit
minimises the weighted relative error

```
cost = Σ_s Σ_c  w_c · |actual[s,c] − target[s,c]| / (target[s,c] + 1)
```

The weights `w_c` are equal by default. Dividing by the target count already puts
a rare class's error on roughly the same scale as a common class's; an inverse
frequency on top of that makes an error on a *common* class almost free, so the
search tends to trade its balance away and leave a common class furthest off. On
ISIC 2020 the class furthest off its requested share misses by 11.4 pp under
inverse-frequency weights — it is `nevus`, one image in six — and 1.8 pp under
equal weights, where `nevus` itself lands within 0.01 pp and no rare class is
worse off than before. On count data the trade can run the other way: on BCSS,
equal weights move `lymphatics`, the rarest class scored, from 1.1 pp to
12.1 pp. Pass `class_weights="inverse_frequency"` when one rare class matters
more to you than the overall worst case, or your own `(C,)` array.

One extra column tracks item counts, so the split sizes stay on target too; equal
weights hold them slightly less tightly (on BCSS 0.37 pp rather than 0.04 pp), and
`size_weight=2` halves that again. Classes present in fewer groups than there are
splits cannot appear in every split; they are left out of the cost and listed in
the report.

The objective balances every class *on average*. When a class is concentrated in a
few large groups, a perfect ratio may not exist. Use
`splitkit.viz.plot_distribution(result)` to see where each class went.

## Benchmarks

How much balance each strategy buys on a 70/15/15 split, as the cost splitkit
minimises (lower is better), averaged over 10 seeds with 300k evaluations each;
exact gets 20 seconds. Cost is splitkit's own objective, so the honest reading is
"how close to the requested split did it get", not a scoreboard: the reports in
`results/` carry the objective-independent metrics beside every row. These
numbers were measured with inverse-frequency class weights, the 0.1.0 default,
and the weights decide which assignments the cost prefers, so both the costs and
the ranking can move with them; the tables are re-measured before 0.2.0.

| dataset | groups | annealing | exact‡ | evolution§ | `StratifiedGroupKFold`† |
|---|---|---|---|---|---|
| CelebA | 10,177 | 0.215 | 0.215\* | **0.154** | 1.055 |
| ISIC 2020 | 2,056 | 0.589 | **0.583** | **0.583** | 0.803 |
| BCSS | 151 | 7.49 | **7.20** | 7.48 | 21.33 |
| synth_large_complex | 763 | 0.420 | **0.410** | 0.575 | 3.59 |
| synth_heavy_imbalance | 158 | 2.34 | **1.91** | 2.52 | 7.60 |
| synth_few_groups | 96 | 1.61 | **1.01** | 2.27 | 5.95 |
| typical time | | 1.3 s | 20 s | 12–200 s | 0.5–49 s |

\* More than 10,000 distinct groups, so the exact strategy hands over to annealing.

‡ One run per dataset on one machine, with no optimality gap recorded — read it as
a good split, not a proven one. Re-running `synth_mild_imbalance` gave 0.232 where
the published figure is 0.143, putting it behind annealing's 0.122; a reviewer's
`synth_large_complex` run gave 0.562 against the 0.410 printed above. Only
`synth_concentrated` has been proved optimal. The runner now records
the lower bound, the gap and whether optimality was proved, and names the
hardware; 0.2.0 publishes those for all nine datasets.

§ Measured at an equal *evaluation* budget, the only budget this table spends.
Wall clock is not equal, and equalising it reverses the result: on CelebA, one
seed, annealing reached 0.054 against differential evolution's 0.168 at 238 s
each, and 0.019 against 0.186 at 233 s each under the new default weights. Across six
datasets at equal time those weights put annealing ahead on five and level on
ISIC. Single-seed probes, not the 10-seed means this table reports; the runner
takes `--time SECONDS` and 0.2.0 publishes the full measurement.

† An upper bound on the baseline rather than ordinary use: for each dataset it
runs every fold count that gives each split a fold, up to 16 of them, and keeps
whichever split scores best **on splitkit's objective** — a choice a real
`StratifiedGroupKFold` user has no way to make. A fixed 20 folds does as well on
CelebA and worse on the rest, up to 49.3 on BCSS. The runner now reports ordinary
single-call use at the baseline's own best-fitting fold count as its headline
`SGKF` column and this tuned one as `SGKF-best`; 0.2.0 publishes both.

Read the gap as what a direct optimiser adds on top of a greedy fold assignment,
not as a defect of scikit-learn: even tuned this way, and given 0.5 to 49 s
against annealing's 1.3 s, the fold-based split costs 1.4 to 8.5 times as much.
It comes closest on ISIC, where 60% of patients have images of a single class
and the greedy choice is nearly forced. The exact solver has or shares the
lowest cost in every row above that it ran on, but ‡ says why that is not a proof,
and why another run can come out behind annealing.

Details, datasets and how to reproduce them are in
[`benchmarks/`](https://github.com/MarcinKvzniar/splitkit/tree/main/benchmarks).

## Development

```bash
uv sync --all-extras
uv run ruff check .          # lint
uv run ruff format .         # formatting; CI checks it with --check
uv run mypy                  # strict type checking
uv run pytest                # add --cov=splitkit --cov-fail-under=100 for the CI gate
```

The formatter owns layout, so run `ruff format .` before opening a pull request;
CI fails on anything it would change. Tests must keep `src/splitkit` at 100%
statement coverage.

## Citing

If splitkit helps your research, please cite it; GitHub's "Cite this repository"
button gives the reference. If you use `strategy="exact"`, please also cite the HiGHS
solver it runs on:

> Q. Huangfu and J. A. J. Hall. Parallelizing the dual revised simplex method.
> *Mathematical Programming Computation* 10(1):119–142, 2018.
> [doi:10.1007/s12532-017-0130-5](https://doi.org/10.1007/s12532-017-0130-5)

## License

MIT. The benchmark data files keep their sources' licenses; see
[`benchmarks/`](https://github.com/MarcinKvzniar/splitkit/tree/main/benchmarks).
