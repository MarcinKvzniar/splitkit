# Benchmarks

Scripts that compare splitkit's strategies on three real datasets and six synthetic
ones. They live outside the package and are not shipped in the wheel.

## Running

```bash
uv sync --all-extras
uv run python -m benchmarks.run_benchmark              # every dataset built locally
uv run python -m benchmarks.run_benchmark isic bcss    # a subset
uv run python -m benchmarks.run_benchmark --time 60    # equal wall clock instead
```

Each stochastic strategy runs with 10 seeds (42–51) under a 300,000-evaluation
budget and a 70/15/15 target. The exact solver runs once, with 20 seconds. The
runner fails if any split comes out empty. Reports and convergence plots go to
`results/`.

An evaluation budget is not a time budget: differential evolution takes minutes
where annealing takes a second, so equal evaluations flatter the slower strategy.
`--time SECONDS` gives every strategy the same wall clock instead, and writes to
`*_time<N>s` filenames so the two sets of numbers never overwrite each other. It
is a ceiling rather than a spend — the SGKF baseline and the exact solver stop
when they are finished, and only the searches use all of it.

Every report names the CPU, core count, OS and library versions it was produced
on, and carries the exact solver's lower bound, its optimality gap and whether
optimality was proved. The exact column is machine-dependent: a 20-second limit
buys more search on faster hardware, so a cost without its gap says little.

## Results

Mean cost ± standard deviation (lower is better). Exact runs once.

SGKF is scikit-learn's `StratifiedGroupKFold` with its folds binned into the target
ratios, and its quality depends strongly on the number of folds. The table below
was measured after 0.1.0, once the fold count was fixed (`929ad2a`), with two
columns: "SGKF (best)" — every fold count that gives each split a fold, up to 20,
cheapest kept — and "SGKF (20)", always 20 folds, the number matching 70/15/15
exactly.

Picking the cheapest fold count scores the baseline **on splitkit's own objective**,
which is not a choice a `StratifiedGroupKFold` user can make, so it is an upper
bound on the baseline rather than ordinary use. The runner now reports ordinary use
as its headline `SGKF` column — one call at the fold count whose ratios fit the
request best, which is what `SGKFBaseline(tune=False)` does — and keeps the tuned
variant beside it as `SGKF-best`. "SGKF (20)" is gone: in the table below it never
beat "SGKF (best)", tied with it on three of the nine datasets and lost on the
other six, so it cost a column without settling anything.

Multi-label and count data are expanded into single-label items, at most 300,000
in total.

| dataset | annealing | exact (20 s) | evolution | SGKF (best) | SGKF (20) | random |
|---|---|---|---|---|---|---|
| CelebA | 0.215 ± 0.024 | 0.215\* | **0.154 ± 0.011** | 1.055 ± 0.125 | 1.055 ± 0.125 | 2.098 ± 0.107 |
| ISIC 2020 | 0.589 ± 0.001 | **0.583** | **0.583 ± 0.000** | 0.803 ± 0.098 | 6.04 ± 3.47 | 0.659 ± 0.019 |
| BCSS | 7.49 ± 0.17 | **7.20** | 7.48 ± 0.04 | 21.33 | 49.30 | 10.74 ± 0.32 |
| synth_large_complex | 0.420 ± 0.027 | **0.410** | 0.575 ± 0.044 | 3.59 ± 0.08 | 9.54 ± 0.60 | 12.42 ± 0.39 |
| synth_easy_balanced | 0.040 ± 0.006 | **0.008** | 0.011 ± 0.002 | 0.118 ± 0.026 | 0.118 ± 0.026 | 0.097 ± 0.011 |
| synth_mild_imbalance | **0.122 ± 0.017** | 0.143 | 0.146 ± 0.019 | 0.692 | 0.692 | 1.785 ± 0.140 |
| synth_heavy_imbalance | 2.34 ± 0.11 | **1.91** | 2.52 ± 0.07 | 7.60 | 28.39 ± 0.05 | 11.67 ± 0.58 |
| synth_few_groups | 1.61 ± 0.19 | **1.01** | 2.27 ± 0.19 | 5.95 ± 0.42 | 17.61 | 9.79 ± 0.69 |
| synth_concentrated | 7.76 ± 0.09 | **7.64** (proven optimal, 0.2 s) | 7.74 ± 0.07 | 18.66 ± 1.99 | 30.57 ± 1.77 | 15.09 ± 0.55 |
| mean time | 1.3 s | 0.2–20 s | 12–204 s | 0.5–49 s | 0.1–5.5 s | 7–159 s |

\* CelebA has more than 10,000 distinct groups, so the exact strategy hands over to
annealing.

Costs are comparable within a row, not across datasets. The table was measured
with inverse-frequency class weights, the 0.1.0 default; `class_weights` now
defaults to `"uniform"`, which changes which assignments the cost prefers, so the
table is re-measured before 0.2.0 and the rankings in it hold for the old
weighting only.

Cost is what splitkit's strategies minimise and the others do not, so each report in
`results/` also lists metrics that depend on no objective
(`splitkit.split_metrics`): class-share errors, rLD (relative label distribution,
Tiittanen et al. 2022), split-size error and empty (split, class) pairs.

## Datasets

The grouped count matrices for BCSS, ISIC 2020 and the synthetic sets are committed
under `datasets/*/preprocessed/` as `.npz` files (load them with
`splitkit.load_npz`), so the raw data is not needed for those. CelebA's terms do not
allow redistributing it, so build that one yourself (see below); without it the
benchmark skips CelebA.

| dataset | groups | classes | items | grouping |
|---|---|---|---|---|
| CelebA | 10,177 | 40 | 202,599 | face images per identity; 40 binary attributes |
| ISIC 2020 | 2,056 | 9 | 33,126 | dermoscopy images per patient; 1.8% melanoma |
| BCSS | 151 | 21 | 8,768 | 512×512 tiles per whole-slide image; pixel counts per tissue class |
| synth_large_complex | 763 | 25 | 100,002 | large search space, many classes |
| synth_easy_balanced | 500 | 5 | 10,005 | balanced classes |
| synth_mild_imbalance | 297 | 10 | 15,000 | mild power-law imbalance |
| synth_heavy_imbalance | 158 | 20 | 50,001 | majority class holds ~75% of items |
| synth_few_groups | 96 | 15 | 8,001 | few, large groups |
| synth_concentrated | 56 | 12 | 20,000 | each class in only a few groups |

The synthetic sets come from `splitkit.from_preset(name)`.

### Origin and licenses

The committed files contain only per-group class counts, with no images or metadata.
They keep the licenses of their sources and are **not** covered by splitkit's MIT
license:

| dataset | source | license of the derived file |
|---|---|---|
| BCSS | [github.com/PathologyDataScience/BCSS](https://github.com/PathologyDataScience/BCSS) | CC0 1.0 |
| ISIC 2020 | [challenge.isic-archive.com/data/2020](https://challenge.isic-archive.com/data/2020/) | CC BY-NC 4.0: attribution required, non-commercial use only |
| CelebA | [mmlab.ie.cuhk.edu.hk/projects/CelebA.html](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) | not included; non-commercial research use under the CelebA agreement |

The synthetic sets are generated by splitkit and fall under its MIT license.

To build the real fixtures from the original downloads (required for CelebA):

```bash
uv run python -m benchmarks.etl.bcss   --data-dir datasets/bcss
uv run python -m benchmarks.etl.celeba --data-dir datasets/celeb-faces
uv run python -m benchmarks.etl.isic   --data-dir datasets/isic2020
```

### Citations

- **BCSS:** Amgad M, Elfandy H, Hussein H, Atteya LA, Elsebaie MAT, Gutman DA,
  Cooper LAD. Structured crowdsourcing enables convolutional segmentation of
  histology images. *Bioinformatics* 35(18):3461–3467, 2019.
- **CelebA:** Liu Z, Luo P, Wang X, Tang X. Deep learning face attributes in the
  wild. *ICCV*, 2015.
- **rLD:** Tiittanen H, Holm L, Törönen P. Novel split quality measures for stratified
  multilabel cross validation with application to large and sparse gene ontology
  datasets. *Applied Computing and Intelligence* 2(1):49–62, 2022,
  [doi:10.3934/aci.2022003](https://doi.org/10.3934/aci.2022003).
- **ISIC 2020:** International Skin Imaging Collaboration. SIIM-ISIC 2020 Challenge
  Dataset. International Skin Imaging Collaboration,
  [doi:10.34970/2020-ds01](https://doi.org/10.34970/2020-ds01), 2020. Images from
  Hospital Clínic de Barcelona, Medical University of Vienna, Memorial Sloan
  Kettering Cancer Center, Melanoma Institute Australia, The University of
  Queensland, and the University of Athens Medical School. Described in: Rotemberg
  V, Kurtansky N, Betz-Stablein B, et al. A patient-centric dataset of images and
  metadata for identifying melanomas using clinical context. *Scientific Data*
  8(1):34, 2021.
