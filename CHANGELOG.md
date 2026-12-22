# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `--class-weights {uniform,inverse_frequency}` and `--size-weight` on the CLI,
  matching the `splitkit.split()` defaults. Without them the weighting was fixed,
  so after the default changed a CLI user had no way to reproduce a pre-0.2.0
  split; `--class-weights inverse_frequency` restores it.
- `SplitResult.metrics()` and `splitkit.split_metrics()`: split quality that does
  not depend on the objective (class-share, prevalence and size errors, and empty
  (split, class) pairs). Reports show the class-share errors.

### Changed

- `class_weights` now defaults to `"uniform"` instead of `"inverse_frequency"`,
  which changes the split `splitkit.split()` returns and the scale of its cost.
  The cost already divides each error by the class's target count, which puts
  rare and common classes on roughly the same scale; an inverse frequency on top
  of that made an error on a common class nearly free, so the class left furthest
  from its requested share was usually a common one: on ISIC 2020 that was
  `nevus`, one image in six, at 11.4 pp, which equal weights bring to 0.002 pp
  while leaving no rare class worse off than before — the four smallest are
  unmoved to three decimals and `melanoma` improves slightly, 0.147 to 0.137 pp
  (the worst class is then `lentigo NOS`, at 1.8 pp under both). Measured with annealing at 300,000
  evaluations on a
  70/15/15 split, 10 seeds, over all nine benchmark datasets, equal weights
  lower the largest class-share error on eight of them (ISIC 11.41 -> 1.82 pp,
  synth_heavy_imbalance 18.96 -> 4.12, synth_few_groups 11.51 -> 4.11,
  synth_large_complex 6.85 -> 0.39, CelebA 1.60 -> 0.43) and tie on BCSS, whose
  worst class is pinned by indivisible groups at 22.8 pp. The mean class-share
  error drops on eight datasets too; synth_easy_balanced, 0.055 -> 0.062 pp, is
  the exception. What it costs: split sizes (BCSS 0.04 -> 0.37 pp,
  synth_heavy_imbalance 0.17 -> 0.67; `size_weight=2` brings BCSS back to
  0.20 pp) and individual classes, on BCSS 5 of 15 further off target by more
  than 0.1 pp, including its rarest scored class, `lymphatics`, from 1.1 to
  12.1 pp. Pass `class_weights="inverse_frequency"` to keep the old behaviour;
  `splitkit.evaluate()` and `SplitProblem.build()` take it too.
- The `sgkf` baseline tries every feasible number of folds and keeps the cheapest
  split, instead of deriving one number from the rarest class. `n_folds=` fixes it.
  Because that choice is made on splitkit's own objective, it is an upper bound on
  the baseline rather than ordinary use; the new `tune=False` evaluates only the
  fold count whose ratios fit the request best, which is what a
  `StratifiedGroupKFold` user actually gets. The default stays `tune=True`.
- The benchmark runner (`benchmarks/`, not shipped in the wheel) now takes
  `--time SECONDS` to give every strategy the same wall clock instead of the same
  300,000 evaluations, writing to separate `*_time<N>s` files. An evaluation budget
  flatters the slower strategies: differential evolution takes minutes where
  annealing takes a second. Every report also names the hardware and carries the
  exact solver's lower bound, optimality gap and whether optimality was proved, so
  its machine-dependent column can be read honestly. Its baseline columns are now
  `SGKF` (one ordinary call) and `SGKF-best` (the tuned upper bound); the fixed
  20-fold column is gone.

### Fixed

- `strategy="exact"` no longer discards a `time_budget` when it hands over to
  annealing. Falling back on a dataset with too many group types, or when the
  solver finds nothing in time, built a fresh evaluation-only budget, so a caller
  who asked for five seconds got an unbounded 300,000-evaluation run instead. The
  caller's time limit and target cost now carry through.
- `size_weight=float("nan")` is rejected instead of quietly disabling the size
  column: `nan < 0` and `nan > 0` are both false, so it passed validation and then
  silently changed the objective. Infinity is rejected too.

### Removed

- `PreparedObjective.row()` and the `separable` flag on `Objective` and
  `PreparedObjective` (unused by all strategies). As a consequence,
  `isinstance(prepared, LinearObjective)` no longer requires `row` or `separable`.

### Fixed

- The `sgkf` baseline could leave a split without any fold, so the published
  ISIC 2020 and BCSS results had an empty test set. The benchmark tables are
  corrected, with 10 seeds per dataset.
- The `sgkf` baseline keeps groups that downscaling rounds away (615 identities on
  CelebA) instead of putting them all in the first split.

- `SplitResult.gap()` returns `inf` above a lower bound of zero, and reports show
  `gap: n/a`, instead of an absurdly large percentage when the exact solver times
  out early.
- Every split now receives at least one group. With few groups, annealing,
  evolution and random search could return an empty split.
- Group keys that differ only by type, such as `1` and `"1"`, raise an error.
  They were treated as two groups, so one patient could land in two splits, and
  `assign_column()` labelled their rows differently from `.indices`.
- `worst_cell()` and the reports ignore classes excluded as unstratifiable.
- `SplitResult.relative_error` uses the objective's `eps` instead of always 1.

## [0.1.0] - 2026-10-06

Initial release.

### Added

- `splitkit.split()`: group-aware stratified splitting into any number of parts
  with any ratios. Groups never cross splits, and class balance is optimised
  directly. Accepts a DataFrame (`label_col`, multi-label `label_cols`, or
  per-class `count_cols`), plain `groups=`/`y=` arrays, or a `GroupedDataset`.
- `SplitResult` with item indices (`.indices`), group ids (`.groups`), pandas
  helpers (`.assign_column()`, `.to_frame()`, `.counts_frame()`) and a quality
  report (`.summary()`), including classes too rare to stratify.
- `splitkit.evaluate()` to score a split made elsewhere on the same objective.
- Strategies: simulated annealing (default), an exact MILP solver that reports a
  proven optimum or lower bound, differential evolution for very large datasets,
  and random search and `StratifiedGroupKFold` (`[sklearn]` extra) baselines.
- Budgets by evaluation count or wall-clock time, and reproducible results
  with `seed=`.
- `splitkit` command line for CSV/TSV files.
- `splitkit.viz` plots of per-class allocation and convergence (`[viz]` extra).
- A live progress bar (`progress=True`, on by default in the command line) and a
  styled report via `rich.print(result)`.
- `GroupedDataset` builders, pickle-free `.npz` I/O, and synthetic datasets for
  experiments.
- Requires numpy, pandas, SciPy and rich; plots and the SGKF baseline are
  optional (`[all]`). Python 3.10–3.14, fully typed.

[Unreleased]: https://github.com/MarcinKvzniar/splitkit/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/MarcinKvzniar/splitkit/releases/tag/v0.1.0
