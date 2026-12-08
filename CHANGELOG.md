# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `SplitResult.metrics()` and `splitkit.split_metrics()`: split quality that does
  not depend on the objective (class-share, prevalence and size errors, and empty
  (split, class) pairs). Reports show the class-share errors.

### Changed

- The `sgkf` baseline tries every feasible number of folds and keeps the cheapest
  split, instead of deriving one number from the rarest class. `n_folds=` fixes it.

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
