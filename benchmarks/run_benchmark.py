"""Benchmark runner: compare split optimizers across multiple seeds.
Evaluates Mean +/- Std Dev of cost and plots mean convergence curves with shaded std regions.

Usage: uv run python -m benchmarks.run_benchmark [bcss|celeba|isic|synth_*] [--time SECONDS]
"""

import argparse
import glob
import io
import math
import os
import platform
import time
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import scipy

from splitkit import Budget, GroupedDataset, SplitProblem, split_metrics
from splitkit.io import load_npz
from splitkit.strategies import (
    DifferentialEvolution,
    ExactMILP,
    RandomSearch,
    SGKFBaseline,
    SimulatedAnnealing,
)

MAX_EVALS = 300_000
RATIOS = (0.70, 0.15, 0.15)
# Spelled out rather than left to the defaults, so a report says which objective
# produced it and old reports are not silently mixed with new ones.
CLASS_WEIGHTS = "uniform"
SIZE_WEIGHT = 1.0
N_RUNS = 10
SEEDS = [42 + i for i in range(N_RUNS)]
EXACT_TIME_LIMIT = 20.0

_OPTIMIZERS = [
    ("SA", SimulatedAnnealing, dict()),
    ("DE", DifferentialEvolution, dict()),
    ("RS", RandomSearch, dict()),
    # Ordinary use: one call at the fold count whose ratios fit the request best.
    ("SGKF", SGKFBaseline, dict(tune=False)),
    # An upper bound on the baseline, not ordinary use: every feasible fold count,
    # cheapest kept by splitkit's own objective -- a choice a StratifiedGroupKFold
    # user has no way to make. Reported separately so the two are never conflated.
    ("SGKF-best", SGKFBaseline, dict(tune=True)),
    ("Exact", ExactMILP, dict()),
]

# Deterministic up to the time limit, so it runs once.
_ONE_SHOT_BUDGETS = {"Exact": Budget(time_limit=EXACT_TIME_LIMIT)}
# Shown as horizontal lines: their evaluations are not comparable with the searches'.
_REFERENCE_LINES = {"SGKF", "SGKF-best", "Exact"}

_STYLE = {
    "SA": dict(color="#1f77b4", linestyle="-", linewidth=1.8),
    "DE": dict(color="#d62728", linestyle="-", linewidth=1.8),
    "RS": dict(color="#ff7f0e", linestyle="--", linewidth=1.8),
    "SGKF": dict(color="#2ca02c", linestyle=":", linewidth=2.0),
    "SGKF-best": dict(color="#8c564b", linestyle=":", linewidth=2.0),
    "Exact": dict(color="#9467bd", linestyle="-.", linewidth=2.0),
}

_DATASET_PATHS = {
    "bcss": "datasets/bcss/preprocessed/groups.npz",
    "celeba": "datasets/celeb-faces/preprocessed/groups.npz",
    "isic": "datasets/isic2020/preprocessed/groups.npz",
}
for _pkl in sorted(glob.glob("datasets/synthetic/preprocessed/*.npz")):
    _DATASET_PATHS[os.path.splitext(os.path.basename(_pkl))[0]] = _pkl


# Objective-independent metrics (see splitkit.split_metrics): name -> report column.
_METRICS = {
    "max_share_error": "Max share",
    "mean_share_error": "Mean share",
    "mean_prevalence_error": "rLD",
    "size_error": "Size",
    "empty_cells": "Empty",
}


def _result_folder(name: str) -> str:
    return "synthetic" if name.startswith("synth_") else name


def _hardware() -> str:
    """Recorded in every report: the exact solver's time limit makes its row machine-dependent."""
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:  # not Linux; the platform fallback above stands
        pass
    return (
        f"{cpu} | {os.cpu_count()} logical cores | {platform.system()} {platform.release()} | "
        f"Python {platform.python_version()} | numpy {np.__version__} | scipy {scipy.__version__}"
    )


def _gap(cost: float, lower_bound: float | None) -> float | None:
    """Relative optimality gap. Mirrors ``SplitResult.gap`` in src/splitkit/result.py."""
    if lower_bound is None:
        return None
    if abs(lower_bound) < 1e-12:
        return math.inf if cost > lower_bound else 0.0
    return (cost - lower_bound) / abs(lower_bound)


def _gap_text(gap: float | None, proved_optimal: bool) -> str:
    """``-`` when a strategy reports no bound, ``n/a`` when a zero bound leaves it undefined."""
    if proved_optimal:
        return "optimal"
    if gap is None:
        return "-"
    return "n/a" if math.isinf(gap) else f"{gap:.2%}"


def _budget_for(label: str, time_budget: float | None) -> Budget:
    """Equal evaluations by default; ``--time`` gives every strategy the same wall clock.

    A time budget is a soft deadline, not a spend. Strategies check it between
    evaluations, so a short one overshoots; the SGKF baseline stops early when it
    has tried every fold count it means to, and is cut off part-way when it has not.
    """
    if time_budget is not None:
        return Budget(time_limit=time_budget)
    return _ONE_SHOT_BUDGETS.get(label, Budget(max_evals=MAX_EVALS))


def run_one(dataset_name: str, time_budget: float | None = None) -> tuple[GroupedDataset, dict]:
    """Runs all optimizers across all seeds for a single dataset."""
    data = load_npz(_DATASET_PATHS[dataset_name])
    # Weights and targets are shared by every strategy, so build the problem once.
    problem = SplitProblem.build(data, RATIOS, class_weights=CLASS_WEIGHTS, size_weight=SIZE_WEIGHT)
    results = {}

    for label, cls, kwargs in _OPTIMIZERS:
        costs = []
        histories = []
        times = []
        metrics = []

        runs_to_do = 1 if label in _ONE_SHOT_BUDGETS else N_RUNS
        budget = _budget_for(label, time_budget)
        fell_back = False

        for idx in range(runs_to_do):
            seed = SEEDS[idx]
            strategy = cls(**kwargs)

            # The exact solver hands over to annealing when a dataset has too many
            # group types or the MILP finds nothing in time, and says so only in a
            # warning. Catch it, or the Exact row would report an annealing result.
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                t0 = time.perf_counter()
                res = strategy.run(problem, budget, np.random.default_rng(seed))
                elapsed = time.perf_counter() - t0
            fell_back |= any("using annealing instead" in str(w.message) for w in caught)
            if not np.bincount(res.assignment, minlength=problem.n_splits).all():
                raise RuntimeError(f"{label} left a split of {dataset_name} empty (seed {seed}).")

            costs.append(res.cost)
            histories.append(res)
            times.append(elapsed)
            metrics.append(
                split_metrics(data, res.assignment, RATIOS, exclude=problem.dropped_classes)
            )

        mean_cost = np.mean(costs)
        std_cost = np.std(costs) if len(costs) > 1 else 0.0
        mean_time = np.mean(times)
        # Bounds come from the run that produced the reported best cost, so the gap
        # below is the gap of a split that actually exists.
        best = int(np.argmin(costs))
        lower_bound = histories[best].lower_bound

        results[label] = {
            "mean_cost": mean_cost,
            "std_cost": std_cost,
            "mean_time": mean_time,
            "mean_evals": float(np.mean([h.n_evals for h in histories])),
            "lower_bound": lower_bound,
            "gap": _gap(costs[best], lower_bound),
            "proved_optimal": all(h.proved_optimal for h in histories),
            "fell_back": fell_back,
            "metrics": {m: float(np.mean([getattr(x, m) for x in metrics])) for m in _METRICS},
            "all_costs": costs,
            "all_histories": histories,
        }

    return data, results


def _x_limit(results: dict) -> float:
    """Evaluation axis: the fixed budget, or under ``--time`` the most any search reached.

    Taken from ``n_evals`` rather than the recorded history, which stops at the last
    improvement and so falls short of where the search actually ended.
    """
    reached = [
        res.n_evals
        for label, d in results.items()
        if label not in _REFERENCE_LINES
        for res in d["all_histories"]
    ]
    return max([*reached, 1]) if reached else MAX_EVALS


def _curve(res) -> tuple[list[int], list[float]]:
    """A run's history, closed off at the evaluation count and cost it finished on.

    Strategies record a point only when the best cost improves, and differential
    evolution samples periodically, so the last recorded point can sit well short
    of the reported final cost. Without this the plotted curve ends above the cost
    the table prints for the same run.
    """
    history = res.cost_history or [(1, res.cost)]
    evals = [e for e, _ in history]
    costs = [c for _, c in history]
    if res.n_evals > evals[-1]:
        evals.append(res.n_evals)
        costs.append(res.cost)
    elif costs[-1] != res.cost:
        costs[-1] = res.cost
    return evals, costs


def plot_convergence(
    name: str, results: dict, outdir: str, *, x_limit: float, suffix: str, note: str
):
    """Plots the mean convergence curve with a +/- Std Dev shaded region."""
    _fig, ax = plt.subplots(figsize=(8, 5))

    ffe_grid = np.linspace(0, x_limit, 1000)

    for label, data in results.items():
        sty = _STYLE.get(label, {})

        if label in _REFERENCE_LINES:
            ax.axhline(y=data["mean_cost"], label=f"{label} (Cost: {data['mean_cost']:.4f})", **sty)
        else:
            interp_costs = []

            for res in data["all_histories"]:
                raw_evals, raw_costs = _curve(res)

                idx = np.searchsorted(raw_evals, ffe_grid, side="right") - 1
                idx = np.clip(idx, 0, len(raw_costs) - 1)
                interp_costs.append(np.array(raw_costs)[idx])

            interp_costs = np.array(interp_costs)
            mean_curve = np.mean(interp_costs, axis=0)
            std_curve = np.std(interp_costs, axis=0)

            label_str = f"{label} (Mean: {data['mean_cost']:.4f} ± {data['std_cost']:.4f})"

            ax.plot(
                ffe_grid,
                mean_curve,
                label=label_str,
                color=sty.get("color"),
                linestyle=sty.get("linestyle"),
                linewidth=sty.get("linewidth"),
            )

            lower = np.maximum(0, mean_curve - std_curve)
            upper = mean_curve + std_curve
            ax.fill_between(ffe_grid, lower, upper, color=sty.get("color"), alpha=0.2)

    ax.set_title(f"Convergence Comparison on '{name}' ({N_RUNS} runs, {note})", fontweight="bold")
    ax.set_xlabel("Function Evaluations (FFE)")
    ax.set_ylabel("Cost (Weighted MAPE)")
    ax.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{x / 1_000:.0f}k" if x >= 1_000 else f"{x:.0f}")
    )
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"convergence_{name}{suffix}.png"), dpi=150)
    plt.close()


def _positive_seconds(text: str) -> float:
    """``--time`` must be a real duration: argparse's ``float`` would take nan and inf."""
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive number of seconds, got {text!r}")
    return value


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.run_benchmark",
        description="Compare split optimizers across seeds on the prepared datasets.",
    )
    parser.add_argument(
        "datasets",
        nargs="*",
        help="dataset names; default: every one built locally",
    )
    parser.add_argument(
        "--time",
        type=_positive_seconds,
        metavar="SECONDS",
        dest="time_budget",
        help="equal wall-clock mode: give every strategy this many seconds instead of a "
        f"fixed {MAX_EVALS:,}-evaluation budget. Writes to separate report files, so "
        "it never overwrites the evaluation-budget results.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    time_budget = args.time_budget
    built = [n for n, p in _DATASET_PATHS.items() if os.path.exists(p)]
    names = args.datasets if args.datasets else built
    if not args.datasets and len(built) < len(_DATASET_PATHS):
        print(f"Skipping datasets not built locally: {sorted(set(_DATASET_PATHS) - set(built))}")

    # Validate datasets
    for n in names:
        if n not in _DATASET_PATHS:
            raise SystemExit(f"Error: Unknown dataset '{n}'. Valid options: {list(_DATASET_PATHS)}")
        if n not in built:
            raise SystemExit(f"Error: {_DATASET_PATHS[n]} not found; see benchmarks/README.md.")

    # Separate filenames per mode, so equal-time numbers never overwrite equal-evaluation ones.
    suffix = "" if time_budget is None else f"_time{time_budget:g}s"
    budget_note = (
        f"{MAX_EVALS:,} evaluations each"
        if time_budget is None
        else f"{time_budget:g} s wall clock each"
    )
    hardware = _hardware()

    os.makedirs("results", exist_ok=True)
    summary_rows = []

    # Spelled out once here and again in every report, so a saved file says what
    # produced it without the stdout it scrolled past.
    runs_note = (
        f"{N_RUNS} runs, seeds {SEEDS[0]}-{SEEDS[-1]}; {', '.join(sorted(_ONE_SHOT_BUDGETS))} once"
    )
    budget_caveat = (
        f"Exact ignores the evaluation budget and takes {EXACT_TIME_LIMIT:g} s"
        if time_budget is None
        else "a soft deadline: strategies check it between evaluations, and SGKF "
        "stops early when done or is cut off part-way when not"
    )

    print("Stratified Data Split Benchmark")
    print(f"Budget: {budget_note}  ({budget_caveat})")
    print(f"Weights: class_weights={CLASS_WEIGHTS}, size_weight={SIZE_WEIGHT}")
    print(f"Hardware: {hardware}")
    print(f"Runs per algorithm: {runs_note}")

    for name in names:
        print(f"-> Benchmarking {name:<22} ... ", end="", flush=True)
        data, results = run_one(name, time_budget)

        outdir = os.path.join("results", _result_folder(name))
        os.makedirs(outdir, exist_ok=True)

        plot_convergence(
            name,
            results,
            outdir,
            x_limit=MAX_EVALS if time_budget is None else _x_limit(results),
            suffix=suffix,
            note=budget_note,
        )

        best_alg = min(results.keys(), key=lambda k: results[k]["mean_cost"])
        print(
            f"Done. Best: {best_alg} ({results[best_alg]['mean_cost']:.4f} ± {results[best_alg]['std_cost']:.4f})"
        )

        with open(os.path.join(outdir, f"{name}_report{suffix}.txt"), "w") as f:
            f.write(f"=== BENCHMARK REPORT: {name} ===\n")
            f.write(f"Groups: {data.n_groups} | Classes: {data.n_classes}\n")
            f.write(f"Budget: {budget_note} ({budget_caveat})\n")
            f.write(f"Runs: {runs_note}\n")
            f.write(
                f"Objective: wmape | class_weights: {CLASS_WEIGHTS} | "
                f"size_weight: {SIZE_WEIGHT} | ratios: {RATIOS}\n"
            )
            f.write(f"Hardware: {hardware}\n")
            f.write("-" * 92 + "\n")
            f.write(
                f" {'Algorithm':<10} | {'Mean Cost':<12} | {'Std Dev':<10} | "
                f"{'Mean Time':>10} | {'Mean Evals':>12} | {'Gap':>9}\n"
            )
            f.write("-" * 92 + "\n")
            for label, d in results.items():
                shown = f"{label}*" if d["fell_back"] else label
                f.write(
                    f" {shown:<10} | {d['mean_cost']:<12.4f} | ± {d['std_cost']:<8.4f} | "
                    f"{d['mean_time']:>9.2f}s | {d['mean_evals']:>12,.0f} | "
                    f"{_gap_text(d['gap'], d['proved_optimal']):>9}\n"
                )
            if any(d["fell_back"] for d in results.values()):
                f.write(
                    "\n* The exact solver handed over to annealing on this dataset, so the\n"
                    "  row above is an annealing result and not an exact one. Compare it\n"
                    "  with the SA row, not with a proved optimum.\n"
                )
            for label, d in results.items():
                if d["lower_bound"] is not None:
                    status = " [PROVEN OPTIMAL]" if d["proved_optimal"] else ""
                    f.write(f"\n{label} lower bound: {d['lower_bound']:.6g}{status}\n")
            f.write("\nObjective-independent metrics (means; share and size errors in pp)\n")
            f.write(
                f" {'Algorithm':<10} | " + " | ".join(f"{h:>10}" for h in _METRICS.values()) + "\n"
            )
            for label, d in results.items():
                values = " | ".join(f"{v:>10.3f}" for v in d["metrics"].values())
                f.write(f" {label:<10} | {values}\n")
            f.write(
                "\nSGKF is one ordinary call at the fold count fitting the ratios best.\n"
                "SGKF-best tries every feasible fold count and keeps the cheapest by this\n"
                "objective: an upper bound on the baseline, not something a user can reproduce.\n"
            )

        summary_rows.append((name, data.n_groups, data.n_classes, results, best_alg))

    # Summary table
    buf = io.StringIO()
    algs = list(_STYLE.keys())

    header = (
        f"{'Dataset':<20} {'Groups':>8} {'Classes':>8} "
        + "".join(f"{a:>15}" for a in algs)
        + f" {'Winner':>8}"
    )
    buf.write("\n" + "=" * len(header) + "\n")
    buf.write(f"FINAL BENCHMARK SUMMARY (Mean Cost ± Std Dev; {runs_note})\n")
    buf.write(f"Budget: {budget_note} ({budget_caveat})\n")
    buf.write(
        f"Objective: wmape | class_weights: {CLASS_WEIGHTS} | "
        f"size_weight: {SIZE_WEIGHT} | ratios: {RATIOS}\n"
    )
    buf.write(f"Hardware: {hardware}\n")
    buf.write("=" * len(header) + "\n")
    buf.write(header + "\n")
    buf.write("-" * len(header) + "\n")

    for name, grp, cls, res, winner in summary_rows:
        row_str = f"{name:<20} {grp:>8} {cls:>8} "
        for a in algs:
            cost_str = f"{res[a]['mean_cost']:.3f}±{res[a]['std_cost']:.3f}" if a in res else "N/A"
            row_str += f"{cost_str:>15}"
        row_str += f" {winner:>8}"
        buf.write(row_str + "\n")

    buf.write("=" * len(header) + "\n")

    buf.write("\nLARGEST CLASS-SHARE ERROR (mean over runs, percentage points)\n")
    buf.write(f"{'Dataset':<20}" + "".join(f"{a:>12}" for a in algs) + "\n")
    for name, _, _, res, _ in summary_rows:
        row = "".join(f"{res[a]['metrics']['max_share_error']:>12.2f}" for a in algs)
        buf.write(f"{name:<20}{row}\n")

    # Under --time the exact solver gets the shared budget, not its own default limit.
    exact_limit = EXACT_TIME_LIMIT if time_budget is None else time_budget
    buf.write(f"\nEXACT SOLVER (one run, {exact_limit:g} s limit on the hardware above)\n")
    buf.write(f"{'Dataset':<20}{'Cost':>12}{'Lower bound':>15}{'Gap':>13}  {'Status'}\n")
    for name, _, _, res, _ in summary_rows:
        d = res["Exact"]
        lb = "-" if d["lower_bound"] is None else f"{d['lower_bound']:.4f}"
        if d["fell_back"]:
            status = "handed over to annealing -- not an exact result"
        else:
            status = "proved optimal" if d["proved_optimal"] else "not proved"
        buf.write(
            f"{name:<20}{d['mean_cost']:>12.4f}{lb:>15}"
            f"{_gap_text(d['gap'], d['proved_optimal']):>13}  {status}\n"
        )

    buf.write("\nMEAN WALL CLOCK (seconds) AND EVALUATIONS REACHED\n")
    buf.write(f"{'Dataset':<20}" + "".join(f"{a:>21}" for a in algs) + "\n")
    for name, _, _, res, _ in summary_rows:
        row = "".join(f"{res[a]['mean_time']:>8.2f}s {res[a]['mean_evals']:>11,.0f}" for a in algs)
        buf.write(f"{name:<20}{row}\n")
    summary_text = buf.getvalue()

    print(summary_text)
    with open(f"results/summary{suffix}.txt", "w") as f:
        f.write(summary_text)
