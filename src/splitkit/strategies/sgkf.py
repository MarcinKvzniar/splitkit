"""scikit-learn StratifiedGroupKFold reference baseline."""

from __future__ import annotations

import time
import warnings

import numpy as np

from ..problem import Budget, SplitProblem
from .base import Outcome, Strategy, resolve_max_evals
from .registry import register_strategy

__all__ = ["SGKFBaseline", "largest_remainder"]

_MAX_MATERIALIZED_ITEMS = 300_000


def largest_remainder(ratios: np.ndarray, total: int) -> list[int]:
    """Apportion ``total`` indivisible units across ``ratios`` (largest remainder)."""
    exact = ratios * total
    base = np.floor(exact).astype(int)
    remainder = total - int(base.sum())
    if remainder > 0:
        order = np.argsort(-(exact - base))
        base[order[:remainder]] += 1
    return [int(b) for b in base]


@register_strategy
class SGKFBaseline(Strategy):
    """scikit-learn's ``StratifiedGroupKFold``, binned into the requested ratios.

    A benchmark baseline: it materialises a per-item table (downscaled above
    300k items), so it is slow and approximate. With ``tune=True`` (default),
    every feasible fold count is tried (one evaluation each, best ratio fit
    first) and the split cheapest on splitkit's objective is kept — an upper
    bound on the baseline rather than ordinary use, since a standalone
    ``StratifiedGroupKFold`` user cannot select by splitkit's cost. With
    ``tune=False``, only the best-ratio-fit fold count is evaluated once.

    Parameters
    ----------
    max_folds
        Most folds to try; raised if the smallest ratio needs more.
    n_folds
        Use exactly this many folds instead of trying several.
    tune
        If ``True`` (default), try all feasible fold counts and keep the
        cheapest split on splitkit's objective. If ``False``, evaluate only
        the single fold count whose induced ratios best fit ``ratios``.
    """

    name = "sgkf"
    deterministic = False
    requires = ("sklearn",)

    def __init__(
        self, max_folds: int = 20, n_folds: int | None = None, tune: bool = True
    ) -> None:
        self.max_folds = max_folds
        self.n_folds = n_folds
        self.tune = tune

    def run(
        self,
        problem: SplitProblem,
        budget: Budget,
        rng: np.random.Generator,
        warm_start: np.ndarray | None = None,
    ) -> Outcome:
        try:
            from sklearn.model_selection import StratifiedGroupKFold
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "The SGKF baseline requires scikit-learn. "
                "Install it with: pip install 'splitkit[sklearn]'"
            ) from exc

        deadline = budget.deadline_from(time.perf_counter())
        max_evals = resolve_max_evals(budget)
        k = problem.n_splits
        y, groups = _item_table(problem.data.group_vectors)
        # scikit-learn needs a group per fold and some class with an item per fold.
        fold_limit = min(len(np.unique(groups)), int(np.bincount(y).max()))
        # Groups without any class mass are invisible to scikit-learn; place them at random.
        unseen = np.setdiff1d(np.arange(problem.n_groups), groups)
        unseen_split = rng.choice(k, size=len(unseen), p=problem.ratios)
        seed = int(rng.integers(np.iinfo(np.int32).max))

        best_assignment, best_cost = np.empty(0, dtype=np.intp), float("inf")
        cost_history: list[tuple[int, float]] = []
        n_evals = 0
        candidates = self._candidates(problem, fold_limit)
        if not self.tune:
            candidates = candidates[:1]
        for folds_per_split in candidates:
            cv = StratifiedGroupKFold(sum(folds_per_split), shuffle=True, random_state=seed)
            fold_to_split = np.repeat(np.arange(k), folds_per_split)
            assignment = np.empty(problem.n_groups, dtype=np.intp)
            assignment[unseen] = unseen_split
            with warnings.catch_warnings():
                # Classes rarer than the folds are expected here.
                warnings.filterwarnings("ignore", "The least populated class")
                for fold, (_, items) in enumerate(cv.split(y[:, np.newaxis], y, groups)):
                    assignment[groups[items]] = fold_to_split[fold]

            assignment = problem.fill_empty_splits(assignment)
            cost = problem.evaluate(assignment)
            n_evals += 1
            if cost < best_cost:
                best_assignment, best_cost = assignment, cost
                cost_history.append((n_evals, cost))
            if n_evals >= max_evals or time.perf_counter() >= deadline:
                break

        return Outcome(
            assignment=best_assignment,
            cost=best_cost,
            n_evals=n_evals,
            n_iterations=n_evals,
            converged=True,
            cost_history=cost_history,
        )

    def _candidates(self, problem: SplitProblem, fold_limit: int) -> list[list[int]]:
        """Folds-per-split options, each split getting at least one fold."""
        ratios, k = problem.ratios, problem.n_splits
        limit = max(k, fold_limit)
        if self.n_folds is not None:
            numbers = [min(max(self.n_folds, k), limit)]
        else:
            needed = int(np.ceil(1 / ratios.min()))
            numbers = list(range(k, min(limit, max(self.max_folds, needed)) + 1))

        options = [largest_remainder(ratios, n) for n in numbers]
        feasible = [o for o in options if min(o) > 0]
        if not feasible:  # too few folds for the smallest ratio: one each, then share the rest
            extra = largest_remainder(ratios, numbers[-1] - k)
            feasible = [[1 + e for e in extra]]
        return sorted(
            feasible, key=lambda o: round(float(np.abs(np.array(o) / sum(o) - ratios).max()), 9)
        )


def _item_table(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One ``(class, group)`` row per item, rebuilt from counts as scikit-learn needs."""
    scale = min(1.0, _MAX_MATERIALIZED_ITEMS / vectors.sum())
    counts = np.rint(vectors * scale).astype(np.intp)
    lost = np.flatnonzero((counts.sum(axis=1) == 0) & (vectors.sum(axis=1) > 0))
    counts[lost, vectors[lost].argmax(axis=1)] = 1  # keep groups the downscale rounds away
    groups, classes = np.nonzero(counts)
    repeats = counts[groups, classes]
    return np.repeat(classes, repeats), np.repeat(groups, repeats)
