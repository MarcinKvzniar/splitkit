"""Split-quality metrics that do not depend on the objective being optimised."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass

import numpy as np

from .dataset import GroupedDataset
from .problem import normalize_ratios

__all__ = ["SplitMetrics", "split_metrics"]


@dataclass(frozen=True)
class SplitMetrics:
    """How far a split is from the requested one; every value is 0 for a perfect split.

    Parameters
    ----------
    max_share_error, mean_share_error
        Percentage points between a class's share in a split and the split's ratio.
    max_prevalence_error, mean_prevalence_error
        Relative difference between a class's frequency in a split and overall. The
        mean is the rLD of Tiittanen et al. (2022).
    size_error
        Largest difference, in percentage points, between a split's share of items
        and its ratio.
    empty_cells
        Number of (split, class) pairs without any of the class.
    """

    max_share_error:       float
    mean_share_error:      float
    max_prevalence_error:  float
    mean_prevalence_error: float
    size_error:            float
    empty_cells:           int


def split_metrics(
    data: GroupedDataset,
    assignment: np.ndarray,
    ratios: Sequence[float] = (0.70, 0.15, 0.15),
    *,
    exclude: Collection[str] | None = None,
) -> SplitMetrics:
    """Measure any group-to-split assignment, however it was made.

    Parameters
    ----------
    exclude
        Classes to leave out; by default those in fewer groups than there are splits.
    """
    ratio_arr = normalize_ratios(ratios)
    k = len(ratio_arr)
    assignment = np.asarray(assignment)
    if assignment.shape != (data.n_groups,):
        raise ValueError(
            f"assignment has shape {assignment.shape}, expected ({data.n_groups},)."
        )
    if assignment.min() < 0 or assignment.max() >= k:
        raise ValueError(f"assignment contains split indices outside [0, {k - 1}].")

    if exclude is None:
        kept = data.class_group_counts >= k
    else:
        kept = np.array([name not in exclude for name in data.class_names])
    kept &= data.global_class_counts > 0
    if not kept.any():
        raise ValueError("No class is left to measure.")

    onehot = np.eye(k)[assignment]
    counts = onehot.T @ data.group_vectors[:, kept]
    sizes = onehot.T @ data.group_sizes

    share_error = 100 * np.abs(counts / counts.sum(axis=0) - ratio_arr[:, np.newaxis])
    size_share = _divide(sizes, sizes.sum())
    # A class's frequency relative to overall is its share of the class over its share of items.
    relative = _divide(counts / counts.sum(axis=0), size_share[:, np.newaxis])
    prevalence_error = np.abs(relative - 1)

    return SplitMetrics(
        max_share_error=float(share_error.max()),
        mean_share_error=float(share_error.mean()),
        max_prevalence_error=float(prevalence_error.max()),
        mean_prevalence_error=float(prevalence_error.mean()),
        size_error=float(100 * np.abs(size_share - ratio_arr).max()),
        empty_cells=int((counts == 0).sum()),
    )


def _divide(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a / b``, with 0 wherever ``b`` is 0."""
    out = np.zeros(np.broadcast(a, b).shape)
    return np.asarray(np.divide(a, b, out=out, where=np.asarray(b) > 0))
