"""Objective-independent split metrics."""

from __future__ import annotations

import numpy as np
import pytest

from _helpers import make_dataset
from splitkit import split, split_metrics


def test_perfect_split_is_zero():
    data = make_dataset([[4, 2]] * 4)
    m = split_metrics(data, np.array([0, 0, 1, 1]), (0.5, 0.5))
    assert m.max_share_error == m.mean_share_error == 0
    assert m.max_prevalence_error == m.mean_prevalence_error == 0
    assert m.size_error == m.empty_cells == 0


def test_values_by_hand():
    data = make_dataset([[6, 0], [2, 4], [2, 6]])
    m = split_metrics(data, np.array([0, 0, 1]), (0.5, 0.5), exclude=())
    # Class shares in split 0 are 8/10 and 4/10; split 0 holds 12 of 20 items.
    assert m.max_share_error == pytest.approx(30)
    assert m.mean_share_error == pytest.approx(20)
    assert m.size_error == pytest.approx(10)
    # Relative frequencies: 0.8/0.6, 0.4/0.6 and 0.2/0.4, 0.6/0.4.
    assert m.max_prevalence_error == pytest.approx(0.5)
    assert m.mean_prevalence_error == pytest.approx((1 / 3 + 1 / 3 + 0.5 + 0.5) / 4)
    assert m.empty_cells == 0


def test_mean_prevalence_error_is_rld(multilabel):
    """rLD of Tiittanen et al. (2022), eq. 3."""
    assignment = np.array([0, 1, 0, 1, 0, 1])
    m = split_metrics(multilabel, assignment, (0.5, 0.5))
    v, n = multilabel.group_vectors, multilabel.group_sizes
    d = v.sum(axis=0) / n.sum()
    p = np.array([v[assignment == s].sum(axis=0) / n[assignment == s].sum() for s in (0, 1)])
    assert m.mean_prevalence_error == pytest.approx(np.mean(np.abs((d - p) / d)))


def test_does_not_depend_on_the_objective(tiny):
    a = split(tiny, (0.5, 0.5), max_evals=500, seed=0)
    assert a.metrics() == split_metrics(tiny, a.assignment, (0.5, 0.5))


def test_unstratifiable_classes_are_excluded_by_default(unstratifiable):
    assignment = np.array([0, 0, 0, 0, 1, 2])
    auto = split_metrics(unstratifiable, assignment)
    assert auto == split_metrics(unstratifiable, assignment, exclude=("c2",))
    assert auto.empty_cells == 0
    assert split_metrics(unstratifiable, assignment, exclude=()).empty_cells == 1


def test_empty_split_counts_its_cells(dense):
    m = split_metrics(dense, np.zeros(dense.n_groups, dtype=int), (0.5, 0.5))
    assert m.empty_cells == dense.n_classes
    assert m.max_prevalence_error == 1


def test_rejects_bad_input(tiny):
    with pytest.raises(ValueError, match="shape"):
        split_metrics(tiny, np.zeros(3, dtype=int))
    with pytest.raises(ValueError, match="outside"):
        split_metrics(tiny, np.full(6, 3))
    with pytest.raises(ValueError, match="No class"):
        split_metrics(tiny, np.zeros(6, dtype=int), exclude=tiny.class_names)
