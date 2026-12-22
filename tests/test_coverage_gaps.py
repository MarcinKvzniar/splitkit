"""Paths that only trigger on larger inputs or non-default configuration.

Each is reachable in real use (the tuned DE variant, the large-problem count path,
the SGKF downscale) but not on the small fixtures the rest of the suite uses.
"""

from __future__ import annotations

import numpy as np
import pytest

from _helpers import make_dataset
from splitkit.problem import Budget, SplitProblem, elapsed_since
from splitkit.strategies import Strategy, get_strategy
from splitkit.strategies.registry import register_strategy


class TestLargeProblemCountPath:
    """count_matrix switches to a BLAS matmul once K*G gets large."""

    @pytest.fixture
    def big_problem(self) -> SplitProblem:
        rng = np.random.default_rng(0)
        data = make_dataset(rng.integers(0, 30, size=(20_000, 5)).astype(float))
        return SplitProblem.build(data, (0.7, 0.15, 0.15))

    def test_large_path_is_taken(self, big_problem):
        assert big_problem.n_splits * big_problem.n_groups >= 50_000

    def test_matches_explicit_masking(self, big_problem):
        rng = np.random.default_rng(1)
        a = rng.integers(0, 3, size=big_problem.n_groups)
        counts = big_problem.count_matrix(a)

        for s in range(3):
            np.testing.assert_allclose(
                counts[s], big_problem.vectors[a == s].sum(axis=0), rtol=1e-9
            )

    def test_conserves_total_mass(self, big_problem):
        rng = np.random.default_rng(2)
        a = rng.integers(0, 3, size=big_problem.n_groups)
        np.testing.assert_allclose(
            big_problem.count_matrix(a).sum(axis=0),
            big_problem.vectors.sum(axis=0),
            rtol=1e-9,
        )

    def test_empty_split_handled(self, big_problem):
        a = np.zeros(big_problem.n_groups, dtype=int)
        counts = big_problem.count_matrix(a)
        np.testing.assert_allclose(counts[1], 0.0)
        np.testing.assert_allclose(counts[2], 0.0)


class TestEvolutionVariants:
    """All eight DE variants must work, including the tuned DE/best/2/exp."""

    @pytest.fixture
    def problem(self) -> SplitProblem:
        rng = np.random.default_rng(5)
        data = make_dataset(rng.integers(1, 25, size=(40, 5)).astype(float))
        return SplitProblem.build(data, (0.6, 0.2, 0.2))

    @pytest.mark.parametrize("base", ["rand", "best"])
    @pytest.mark.parametrize("n_diffs", [1, 2])
    @pytest.mark.parametrize("cross", ["bin", "exp"])
    def test_variant_runs_and_is_valid(self, problem, base, n_diffs, cross):
        variant = f"DE/{base}/{n_diffs}/{cross}"
        out = get_strategy("evolution", variant=variant, pop_size=12).run(
            problem, Budget(max_evals=800), np.random.default_rng(0)
        )
        assert out.assignment.max() < problem.n_splits
        assert out.cost == pytest.approx(problem.evaluate(out.assignment), rel=1e-9)

    def test_benchmark_variant_is_deterministic(self, problem):
        """DE/best/2/exp with the tuned hyper-parameters, as the benchmark runs it."""
        kw = dict(
            variant="DE/best/2/exp", pop_size=50, f_weight=0.9, crossover_prob=0.5
        )
        runs = [
            get_strategy("evolution", **kw)
            .run(problem, Budget(max_evals=2000), np.random.default_rng(42))
            .cost
            for _ in range(2)
        ]
        assert runs[0] == runs[1]

    def test_min_pop_depends_on_variant(self):
        """DE/rand/2 needs more distinct individuals per step than DE/best/1."""
        get_strategy("evolution", variant="DE/best/1/bin", pop_size=3)
        with pytest.raises(ValueError, match="at least"):
            get_strategy("evolution", variant="DE/rand/2/bin", pop_size=5)

    def test_population_collapse_terminates(self, problem):
        """A collapsed population must end the run, not spin forever.

        Evaluations are only spent when a trial's argmax differs from its parent.
        Once the population converges no trial differs, so `n_evals` stops rising
        and a `while n_evals < max_evals` loop never exits on its own.
        """
        out = get_strategy("evolution", variant="DE/best/1/bin", pop_size=12).run(
            problem, Budget(max_evals=10**7), np.random.default_rng(0)
        )
        assert out.n_evals < 10**7
        assert out.converged
        assert out.cost == pytest.approx(problem.evaluate(out.assignment), rel=1e-9)

    def test_stops_on_time_limit(self):
        data = make_dataset(np.random.default_rng(0).integers(1, 50, (600, 12)))
        out = get_strategy("evolution", pop_size=10).run(
            SplitProblem.build(data, (0.7, 0.15, 0.15)),
            Budget(max_evals=10**9, time_limit=0.3),
            np.random.default_rng(0),
        )
        assert out.n_evals < 10**9
        assert not out.converged


class TestSGKFDownscale:
    """Above the item cap, SGKF rescales counts to keep the item table tractable."""

    def test_downscales_without_error(self):
        pytest.importorskip("sklearn")
        rng = np.random.default_rng(0)
        # ~2M items, comfortably over the 300k materialisation cap
        data = make_dataset(rng.integers(3000, 5000, size=(60, 8)).astype(float))
        assert data.group_vectors.sum() > 300_000

        problem = SplitProblem.build(data, (0.7, 0.15, 0.15))
        out = get_strategy("sgkf").run(
            problem, Budget(max_evals=1), np.random.default_rng(0)
        )
        assert out.assignment.max() < 3
        assert out.cost == pytest.approx(problem.evaluate(out.assignment), rel=1e-9)


class TestSGKFFolds:
    """The number of folds must never cost a split its share."""

    @staticmethod
    def _run(data, ratios=(0.7, 0.15, 0.15), max_evals=None, **params):
        pytest.importorskip("sklearn")
        problem = SplitProblem.build(data, ratios)
        strategy = get_strategy("sgkf", **params)
        return problem, strategy.run(problem, Budget(max_evals=max_evals), np.random.default_rng(0))

    def test_a_rare_class_does_not_empty_a_split(self):
        """One singleton class used to cut the folds to 3, leaving test with none."""
        vectors = np.random.default_rng(0).integers(1, 9, (60, 3)).astype(float)
        vectors[:, 2] = 0
        vectors[0, 2] = 1
        problem, out = self._run(make_dataset(vectors), max_evals=1)
        shares = problem.count_matrix(out.assignment)[:, -1] / problem.vectors[:, -1].sum()
        np.testing.assert_allclose(shares, problem.ratios, atol=0.05)

    def test_trying_several_fold_counts_is_no_worse_than_any_one(self):
        data = make_dataset(np.random.default_rng(1).integers(0, 30, (80, 6)))
        _, swept = self._run(data)
        assert swept.n_evals > 1
        for n_folds in (7, 13, 20):
            assert swept.cost <= self._run(data, n_folds=n_folds)[1].cost

    def test_tune_false_evaluates_once_and_can_lose_to_tuned(self):
        """tune=False runs only the best-ratio-fit fold count; tune=True can beat it."""
        data = make_dataset(np.random.default_rng(1).integers(0, 30, (80, 6)))
        _, tuned = self._run(data)
        _, untuned = self._run(data, tune=False)
        _, exact_fit = self._run(data, n_folds=20)

        assert untuned.n_evals == 1
        assert tuned.n_evals > 1
        assert tuned.cost < untuned.cost
        np.testing.assert_array_equal(untuned.assignment, exact_fit.assignment)
        assert untuned.cost == pytest.approx(exact_fit.cost)

    def test_tune_false_honours_explicit_n_folds(self):
        data = make_dataset(np.random.default_rng(1).integers(0, 30, (80, 6)))
        _, untuned = self._run(data, n_folds=7, tune=False)
        _, tuned = self._run(data, n_folds=7, tune=True)

        assert untuned.n_evals == 1
        np.testing.assert_array_equal(untuned.assignment, tuned.assignment)
        assert untuned.cost == pytest.approx(tuned.cost)

    @pytest.mark.parametrize("n_folds", [None, 3])
    def test_a_ratio_too_small_for_the_folds_still_fills_every_split(self, n_folds):
        data = make_dataset([[4, 4]] * 8)
        _, out = self._run(data, (0.9, 0.05, 0.05), n_folds=n_folds)
        assert np.bincount(out.assignment, minlength=3).all()

    def test_groups_without_class_mass_are_still_placed(self):
        data = make_dataset(
            [[6, 3], [0, 0], [5, 4], [0, 0], [7, 2], [4, 4], [3, 6]],
            sizes=[9, 2, 9, 3, 9, 8, 9],
        )
        _, out = self._run(data)
        assert out.assignment.shape == (7,)
        assert set(out.assignment) == {0, 1, 2}

    def test_downscaling_keeps_every_group(self):
        from splitkit.strategies.sgkf import _item_table

        vectors = np.vstack([np.full((10, 2), 1e6), [[1.0, 0.0]]])
        _, groups = _item_table(vectors)
        assert set(groups) == set(range(11))


class TestLargestRemainder:
    def test_apportions_exactly(self):
        from splitkit.strategies.sgkf import largest_remainder

        for ratios in ([0.7, 0.15, 0.15], [0.5, 0.5], [0.34, 0.33, 0.33]):
            for total in (2, 3, 7, 20):
                got = largest_remainder(np.asarray(ratios), total)
                assert sum(got) == total
                assert all(v >= 0 for v in got)

    def test_never_starves_a_split(self):
        """The previous rounding loop could leave a split with zero folds."""
        from splitkit.strategies.sgkf import largest_remainder

        got = largest_remainder(np.asarray([0.8, 0.1, 0.1]), 10)
        assert sum(got) == 10
        assert all(v >= 1 for v in got)

    def test_matches_proportions(self):
        from splitkit.strategies.sgkf import largest_remainder

        got = largest_remainder(np.asarray([0.7, 0.15, 0.15]), 20)
        assert got == [14, 3, 3]


class TestRegistryValidation:
    def test_rejects_unnamed_strategy(self):
        class Unnamed(Strategy):
            def run(self, problem, budget, rng, warm_start=None):  # pragma: no cover
                raise NotImplementedError

        with pytest.raises(ValueError, match="non-empty"):
            register_strategy(Unnamed)


class TestRowCosts:
    def test_sums_to_total(self, tiny_problem, rng):
        for _ in range(20):
            a = tiny_problem.random_assignment(rng)
            counts = tiny_problem.count_matrix(a)
            assert tiny_problem.row_costs(counts).sum() == pytest.approx(
                tiny_problem.evaluate(a), rel=1e-12
            )

    def test_shape_is_per_split(self, tiny_problem, rng):
        counts = tiny_problem.count_matrix(tiny_problem.random_assignment(rng))
        assert tiny_problem.row_costs(counts).shape == (tiny_problem.n_splits,)


class TestElapsedSince:
    def test_returns_positive_duration(self):
        import time

        t0 = time.perf_counter()
        assert elapsed_since(t0) >= 0.0


class TestResolveMaxEvals:
    def test_explicit_evals_win(self):
        from splitkit.strategies.base import resolve_max_evals

        assert resolve_max_evals(Budget(max_evals=123)) == 123

    def test_time_only_is_effectively_unbounded(self):
        """A fast machine must not stop early with time left on the clock."""
        from splitkit.strategies.base import DEFAULT_MAX_EVALS, resolve_max_evals

        assert resolve_max_evals(Budget(time_limit=1.0)) > DEFAULT_MAX_EVALS

    def test_falls_back_to_the_default(self):
        from splitkit.strategies.base import DEFAULT_MAX_EVALS, resolve_max_evals

        assert resolve_max_evals(Budget()) == DEFAULT_MAX_EVALS


class TestAnnealingScheduleValidation:
    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"cooling_rate": "fast"}, "or 'auto'"),
            ({"anneal_cycles": 0}, "anneal_cycles"),
            ({"anneal_cycles": -1}, "anneal_cycles"),
        ],
    )
    def test_rejects_bad_schedule(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            get_strategy("annealing", **kwargs)

    def test_auto_rate_shrinks_with_budget(self):
        """A smaller budget must cool faster, or it never leaves exploration."""
        sa = get_strategy("annealing")
        assert sa._resolve_cooling_rate(2_000) < sa._resolve_cooling_rate(300_000)

    def test_explicit_rate_is_used_verbatim(self):
        sa = get_strategy("annealing", cooling_rate=0.9999)
        assert sa._resolve_cooling_rate(2_000) == 0.9999
