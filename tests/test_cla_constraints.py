"""Tests for general equality and inequality constraints, and for problems without equality rows."""

import itertools

import numpy as np
import pytest
from scipy.optimize import minimize

from cvxcla import CLA
from cvxcla.types import TurningPoint


class TestGeneralEqualityConstraints:
    """General ``A w = b``: leverage, dollar-neutral, weighted, and multi-row.

    The turning-point KKT solve is general in ``A``; these tests exercise the
    general first vertex (the greedy fill for an all-ones row, the HiGHS LP for a
    weighted or multi-row ``A``), the ``A w = b`` validation in ``_append``, and
    the general feasibility projection.
    """

    @staticmethod
    def _problem(n, seed):
        """Return a random mean vector and a positive-definite covariance."""
        rng = np.random.default_rng(seed)
        lm = rng.standard_normal((n, n))
        return rng.standard_normal(n), lm @ lm.T + 0.1 * np.eye(n)

    def _assert_feasible_monotone(self, cla, a, b, lower, upper):
        """Assert every turning point is box/equality feasible and lambda decreases."""
        weights = np.array([tp.weights for tp in cla.turning_points])
        lambdas = np.array([tp.lamb for tp in cla.turning_points])
        assert np.all(weights >= lower - cla.tol)
        assert np.all(weights <= upper + cla.tol)
        assert np.allclose(weights @ a.T, b, atol=1e-6)
        assert np.all(np.diff(lambdas) <= cla.tol)

    def _assert_optimal(self, cla, mean, cov, a, b, lower, upper):
        """At sampled interior lambdas, the CLA point is no worse than a QP solve."""
        tps = cla.turning_points
        lambdas = [tp.lamb for tp in tps]
        weights = np.array([tp.weights for tp in tps])
        x0 = tps[0].weights  # the max-return vertex is feasible
        for frac in (0.3, 0.6, 0.85):
            i = int(frac * (len(tps) - 1))
            lam = lambdas[i]
            if not np.isfinite(lam) or lam <= 0:
                continue
            res = minimize(
                lambda w, lam=lam: 0.5 * w @ cov @ w - lam * mean @ w,
                x0=x0,
                jac=lambda w, lam=lam: cov @ w - lam * mean,
                method="SLSQP",
                bounds=list(zip(lower, upper, strict=True)),
                constraints=[{"type": "eq", "fun": lambda w: a @ w - b, "jac": lambda w: a}],
                options={"ftol": 1e-12, "maxiter": 500},
            )

            def obj(w, lam=lam):
                return 0.5 * w @ cov @ w - lam * mean @ w

            assert obj(weights[i]) <= obj(res.x) + 1e-5

    def test_leverage_all_ones_total_two(self):
        """All-ones row with b != 1 (leveraged total) traces via the greedy."""
        n = 12
        mean, cov = self._problem(n, 0)
        lower, upper = np.zeros(n), np.full(n, 0.5)
        a, b = np.ones((1, n)), np.array([2.0])
        cla = CLA(mean=mean, covariance=cov, lower_bounds=lower, upper_bounds=upper, a=a, b=b)
        self._assert_feasible_monotone(cla, a, b, lower, upper)
        self._assert_optimal(cla, mean, cov, a, b, lower, upper)

    def test_dollar_neutral_long_short(self):
        """All-ones row with b = 0 and short positions (negative lower bounds)."""
        n = 12
        mean, cov = self._problem(n, 1)
        lower, upper = np.full(n, -0.3), np.full(n, 0.3)
        a, b = np.ones((1, n)), np.array([0.0])
        cla = CLA(mean=mean, covariance=cov, lower_bounds=lower, upper_bounds=upper, a=a, b=b)
        self._assert_feasible_monotone(cla, a, b, lower, upper)
        self._assert_optimal(cla, mean, cov, a, b, lower, upper)

    def test_weighted_single_equality(self):
        """A single non-all-ones equality row uses the HiGHS LP first vertex."""
        n = 12
        mean, cov = self._problem(n, 2)
        lower, upper = np.zeros(n), np.ones(n)
        a = np.random.default_rng(99).uniform(0.5, 2.0, (1, n))
        b = np.array([1.0])
        cla = CLA(mean=mean, covariance=cov, lower_bounds=lower, upper_bounds=upper, a=a, b=b)
        self._assert_feasible_monotone(cla, a, b, lower, upper)
        self._assert_optimal(cla, mean, cov, a, b, lower, upper)

    def test_budget_plus_sector_neutral(self):
        """Two equality rows: a budget plus a sector-exposure target."""
        n = 12
        mean, cov = self._problem(n, 3)
        lower, upper = np.zeros(n), np.ones(n)
        a = np.vstack([np.ones(n), np.r_[np.ones(n // 2), np.zeros(n - n // 2)]])
        b = np.array([1.0, 0.5])
        cla = CLA(mean=mean, covariance=cov, lower_bounds=lower, upper_bounds=upper, a=a, b=b)
        self._assert_feasible_monotone(cla, a, b, lower, upper)
        self._assert_optimal(cla, mean, cov, a, b, lower, upper)

    def test_budget_plus_factor_neutral(self):
        """Three equality rows: a budget plus two factor-neutrality constraints."""
        n = 14
        mean, cov = self._problem(n, 4)
        lower, upper = np.full(n, -0.5), np.full(n, 0.5)
        a = np.vstack([np.ones(n), np.random.default_rng(7).standard_normal((2, n))])
        b = np.array([1.0, 0.0, 0.0])
        cla = CLA(mean=mean, covariance=cov, lower_bounds=lower, upper_bounds=upper, a=a, b=b)
        self._assert_feasible_monotone(cla, a, b, lower, upper)
        self._assert_optimal(cla, mean, cov, a, b, lower, upper)

    def test_infeasible_general_constraint_raises(self):
        """An unsatisfiable equality system is reported, not silently mis-solved."""
        n = 5
        mean, cov = self._problem(n, 5)
        # sum(w) = 10 is infeasible under 0 <= w <= 1 (max achievable is 5)
        with pytest.raises(ValueError, match="maximum-return vertex"):
            CLA(
                mean=mean,
                covariance=cov,
                lower_bounds=np.zeros(n),
                upper_bounds=np.ones(n),
                a=np.vstack([np.ones(n), np.eye(n)[0]]),
                b=np.array([10.0, 0.5]),
            )

    def test_degenerate_general_a_first_vertex_traced(self):
        """A degenerate general-A max-return vertex is resolved by the LP duals.

        With a = [budget; e_0] (so w_0 is pinned by the second row) and caps of 0.4,
        the maximum-return vertex has a basic asset on a box bound, so the strictly
        interior assets do not span the two equalities. Freeing the degenerate basic
        asset restores the rank, and the frontier is feasible and optimal.
        """
        n = 8
        mean, cov = self._problem(n, 6)
        a = np.vstack([np.ones(n), np.eye(n)[0]])
        b = np.array([1.0, 0.2])
        lower, upper = np.zeros(n), np.full(n, 0.4)
        cla = CLA(mean=mean, covariance=cov, lower_bounds=lower, upper_bounds=upper, a=a, b=b)
        self._assert_feasible_monotone(cla, a, b, lower, upper)
        self._assert_optimal(cla, mean, cov, a, b, lower, upper)


class TestInequalityConstraints:
    """General inequalities ``G w <= h`` (e.g. group- or sector-exposure caps).

    An active inequality row enters the reduced KKT solve as an extra equality
    row (the bordered system), and the events are the row analogue of the box
    events: an inactive row's slack reaching zero activates it, an active row's
    multiplier reaching zero releases it. These tests cover the activate and
    release transitions, exactness against a reference QP solver (with the
    inequality), multi-row caps, ``>=`` via negation, validation, and that the
    equality-only problem is recovered exactly when no inequality is supplied.
    """

    @staticmethod
    def _problem(n, seed):
        """Return a random mean vector and a positive-definite covariance."""
        rng = np.random.default_rng(seed)
        lm = rng.standard_normal((n, n))
        return rng.standard_normal(n), lm @ lm.T + 0.1 * np.eye(n)

    @staticmethod
    def _group_cap(n, cap):
        """A single inequality row capping the first half of the assets at ``cap``."""
        g = np.zeros((1, n))
        g[0, : n // 2] = 1.0
        return g, np.array([cap])

    def _assert_feasible_monotone(self, cla, a, b, g, h, lower, upper):
        """Every turning point is box/equality/inequality feasible; lambda decreases."""
        weights = np.array([tp.weights for tp in cla.turning_points])
        lambdas = np.array([tp.lamb for tp in cla.turning_points])
        assert np.all(weights >= lower - cla.tol)
        assert np.all(weights <= upper + cla.tol)
        assert np.allclose(weights @ a.T, b, atol=1e-6)
        assert np.all(weights @ g.T <= h + cla.tol)
        assert np.all(np.diff(lambdas) <= cla.tol)

    def _assert_optimal(self, cla, mean, cov, a, b, g, h, lower, upper):
        """At sampled interior lambdas, the CLA point is no worse than a QP solve."""
        tps = cla.turning_points
        lambdas = [tp.lamb for tp in tps]
        weights = np.array([tp.weights for tp in tps])
        x0 = tps[0].weights  # the max-return vertex is feasible
        for frac in (0.2, 0.4, 0.6, 0.8):
            i = int(frac * (len(tps) - 1))
            lam = lambdas[i]
            if not np.isfinite(lam) or lam <= 0:
                continue
            res = minimize(
                lambda w, lam=lam: 0.5 * w @ cov @ w - lam * mean @ w,
                x0=x0,
                jac=lambda w, lam=lam: cov @ w - lam * mean,
                method="SLSQP",
                bounds=list(zip(lower, upper, strict=True)),
                constraints=[
                    {"type": "eq", "fun": lambda w: a @ w - b, "jac": lambda w: a},
                    {"type": "ineq", "fun": lambda w: h - g @ w, "jac": lambda w: -g},
                ],
                options={"ftol": 1e-12, "maxiter": 1000},
            )

            def obj(w, lam=lam):
                return 0.5 * w @ cov @ w - lam * mean @ w

            assert obj(weights[i]) <= obj(res.x) + 1e-5

    def test_cap_binds_throughout(self):
        """A tight group cap that binds along the whole frontier (active every step)."""
        n = 10
        mean, cov = self._problem(n, 1)
        lower, upper = np.zeros(n), np.full(n, 0.34)
        g, h = self._group_cap(n, 0.5)
        cla = CLA(
            mean=mean, covariance=cov, lower_bounds=lower, upper_bounds=upper, a=np.ones((1, n)), b=np.ones(1), g=g, h=h
        )
        self._assert_feasible_monotone(cla, np.ones((1, n)), np.ones(1), g, h, lower, upper)
        self._assert_optimal(cla, mean, cov, np.ones((1, n)), np.ones(1), g, h, lower, upper)
        assert all(tp.active_ineq[0] for tp in cla.turning_points)

    def test_enter_event(self):
        """A cap that starts inactive at the max-return vertex and activates mid-trace."""
        n = 10
        mean, cov = self._problem(n, 3)
        lower, upper = np.zeros(n), np.full(n, 0.34)
        g, h = self._group_cap(n, 0.5)
        a, b = np.ones((1, n)), np.ones(1)
        cla = CLA(mean=mean, covariance=cov, lower_bounds=lower, upper_bounds=upper, a=a, b=b, g=g, h=h)
        self._assert_feasible_monotone(cla, a, b, g, h, lower, upper)
        self._assert_optimal(cla, mean, cov, a, b, g, h, lower, upper)
        active = [bool(tp.active_ineq[0]) for tp in cla.turning_points]
        assert not active[0]  # inactive at the max-return vertex
        assert any(active)  # an enter event activates it later
        # the cap is tight exactly where it is recorded active
        for tp in cla.turning_points:
            if tp.active_ineq[0]:
                assert np.isclose(g @ tp.weights, h, atol=1e-6)

    def test_release_event(self):
        """A cap that starts active at the max-return vertex and releases mid-trace."""
        n = 8
        mean, cov = self._problem(n, 0)
        lower, upper = np.zeros(n), np.ones(n)
        g = np.zeros((1, n))
        g[0, :4] = 1.0
        h = np.array([0.7])
        a, b = np.ones((1, n)), np.ones(1)
        cla = CLA(mean=mean, covariance=cov, lower_bounds=lower, upper_bounds=upper, a=a, b=b, g=g, h=h)
        self._assert_feasible_monotone(cla, a, b, g, h, lower, upper)
        self._assert_optimal(cla, mean, cov, a, b, g, h, lower, upper)
        active = [bool(tp.active_ineq[0]) for tp in cla.turning_points]
        assert active[0]  # active at the max-return vertex
        assert not active[-1]  # a release event frees it before the end

    def test_redundant_row_never_binds(self):
        """A loose cap that is never tight leaves the frontier identical to no cap."""
        n = 10
        mean, cov = self._problem(n, 2)
        lower, upper = np.zeros(n), np.full(n, 0.34)
        a, b = np.ones((1, n)), np.ones(1)
        # The first half can sum to at most the budget (1); a cap of 1.5 never binds.
        g, h = self._group_cap(n, 1.5)
        with_cap = CLA(mean=mean, covariance=cov, lower_bounds=lower, upper_bounds=upper, a=a, b=b, g=g, h=h)
        without = CLA(mean=mean, covariance=cov, lower_bounds=lower, upper_bounds=upper, a=a, b=b)
        assert not any(tp.active_ineq[0] for tp in with_cap.turning_points)
        w_cap = np.array([tp.weights for tp in with_cap.turning_points])
        w_no = np.array([tp.weights for tp in without.turning_points])
        assert w_cap.shape == w_no.shape
        np.testing.assert_allclose(w_cap, w_no, atol=1e-9)

    def test_multi_row_caps(self):
        """Two simultaneous group caps (first half and second half)."""
        n = 10
        mean, cov = self._problem(n, 5)
        lower, upper = np.zeros(n), np.full(n, 0.34)
        a, b = np.ones((1, n)), np.ones(1)
        g = np.zeros((2, n))
        g[0, : n // 2] = 1.0
        g[1, n // 2 :] = 1.0
        h = np.array([0.6, 0.6])
        cla = CLA(mean=mean, covariance=cov, lower_bounds=lower, upper_bounds=upper, a=a, b=b, g=g, h=h)
        self._assert_feasible_monotone(cla, a, b, g, h, lower, upper)
        self._assert_optimal(cla, mean, cov, a, b, g, h, lower, upper)

    def test_ge_constraint_via_negation(self):
        """A ``>=`` floor is expressed by negating both sides into ``G w <= h``."""
        n = 10
        mean, cov = self._problem(n, 7)
        lower, upper = np.zeros(n), np.full(n, 0.34)
        a, b = np.ones((1, n)), np.ones(1)
        # require the first half to hold at least 0.5: -sum(first half) <= -0.5
        g = np.zeros((1, n))
        g[0, : n // 2] = -1.0
        h = np.array([-0.5])
        cla = CLA(mean=mean, covariance=cov, lower_bounds=lower, upper_bounds=upper, a=a, b=b, g=g, h=h)
        self._assert_feasible_monotone(cla, a, b, g, h, lower, upper)
        self._assert_optimal(cla, mean, cov, a, b, g, h, lower, upper)
        # the floor is met everywhere
        for tp in cla.turning_points:
            assert tp.weights[: n // 2].sum() >= 0.5 - cla.tol

    def test_no_inequality_recovers_equality_problem(self):
        """``g=None`` (the default) reproduces the equality-only frontier exactly."""
        n = 8
        mean, cov = self._problem(n, 9)
        lower, upper = np.zeros(n), np.ones(n)
        a, b = np.ones((1, n)), np.ones(1)
        explicit_none = CLA(mean=mean, covariance=cov, lower_bounds=lower, upper_bounds=upper, a=a, b=b, g=None, h=None)
        default = CLA(mean=mean, covariance=cov, lower_bounds=lower, upper_bounds=upper, a=a, b=b)
        w1 = np.array([tp.weights for tp in explicit_none.turning_points])
        w2 = np.array([tp.weights for tp in default.turning_points])
        assert w1.shape == w2.shape
        np.testing.assert_array_equal(w1, w2)
        assert all(tp.active_ineq.shape == (0,) for tp in default.turning_points)

    def test_g_column_mismatch_raises(self):
        """An inequality matrix with the wrong number of columns is rejected."""
        n = 5
        mean, cov = self._problem(n, 0)
        with pytest.raises(ValueError, match="g must have 5 columns"):
            CLA(
                mean=mean,
                covariance=cov,
                lower_bounds=np.zeros(n),
                upper_bounds=np.ones(n),
                a=np.ones((1, n)),
                b=np.ones(1),
                g=np.ones((1, n + 1)),
                h=np.ones(1),
            )

    def test_h_length_mismatch_raises(self):
        """An inequality right-hand side whose length disagrees with ``g`` is rejected."""
        n = 5
        mean, cov = self._problem(n, 0)
        with pytest.raises(ValueError, match="h must have 2 entries"):
            CLA(
                mean=mean,
                covariance=cov,
                lower_bounds=np.zeros(n),
                upper_bounds=np.ones(n),
                a=np.ones((1, n)),
                b=np.ones(1),
                g=np.ones((2, n)),
                h=np.ones(3),
            )

    def test_append_rejects_inequality_violation(self):
        """``_append`` rejects a turning point that violates ``G w <= h``."""
        n = 4
        mean, cov = self._problem(n, 0)
        g = np.zeros((1, n))
        g[0, :2] = 1.0
        cla = CLA(
            mean=mean,
            covariance=cov,
            lower_bounds=np.zeros(n),
            upper_bounds=np.full(n, 0.4),
            a=np.ones((1, n)),
            b=np.ones(1),
            g=g,
            h=np.array([0.5]),
        )
        # a budget-feasible point whose first two weights breach the 0.5 cap
        bad = TurningPoint(weights=np.array([0.4, 0.4, 0.1, 0.1]), free=np.ones(n, dtype=bool))
        with pytest.raises(ValueError, match="inequality constraint G w <= h"):
            cla._append(bad, tol=0.0)

    def test_degenerate_inequality_first_vertex_traced(self):
        """A max-return vertex with every weight on a bound is resolved, not declined.

        With a loose box and a single best asset that the cap does not touch, the
        max-return LP puts the whole budget on that one asset: no weight is
        strictly interior. The asset is a degenerate basic variable of the LP (zero
        reduced cost), so it is freed, as the greedy fill frees its last asset, and
        the trace proceeds; every turning point is feasible and optimal.
        """
        n = 8
        # asset n-1 has the strictly highest return and lies in the uncapped
        # second half, so the LP loads the entire budget onto it.
        mean = np.arange(n, dtype=float)
        _, cov = self._problem(n, 6)
        g, h = self._group_cap(n, 0.5)
        lower, upper, a, b = np.zeros(n), np.ones(n), np.ones((1, n)), np.ones(1)
        cla = CLA(mean=mean, covariance=cov, lower_bounds=lower, upper_bounds=upper, a=a, b=b, g=g, h=h)
        self._assert_feasible_monotone(cla, a, b, g, h, lower, upper)
        self._assert_optimal(cla, mean, cov, a, b, g, h, lower, upper)

    def test_overdetermined_first_vertex_traced(self):
        """Pairwise caps that over-determine the vertex are resolved from the optimal duals.

        Five cyclic caps ``w_i + w_{i+1} <= 0.5`` are tight at the maximum-return
        vertex together with the budget: more tight rows than the interior assets
        can span. Used to be declined (issue #918); at a vertex of the optimal dual
        set the rows with a zero multiplier stay inactive and the remaining ones are
        spanned by freeing zero-reduced-cost assets, so the trace proceeds and every
        turning point is feasible and optimal.
        """
        n = 5
        g = np.array([np.isin(np.arange(n), [i, (i + 1) % n]).astype(float) for i in range(n)])
        h = np.full(n, 0.5)
        mean, cov = np.linspace(1.0, 0.5, n), np.eye(n) + 0.1
        lower, upper, a, b = np.zeros(n), np.ones(n), np.ones((1, n)), np.ones(1)
        cla = CLA(mean=mean, covariance=cov, lower_bounds=lower, upper_bounds=upper, a=a, b=b, g=g, h=h)
        self._assert_feasible_monotone(cla, a, b, g, h, lower, upper)
        self._assert_optimal(cla, mean, cov, a, b, g, h, lower, upper)


class TestNoEqualityRows:
    """Box-only problems, ``a`` with zero rows (https://github.com/cvxgrp/cvxcla/issues/936)."""

    n = 4
    mean = np.arange(1.0, n + 1)
    covariance = np.eye(n) + 0.1

    @pytest.fixture
    def cla(self):
        """The issue's repro: box bounds and no equality constraint."""
        return CLA(
            mean=self.mean,
            covariance=self.covariance,
            lower_bounds=np.zeros(self.n),
            upper_bounds=np.ones(self.n),
            a=np.zeros((0, self.n)),
            b=np.zeros(0),
        )

    def test_traces_to_lambda_zero(self, cla):
        """The maximum-return vertex has no free asset, and the trace still reaches lambda = 0."""
        first, last = cla.turning_points[0], cla.turning_points[-1]
        assert first.lamb == np.inf
        assert not first.free.any()
        np.testing.assert_array_equal(first.weights, np.ones(self.n))
        assert last.lamb == 0.0
        np.testing.assert_allclose(last.weights, 0.0, atol=1e-12)
        lambdas = np.array([tp.lamb for tp in cla.turning_points])
        assert np.all(np.diff(lambdas) < 0)

    def test_matches_interior_point_at_segment_midpoints(self, cla):
        """Interpolated turning points agree with an interior-point QP solve at each midpoint."""
        from scipy.optimize import Bounds

        tps = cla.turning_points[1:]  # the segment above the first event is unbounded in lambda
        assert len(tps) >= 3
        for t0, t1 in itertools.pairwise(tps):
            lam, expected = (t0.lamb + t1.lamb) / 2, (t0.weights + t1.weights) / 2
            result = minimize(
                lambda w, lam=lam: 0.5 * w @ self.covariance @ w - lam * self.mean @ w,
                np.full(self.n, 0.5),
                jac=lambda w, lam=lam: self.covariance @ w - lam * self.mean,
                hess=lambda w: self.covariance,
                method="trust-constr",
                bounds=Bounds(0.0, 1.0),
                options={"gtol": 1e-12, "xtol": 1e-14},
            )
            np.testing.assert_allclose(result.x, expected, atol=1e-5)
