"""Tests for degenerate and ill-conditioned problems the CLA must trace."""

import numpy as np
import pytest
from _cla_helpers import kkt_midpoints
from scipy.optimize import minimize

from cvxcla import CLA, FactorCovariance, Lasso


class TestDegenerateProblems:
    """Regression tests for degenerate problems (https://github.com/cvxgrp/cvxcla/issues/648).

    Each case below raised ValueError ("Weights below lower bounds") before the
    event logic learned to (a) classify bounds with the configurable tol,
    (b) discard spurious event ratios above the current lambda, (c) keep
    slow bound crossings whose slope falls below the old tol filter, and
    (d) tolerate float error in the fully-invested check of init_algo.
    """

    def test_roundoff_final_event_ends_the_trace(self):
        """A last event at lambda ~ 1e-16 is lambda = 0, not a degeneracy (issue #940).

        Splitting coefficients into long and short legs makes the covariance
        singular, but a leg and its twin are never free together for lambda > 0;
        their gradients vanish together only at lambda = 0, which rounding moves to
        a tiny positive value.
        """
        rng = np.random.default_rng(0)
        x = rng.standard_normal((60, 5))
        s = np.hstack([np.eye(5), -np.eye(5)])
        k = 10
        a = rng.standard_normal((1, 5)) @ s
        cla = CLA(
            mean=-np.ones(k),
            covariance=s.T @ (x.T @ x) @ s,
            lower_bounds=np.zeros(k),
            upper_bounds=np.full(k, np.inf),
            a=a,
            b=np.ones(1),
        )
        lambdas = np.array([tp.lamb for tp in cla.turning_points])
        assert lambdas[-1] == 0.0
        assert np.all(np.diff(lambdas) < 0)
        assert np.allclose(a @ cla.turning_points[-1].weights, 1.0)

    def test_degenerate_start_under_a_homogeneous_row(self):
        """A LASSO in penalty form under sum(beta) = 0 traces the LASSO path (issue #953).

        The maximum-return vertex is w = 0 and every leg ties in the returns, so which
        legs start the path depends on q alone. The resolution used to pick one from the
        returns and trace a short path that is not the LASSO path, and then to decline;
        the start on the face of tied legs gives the path of the leverage route.
        """
        rng = np.random.default_rng(7)
        n, p = 60, 5
        raw = np.exp(rng.standard_normal((n, p)) + np.linspace(0, 2, p))
        z = np.log(raw / raw.sum(axis=1, keepdims=True))
        y = z @ np.array([1.2, 0.0, 0.0, -0.8, 0.0]) + 0.3 * rng.standard_normal(n)
        z -= z.mean(axis=0)
        y -= y.mean()
        s = np.hstack([np.eye(p), -np.eye(p)])
        cla = CLA(
            mean=-np.ones(2 * p),
            covariance=s.T @ (z.T @ z) @ s,
            q=s.T @ (z.T @ y),
            lower_bounds=np.zeros(2 * p),
            upper_bounds=np.full(2 * p, np.inf),
            a=np.ones((1, p)) @ s,
            b=np.zeros(1),
        )
        knots = [(tp.lamb, s @ tp.weights) for tp in cla.turning_points if np.isfinite(tp.lamb)]
        reference = Lasso(z, y, a=np.ones((1, p))).path
        assert len(knots) == len(reference)
        for (lam, beta), bp in zip(knots, reference, strict=True):
            assert lam == pytest.approx(bp.lam, rel=1e-9, abs=1e-12)
            np.testing.assert_allclose(beta, bp.beta, atol=1e-10)

    def test_held_bound_with_degenerate_multipliers_is_accepted(self):
        """A wrongly signed multiplier is not a decline when other multipliers certify the point.

        Tied returns at a capped vertex: the free asset sits on its cap, so the
        multipliers the partition implies are not unique and one of them has the
        wrong sign, yet the point is optimal (the asset cannot leave its bound without
        pushing the free asset through its cap). The trace must go on, and it matches
        the QP along the path.
        """
        rng = np.random.default_rng(305)
        n = int(rng.integers(2, 26))
        rng.integers(2)
        mean = np.round(rng.standard_normal(n), 1)
        l_matrix = rng.standard_normal((n, n))
        covariance = l_matrix @ l_matrix.T + 0.1 * np.eye(n)
        cla = CLA(
            mean=mean,
            covariance=covariance,
            lower_bounds=np.zeros(n),
            upper_bounds=np.full(n, 0.2),
            a=np.ones((1, n)),
            b=np.ones(1),
        )
        self._assert_valid_frontier(cla, 0.2)
        assert cla.turning_points[-1].lamb == 0.0

    def test_ill_conditioned_frontier_is_not_truncated(self):
        """The roundoff floor of issue #940 must not swallow genuine small-lambda events.

        With a diagonal covariance whose spectrum spans 1e12, the assets enter one by
        one, the last ones at lambda ~1e-13 of the first event. A floor taken at ``tol``
        scale (1e-10) ended this trace after 5 of its 59 turning points.
        """
        n = 60
        rng = np.random.default_rng(6)
        cla = CLA(
            mean=rng.uniform(0.0, 1.0, n),
            covariance=np.diag(np.geomspace(1.0, 1e-12, n)),
            lower_bounds=np.zeros(n),
            upper_bounds=np.ones(n),
            a=np.ones((1, n)),
            b=np.ones(1),
        )
        lambdas = np.array([tp.lamb for tp in cla.turning_points])
        assert len(cla) >= n - 5
        assert lambdas[-1] == 0.0
        assert np.all(np.diff(lambdas) <= cla.tol)

    def test_roundoff_events_at_zero_with_more_predictors_than_observations(self):
        """A p > n LASSO traces to lambda = 0 (issue #957).

        At lambda = 0 the fit interpolates y, so every gradient vanishes and every
        blocked leg's event root rounds to either side of zero (here up to ~4e-14 of the
        first event, above the lambda floor). One of them used to fire, growing the free
        set past the rank of the covariance (40), and the trace raised.
        """
        rng = np.random.default_rng(7)
        n, p = 40, 100
        x = rng.standard_normal((n, p))
        beta = np.zeros(p)
        beta[:8] = rng.choice([-1, 1], 8) * rng.uniform(1, 3, 8)
        y = x @ beta + 0.5 * rng.standard_normal(n)
        s = np.hstack([np.eye(p), -np.eye(p)])
        cla = CLA(
            mean=-np.ones(2 * p),
            covariance=s.T @ (x.T @ x) @ s,
            lower_bounds=np.zeros(2 * p),
            upper_bounds=np.full(2 * p, np.inf),
            a=np.zeros((0, 2 * p)),
            b=np.zeros(0),
            q=s.T @ (x.T @ y),
        )
        lambdas = np.array([tp.lamb for tp in cla.turning_points])
        assert len(cla) == 54
        assert lambdas[-1] == 0.0
        assert np.all(np.diff(lambdas) < 0)
        assert int(np.count_nonzero(cla.turning_points[-1].free)) <= n

    def _assert_valid_frontier(self, cla, upper_bound):
        """Check lambda monotonicity (within tol) and bounds on all turning points."""
        lambdas = np.array([tp.lamb for tp in cla.turning_points])
        assert np.all(np.diff(lambdas) <= cla.tol)
        weights = np.array([tp.weights for tp in cla.turning_points])
        assert np.all(weights >= -cla.tol)
        assert np.all(weights <= upper_bound + cla.tol)

    @pytest.mark.parametrize("n", [20, 50, 100])
    def test_tied_mean_blocks_with_capped_weights(self, n):
        """Blocks of identical means with capped upper bounds produce tied events.

        Spurious ratios above the current lambda used to win the argmax and
        push weights far outside their bounds. The top block is untied: a tie there
        makes the maximum-return vertex degenerate, which is declined (issue #953);
        the lower blocks still tie along the path.
        """
        rng = np.random.default_rng(0)
        _ = rng.standard_normal((10, 10))  # keep historical draw order of the report
        _ = rng.standard_normal((6, 6))
        _ = rng.standard_normal(6)
        l_matrix = rng.standard_normal((n, n))
        covariance = l_matrix @ l_matrix.T + 0.1 * np.eye(n)
        mean = np.repeat(rng.standard_normal(n // 5), 5)
        top = np.flatnonzero(mean == mean.max())
        mean[top] += 1e-3 * np.arange(top.size)

        cla = CLA(
            mean=mean,
            covariance=covariance,
            lower_bounds=np.zeros(n),
            upper_bounds=np.full(n, 0.4),
            a=np.ones((1, n)),
            b=np.ones(1),
        )
        self._assert_valid_frontier(cla, 0.4)

    def test_slow_bound_crossing_is_not_missed(self):
        """A free weight with slope just below tol still crosses its bound.

        Over a long lambda range even a slope of ~7e-6 walks a weight out of
        bounds; the old event filter (|slope| > tol) silently dropped the
        crossing.
        """
        rng = np.random.default_rng(63)
        n = int(rng.integers(3, 40))
        l_matrix = rng.standard_normal((n, n))
        covariance = l_matrix @ l_matrix.T + 0.05 * np.eye(n)
        mean = rng.standard_normal(n)
        upper = np.full(n, float(rng.uniform(2.0 / n, 1.0)))

        cla = CLA(
            mean=mean,
            covariance=covariance,
            lower_bounds=np.zeros(n),
            upper_bounds=upper,
            a=np.ones((1, n)),
            b=np.ones(1),
        )
        self._assert_valid_frontier(cla, upper[0])

    def test_first_turning_point_full_within_float_error(self):
        """The fully-invested check of init_algo needs a float tolerance.

        When the partial fill brings the sum to 1 only up to float error, the
        next asset (weight ~0, on its bound) used to be marked free while the
        interior asset stayed blocked, breaking the first segment.
        """
        rng = np.random.default_rng(411)
        n = int(rng.integers(3, 40))
        l_matrix = rng.standard_normal((n, n))
        covariance = l_matrix @ l_matrix.T + 0.05 * np.eye(n)
        mean = rng.standard_normal(n)
        upper = np.full(n, float(rng.uniform(2.0 / n, 1.0)))

        cla = CLA(
            mean=mean,
            covariance=covariance,
            lower_bounds=np.zeros(n),
            upper_bounds=upper,
            a=np.ones((1, n)),
            b=np.ones(1),
        )
        # the first turning point must have its free asset strictly inside the bounds
        first = cla.turning_points[0]
        assert first.weights[first.free].item() > cla.tol
        self._assert_valid_frontier(cla, upper[0])

    def test_tie_heavy_equicorrelation_completes(self):
        """A large, highly tied problem traces to completion (issues #648, #708).

        Equicorrelated covariance with means tied in blocks and a tight cap forces
        many assets to their bound at once. Round-off then nudges several free
        weights a hair past the box at well-conditioned vertices. The old
        clip-then-rescale projection re-violated the cap (rescaling to restore the
        budget pushed the capped weights back over their bound) and aborted with a
        spurious "Weights above upper bounds". The capped-simplex projection
        respects box and budget together, so the trace now completes cleanly.
        """
        n, rho = 200, 0.99
        rng = np.random.default_rng(1)
        covariance = (1.0 - rho) * np.eye(n) + rho * np.ones((n, n))
        mean = np.repeat(rng.standard_normal(n // 10), 10)
        cap = 2.0 / n

        cla = CLA(
            mean=mean,
            covariance=covariance,
            lower_bounds=np.zeros(n),
            upper_bounds=np.full(n, cap),
            a=np.ones((1, n)),
            b=np.ones(1),
        )
        assert len(cla) > 2  # a real frontier, not an immediate stop
        self._assert_valid_frontier(cla, cap)

    def _assert_lambda_non_increasing(self, cla):
        """Assert lambda never steps back beyond round-off along the trace.

        ``pathtracer.select_next_event`` clamps each accepted lambda to
        ``min(current, candidate)``, so the sequence is non-increasing by
        construction up to round-off. The slack is scaled to the lambda
        magnitude because a regression to an *absolute* event window (the bug in
        ``fix/event-selection-tolerance``) reintroduces backward steps of order
        ``1e-4`` -- far above this round-off bound, well below ``cla.tol`` only
        for small lambda -- which this check is sized to catch.
        """
        lambdas = np.array([tp.lamb for tp in cla.turning_points])
        backward = np.diff(lambdas)  # negative when lambda decreases (the norm)
        slack = 1e-9 * (1.0 + np.abs(lambdas[:-1]))
        assert np.all(backward <= slack)

    @pytest.mark.parametrize("n", [800, 2000])
    def test_large_n_frontier_lambda_monotone(self, n):
        """A large frontier completes with a non-increasing lambda (issue #790).

        Pins the relative event-selection window of
        ``pathtracer.select_next_event`` at scale. Breakpoint spacing shrinks as
        ``n`` grows (relative gaps reach ~1e-6 by ``n ~ 1600``), so the former
        *absolute* tol window merged distinct events, mis-broke the tie, and let
        lambda step backward -- a silently slightly-wrong, non-monotone frontier
        with no error, emerging only for ``n`` in the high hundreds and up. The
        regime is otherwise unguarded here: the next-largest trace test is
        ``n = 200``. We assert the full trace is reached, lambda is non-increasing
        to round-off, and every turning point is feasible on the budget.

        The covariance is the ``FactorCovariance`` backend (positive definite by
        construction, so no degeneracy guard is in play): its ``O(n_F k^2)`` solve
        keeps even ``n = 2000`` well under a second, where a dense ``O(n^3)``
        per-step solve at this size would blow the per-test timeout. The event
        selection being pinned is backend-independent -- it sees only the lambda
        ratios -- so the structured backend exercises the same code path.
        """
        rng = np.random.default_rng(n)
        k = 20
        u = rng.standard_normal((n, k))
        d = rng.uniform(0.5, 1.5, n)
        delta = rng.uniform(0.5, 2.0, k)
        covariance = FactorCovariance(d=d, u=u, delta=delta)
        mean = rng.uniform(0.0, 1.0, n)

        cla = CLA(
            mean=mean,
            covariance=covariance,
            lower_bounds=np.zeros(n),
            upper_bounds=np.ones(n),
            a=np.ones((1, n)),
            b=np.ones(1),
        )

        assert len(cla) > n // 2  # a real, long frontier rather than an early stop
        self._assert_lambda_non_increasing(cla)
        weights = np.array([tp.weights for tp in cla.turning_points])
        assert np.all(weights >= -1e-9)
        assert np.all(weights <= 1.0 + 1e-9)
        assert np.max(np.abs(weights.sum(axis=1) - 1.0)) < 1e-9

    def test_exact_duplicate_assets_trace_completes(self):
        """Exact duplicate assets (perfectly coincident events) trace cleanly (issue #790).

        The strongest tie: blocks of assets share an *identical* covariance row
        and mean, so their box events coincide to the last bit and several weights
        reach the cap at exactly the same lambda. The existing tie tests only
        repeat the *mean* (distinct covariance rows) or use an equicorrelation
        matrix, so this perfectly-coincident case was unpinned. With a tight cap
        the duplicates must all be admitted at the shared breakpoint; the trace
        must complete with a non-increasing lambda and feasible weights rather
        than aborting or stepping lambda backward across the coincident events.
        """
        reps, block = 50, 5
        n = reps * block
        rng = np.random.default_rng(7)
        base_u = rng.standard_normal((reps, 8))
        u = np.repeat(base_u, block, axis=0)  # exact duplicate risk rows
        covariance = u @ u.T + 0.5 * np.eye(n)
        mean = np.repeat(rng.standard_normal(reps), block)  # and duplicate means
        cap = 2.0 / n

        cla = CLA(
            mean=mean,
            covariance=covariance,
            lower_bounds=np.zeros(n),
            upper_bounds=np.full(n, cap),
            a=np.ones((1, n)),
            b=np.ones(1),
        )

        assert len(cla) > 2
        self._assert_lambda_non_increasing(cla)
        self._assert_valid_frontier(cla, cap)


def _portfolio_problems():
    """Two long-only, fully invested problems the CLA of cvxcla 2.5.0 refused, as (mean, covariance).

    Moved from the constrained-LASSO note (Jebel-Quant/lasso, ``preprints/constrained_lasso``),
    whose checks exposed both defects; the seed and the order of the draws are the note's.
    """
    rng = np.random.default_rng(7)
    tied = np.array([0.05, 0.08, 0.08, 0.03, 0.06, 0.02, 0.07, 0.04])  # two assets share the top forecast
    loadings = rng.standard_normal((12, 3))
    return {
        "tied maximum return": (tied, np.cov(rng.standard_normal((200, len(tied))), rowvar=False)),
        "factor model, no specific risk": (0.05 * rng.standard_normal(12), 1e-3 * loadings @ loadings.T),
    }


class TestPortfoliosRefusedBefore260:
    """A tied top forecast and a low-rank covariance, each checked against an independent solver.

    2.5.0 refused both: the tie makes the starting vertex non-unique, and the factor model
    without specific risk makes the free block singular. Since 2.6.0 the first starts on the
    tied face where the quadratic term is smallest and the second is solved on the null space
    of the active constraints. Every turning point is compared with SLSQP on the same
    Markowitz problem, and every segment passes the KKT certificate.
    """

    @pytest.mark.parametrize("name", list(_portfolio_problems()))
    def test_traced_and_optimal(self, name):
        """Neither problem is refused, and no turning point is beaten by SLSQP beyond its tolerance."""
        mean, cov = _portfolio_problems()[name]
        n = len(mean)
        cla = CLA(
            mean=mean,
            covariance=cov,
            lower_bounds=np.zeros(n),
            upper_bounds=np.ones(n),
            a=np.ones((1, n)),
            b=np.ones(1),
        )
        assert np.linalg.matrix_rank(cov) == {"tied maximum return": 8, "factor model, no specific risk": 3}[name]
        assert len(cla) > 2
        assert kkt_midpoints(cla, cov) < 1e-9

        finite = [tp for tp in cla.turning_points if np.isfinite(tp.lamb)]
        scale = max(tp.lamb for tp in finite) * float(np.abs(mean).max())  # the objective's size at the start
        for tp in finite:

            def objective(w, lam=tp.lamb):
                return 0.5 * w @ cov @ w - lam * mean @ w

            def gradient(w, lam=tp.lamb):
                return cov @ w - lam * mean

            reference = minimize(
                objective,
                np.full(n, 1.0 / n),
                jac=gradient,
                method="SLSQP",
                bounds=[(0.0, 1.0)] * n,
                constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(n)}],
                options={"ftol": 1e-14, "maxiter": 1000},
            )
            assert reference.success, reference.message
            # The CLA's turning point is optimal, so the solver can match it but not beat it.
            assert (objective(tp.weights) - reference.fun) / scale < 1e-7, (tp.lamb, reference.fun)
