"""Tests for the CLA module.

This module tests the main Critical Line Algorithm implementation,
including initialization, turning point computation, and frontier generation.
"""

import numpy as np
import pytest
from _cla_helpers import kkt_midpoints

from cvxcla import CLA, CycleError, FactorCovariance


class TestCLA:
    """Tests for the CLA class."""

    @pytest.fixture
    def simple_problem(self):
        """Create a simple portfolio optimization problem."""
        n = 3
        np.random.seed(42)
        mean = np.array([0.1, 0.15, 0.2])
        # Create a positive definite covariance matrix
        l_matrix = np.random.randn(n, n)
        covariance = l_matrix @ l_matrix.T
        lower_bounds = np.zeros(n)
        upper_bounds = np.ones(n)
        a = np.ones((1, n))  # Fully invested constraint
        b = np.ones(1)
        return {
            "mean": mean,
            "covariance": covariance,
            "lower_bounds": lower_bounds,
            "upper_bounds": upper_bounds,
            "a": a,
            "b": b,
        }

    def test_iteration_cap_raises(self, simple_problem):
        """The safety cap raises if the event loop fails to terminate.

        A ``step`` that goes nowhere leaves the walk firing the same event forever. With
        the cycle check switched off (no ``state_key``) it runs into the iteration cap.
        """

        class Stuck(CLA):
            state_key = None

            def step(self, state, segment, sec, direction, lam):
                return state

        with pytest.raises(RuntimeError, match="failed to converge"):
            Stuck(**simple_problem)

    def test_repeated_state_raises_cycle_error(self, simple_problem):
        """The same stuck walk is caught as a cycle at its first repeat, long before the cap."""
        calls = []

        class Stuck(CLA):
            def step(self, state, segment, sec, direction, lam):
                calls.append(lam)
                return state

        with pytest.raises(CycleError, match="already visited"):
            Stuck(**simple_problem)
        assert len(calls) <= 3

    def test_cla_initialization(self, simple_problem):
        """Test that CLA can be initialized with valid inputs."""
        cla = CLA(**simple_problem)
        assert cla.mean.shape == (3,)
        assert cla.covariance.shape == (3, 3)
        assert len(cla.turning_points) > 0

    def test_turning_points_generated(self, simple_problem):
        """Test that multiple turning points are generated."""
        cla = CLA(**simple_problem)
        # Should have at least 2 turning points (first at lambda=inf and last at lambda=0)
        assert len(cla) >= 2
        # First turning point should have lambda = inf
        assert cla.turning_points[0].lamb == np.inf
        # Last turning point should have lambda = 0
        assert cla.turning_points[-1].lamb == 0.0

    def test_weights_sum_to_one(self, simple_problem):
        """Test that all turning point weights sum to 1."""
        cla = CLA(**simple_problem)
        for tp in cla.turning_points:
            assert np.isclose(np.sum(tp.weights), 1.0)

    def test_weights_respect_bounds(self, simple_problem):
        """Test that all weights respect lower and upper bounds."""
        cla = CLA(**simple_problem)
        for tp in cla.turning_points:
            assert np.all(tp.weights >= simple_problem["lower_bounds"] - cla.tol)
            assert np.all(tp.weights <= simple_problem["upper_bounds"] + cla.tol)

    def test_lambda_decreasing(self, simple_problem):
        """Test that lambda values are decreasing along the frontier."""
        cla = CLA(**simple_problem)
        lambdas = [tp.lamb for tp in cla.turning_points]
        # Lambda should be monotonically decreasing
        for i in range(len(lambdas) - 1):
            assert lambdas[i] >= lambdas[i + 1]

    def test_frontier_property(self, simple_problem):
        """Test that the frontier property returns a valid Frontier object."""
        cla = CLA(**simple_problem)
        frontier = cla.frontier
        assert len(frontier) == len(cla.turning_points)
        assert np.array_equal(frontier.mean, cla.mean)
        assert np.array_equal(frontier.covariance, cla.covariance)

    def test_with_tight_bounds(self):
        """Test CLA with tight bounds on weights."""
        n = 4
        mean = np.array([0.08, 0.10, 0.12, 0.15])
        # Simple diagonal covariance
        covariance = np.diag([0.04, 0.09, 0.16, 0.25])
        lower_bounds = np.array([0.1, 0.1, 0.1, 0.1])
        upper_bounds = np.array([0.4, 0.4, 0.3, 0.3])
        a = np.ones((1, n))
        b = np.ones(1)

        cla = CLA(
            mean=mean,
            covariance=covariance,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            a=a,
            b=b,
        )

        assert len(cla) > 0
        for tp in cla.turning_points:
            assert np.all(tp.weights >= lower_bounds - cla.tol)
            assert np.all(tp.weights <= upper_bounds + cla.tol)

    def test_max_sharpe_ratio(self, simple_problem):
        """Test that maximum Sharpe ratio can be computed."""
        cla = CLA(**simple_problem)
        best = cla.frontier.max_sharpe()
        max_sr, max_weights = best.sharpe_ratio(), best.weights

        assert isinstance(max_sr, float)
        assert max_weights.shape == (3,)
        assert np.isclose(np.sum(max_weights), 1.0)
        assert max_sr > 0  # Sharpe ratio should be positive with positive returns

    def test_with_different_tolerance(self, simple_problem):
        """Test CLA with different tolerance values."""
        cla1 = CLA(**simple_problem, tol=1e-5)
        cla2 = CLA(**simple_problem, tol=1e-8)

        # Both should produce valid frontiers
        assert len(cla1) > 0
        assert len(cla2) > 0

    def test_two_asset_problem(self):
        """Test CLA with a simple two-asset problem."""
        mean = np.array([0.1, 0.15])
        covariance = np.array([[0.04, 0.01], [0.01, 0.09]])
        lower_bounds = np.array([0.0, 0.0])
        upper_bounds = np.array([1.0, 1.0])
        a = np.ones((1, 2))
        b = np.ones(1)

        cla = CLA(
            mean=mean,
            covariance=covariance,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            a=a,
            b=b,
        )

        # Should generate a valid frontier
        assert len(cla) >= 2
        # First point should have all weight on higher return asset (if allowed)
        first_tp = cla.turning_points[0]
        assert first_tp.weights[1] >= first_tp.weights[0]  # Asset 1 has higher return


class TestCLAEdgeCases:
    """Test edge cases and special scenarios for CLA."""

    def test_single_asset(self):
        """Test with a single asset."""
        mean = np.array([0.1])
        covariance = np.array([[0.04]])
        lower_bounds = np.array([1.0])  # Must invest fully
        upper_bounds = np.array([1.0])
        a = np.ones((1, 1))
        b = np.ones(1)

        cla = CLA(
            mean=mean,
            covariance=covariance,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            a=a,
            b=b,
        )

        # Should have at least one turning point
        assert len(cla) >= 1
        # All weights should be 1.0
        for tp in cla.turning_points:
            assert np.isclose(tp.weights[0], 1.0)

    def test_many_assets(self):
        """Test with a larger number of assets."""
        n = 10
        np.random.seed(123)
        mean = np.random.rand(n) * 0.2
        l_matrix = np.random.randn(n, n)
        covariance = l_matrix @ l_matrix.T
        lower_bounds = np.zeros(n)
        upper_bounds = np.ones(n)
        a = np.ones((1, n))
        b = np.ones(1)

        cla = CLA(
            mean=mean,
            covariance=covariance,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            a=a,
            b=b,
        )

        assert len(cla) > 0
        # Verify all constraints are satisfied
        for tp in cla.turning_points:
            assert np.isclose(np.sum(tp.weights), 1.0)
            assert np.all(tp.weights >= -cla.tol)
            assert np.all(tp.weights <= 1.0 + cla.tol)

    def test_rank_deficient_covariance_is_traced_on_the_constraints(self):
        """A rank-deficient covariance is traced while the budget row holds its flat directions.

        Once the free set grows past the covariance rank the free block is singular,
        but the KKT system is not while the block is positive definite on the null
        space of the active rows; such segments are solved through the whole bordered
        system (issue #968). The trace used to be declined there. Every segment is
        optimal by the KKT certificate.
        """
        rng = np.random.default_rng(2)
        factors = rng.standard_normal((20, 8))
        covariance = factors @ factors.T  # rank 8 < 20 assets
        n = 20
        cla = CLA(
            mean=rng.uniform(0.0, 1.0, n),
            covariance=covariance,
            lower_bounds=np.zeros(n),
            upper_bounds=np.ones(n),
            a=np.ones((1, n)),
            b=np.ones(1),
        )
        assert cla.turning_points[-1].lamb == 0.0
        assert kkt_midpoints(cla, covariance) < 1e-9

    def test_near_degenerate_trace_completes_via_projection(self):
        """A near-degenerate but adequately-ranked trace completes cleanly (issue #686).

        This case used to abort: accumulated round-off at a degenerate vertex put
        a free weight a hair (order 1e-5) outside its box. The round-off lies in
        the covariance's near-flat directions, so the candidate is optimal but not
        exactly feasible; ``_emit`` projects it back onto the feasible box and
        restores the budget, so the trace now completes. Here the covariance is
        even full-rank and well conditioned (the violation is pure round-off, not
        rank deficiency). We assert it completes with every turning point exactly
        feasible and a non-increasing lambda.
        """
        rng = np.random.default_rng(0)
        n, t_days = 80, 30  # T < n -> near-degenerate sample covariance
        returns = rng.standard_normal((t_days, n)) * 0.01 + rng.uniform(0.0, 1e-3, n)
        sample = np.cov(returns, rowvar=False)
        intensity = 0.3  # shrink to a full-rank, well-conditioned matrix
        covariance = (1.0 - intensity) * sample + intensity * (np.trace(sample) / n) * np.eye(n)
        assert np.linalg.matrix_rank(covariance) == n
        assert np.linalg.cond(covariance) < 100.0

        cla = CLA(
            mean=returns.mean(axis=0),
            covariance=covariance,
            lower_bounds=np.zeros(n),
            upper_bounds=np.ones(n),
            a=np.ones((1, n)),
            b=np.ones(1),
        )

        assert len(cla) > 2  # it traces a real frontier rather than aborting
        for tp in cla.turning_points:
            assert np.all(tp.weights >= -1e-9)  # exactly feasible after projection
            assert np.all(tp.weights <= 1.0 + 1e-9)
            assert abs(float(tp.weights.sum()) - 1.0) < 1e-9  # budget restored

    def test_factor_covariance_resolves_degeneracy(self):
        """The FactorCovariance backend is PD by construction and traces cleanly.

        The same low-rank risk structure that breaks the dense backend is handled
        when wrapped as a FactorCovariance with a positive idiosyncratic floor --
        the documented remedy for the degeneracy above.
        """
        rng = np.random.default_rng(2)
        n, k = 20, 8
        factors = rng.standard_normal((n, k))
        cov = factors @ factors.T
        evals, evecs = np.linalg.eigh(cov)
        top = np.argsort(evals)[::-1][:k]
        backend = FactorCovariance(
            d=np.full(n, 0.5 * np.trace(cov) / n),
            u=evecs[:, top],
            delta=np.clip(evals[top], 1e-8, None),
        )
        cla = CLA(
            mean=rng.uniform(0.0, 1.0, n),
            covariance=backend,
            lower_bounds=np.zeros(n),
            upper_bounds=np.ones(n),
            a=np.ones((1, n)),
            b=np.ones(1),
        )
        assert len(cla) >= 2

    def test_equal_returns(self):
        """Equal returns tie on the whole feasible set, so the path starts at its minimum variance.

        Any vertex maximises the return; the limit of the path at ``lambda = inf`` is the
        point of that face the covariance picks, the minimum-variance portfolio (1/3
        each), and the trace stays there. It used to run on the LP's vertex and return
        (1, 0, 0) as the minimum-variance end (issue #953), and then to decline.
        """
        cla = CLA(
            mean=np.array([0.1, 0.1, 0.1]),
            covariance=np.eye(3) * 0.04,
            lower_bounds=np.zeros(3),
            upper_bounds=np.ones(3),
            a=np.ones((1, 3)),
            b=np.ones(1),
        )
        for tp in cla.turning_points:
            np.testing.assert_allclose(tp.weights, np.full(3, 1 / 3))
        assert cla.turning_points[-1].lamb == 0.0

    def test_tied_top_starts_at_the_face_minimiser(self):
        """Two assets tie at the top: the path starts at their minimum-variance split.

        On the face ``w_0 + w_1 = 1`` the variance is smallest at ``w_0 = 8/11``. Asset 2 is
        pinned at zero there by the tied return alone, not by a constraint, so it starts
        blocked and leaves its bound at a finite lambda; until then the point is held still.
        """
        cov = np.array([[0.04, 0.01, 0.0], [0.01, 0.09, 0.0], [0.0, 0.0, 0.01]])
        cla = CLA(
            mean=np.array([0.2, 0.2, 0.1]),
            covariance=cov,
            lower_bounds=np.zeros(3),
            upper_bounds=np.ones(3),
            a=np.ones((1, 3)),
            b=np.ones(1),
            g=np.array([[0.0, 0.0, 1.0]]),
            h=np.array([0.9]),
        )
        first, second = cla.turning_points[:2]
        np.testing.assert_allclose(first.weights, [8 / 11, 3 / 11, 0.0], atol=1e-12)
        np.testing.assert_array_equal(first.free, [True, True, False])
        np.testing.assert_allclose(second.weights, first.weights, atol=1e-12)
        assert 0 < second.lamb < np.inf

    def test_no_short_selling(self):
        """Test no short selling constraint (lower bounds = 0)."""
        n = 5
        np.random.seed(456)
        mean = np.random.rand(n) * 0.15
        l_matrix = np.random.randn(n, n)
        covariance = l_matrix @ l_matrix.T
        lower_bounds = np.zeros(n)  # No short selling
        upper_bounds = np.ones(n)
        a = np.ones((1, n))
        b = np.ones(1)

        cla = CLA(
            mean=mean,
            covariance=covariance,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            a=a,
            b=b,
        )

        # All weights should be non-negative
        for tp in cla.turning_points:
            assert np.all(tp.weights >= -cla.tol)


class TestCLAMutationHardening:
    """Targeted tests pinning behaviour that mutation testing flagged as unguarded."""

    @pytest.fixture
    def small_problem(self):
        """A small, well-conditioned problem with a fully-invested constraint."""
        np.random.seed(7)
        n = 4
        mean = np.array([0.10, 0.12, 0.15, 0.20])
        m = np.random.randn(n, n)
        covariance = m @ m.T
        return {
            "mean": mean,
            "covariance": covariance,
            "a": np.ones((1, n)),
            "b": np.ones(1),
        }

    def test_cla_is_frozen(self, small_problem):
        """CLA is an immutable (frozen) dataclass."""
        import dataclasses

        cla = CLA(lower_bounds=np.zeros(4), upper_bounds=np.ones(4), **small_problem)
        with pytest.raises(dataclasses.FrozenInstanceError):
            cla.tol = 1e-3

    def test_cla_logger_is_a_logger(self, small_problem):
        """The default logger is a real ``logging.Logger`` instance, not None."""
        import logging

        cla = CLA(lower_bounds=np.zeros(4), upper_bounds=np.ones(4), **small_problem)
        assert isinstance(cla.logger, logging.Logger)

    def test_nonzero_lower_bounds_respected(self, small_problem):
        """Every turning point honours non-zero lower bounds.

        With non-zero lower bounds, the at-lower-bound test must subtract (not
        add) the bounds; otherwise blocked assets are misclassified and the
        frontier drifts below its lower bounds.
        """
        n = 4
        lower = np.full(n, 0.1)
        upper = np.ones(n)
        cla = CLA(lower_bounds=lower, upper_bounds=upper, **small_problem)

        assert len(cla.turning_points) >= 2
        for tp in cla.turning_points:
            assert np.all(tp.weights >= lower - cla.tol)
            assert np.all(tp.weights <= upper + cla.tol)
            assert np.isclose(np.sum(tp.weights), 1.0)
