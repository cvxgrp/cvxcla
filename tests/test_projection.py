"""Tests for the feasibility projection's convergence test and failure policy."""

from __future__ import annotations

import numpy as np
import pytest

import cvxcla
from cvxcla._projection import project_alternating, project_capped_simplex, project_feasible
from cvxcla.errors import ProjectionError


def test_capped_simplex_with_infinite_upper_bounds():
    """Uncapped long-only weights a hair below zero come back finite and feasible (issue #949)."""
    weights = np.array([-2.8e-17, 0.3, 0.7 + 2.8e-17])
    projected = project_capped_simplex(weights, np.zeros(3), np.full(3, np.inf), 1.0)
    assert np.all(np.isfinite(projected))
    assert np.all(projected >= 0.0)
    assert projected.sum() == pytest.approx(1.0, abs=1e-14)
    np.testing.assert_allclose(projected, weights, atol=1e-14)


def test_capped_simplex_with_unbounded_box_and_a_distant_candidate():
    """Infinite bounds on both sides, and a candidate far off the budget: the bracket widens."""
    weights = np.array([50.0, -20.0, 10.0])
    projected = project_capped_simplex(weights, np.array([-np.inf, 0.0, -np.inf]), np.full(3, np.inf), 1.0)
    assert np.all(np.isfinite(projected))
    assert projected[1] >= 0.0
    assert projected.sum() == pytest.approx(1.0, abs=1e-12)


def test_alternating_projection_returns_a_feasible_point():
    """A round-off-sized box violation is cleared and the equality is kept."""
    lower, upper = np.zeros(3), np.ones(3)
    c, d = np.array([[1.0, 1.0, 1.0]]), np.array([1.0])
    weights = np.array([-1e-15, 0.5, 0.5 + 1e-15])  # on the budget, a hair outside the box
    projected = project_alternating(weights, lower, upper, c, d)
    assert np.all(projected >= lower)
    assert np.all(projected <= upper)
    np.testing.assert_allclose(c @ projected, d, atol=1e-14)
    np.testing.assert_allclose(projected, weights, atol=1e-14)


def test_alternating_projection_raises_when_it_cannot_converge():
    """An empty intersection of the box and the affine set is reported, not hidden."""
    lower, upper = np.zeros(2), np.ones(2)
    c, d = np.array([[1.0, 1.0]]), np.array([3.0])  # sum = 3 is unreachable inside [0, 1]^2
    with pytest.raises(ProjectionError, match="did not converge") as info:
        project_alternating(np.array([1.5, 1.5]), lower, upper, c, d)
    assert "box violation" in str(info.value)
    assert "equality residual" in str(info.value)


def test_projection_error_is_public_and_a_runtime_error():
    """Callers can catch it by name, and code that catches RuntimeError still does."""
    assert cvxcla.ProjectionError is ProjectionError
    assert issubclass(ProjectionError, RuntimeError)


def _no_inequalities(n):
    """Empty ``G w <= h`` system for an ``n``-asset problem.

    Returns the ``(0, n)`` matrix, the empty right-hand side, and the empty
    active-row mask that the projection/KKT helpers expect when a problem has no
    inequality rows.
    """
    return np.zeros((0, n)), np.zeros(0), np.zeros(0, dtype=bool)


class TestProjectFeasible:
    """The projection as the CLA calls it, on candidates that leave the box."""

    @staticmethod
    def _group_cap(n, cap):
        """A single inequality row capping the first half of the assets at ``cap``."""
        g = np.zeros((1, n))
        g[0, : n // 2] = 1.0
        return g, np.array([cap])

    def test_project_feasible_respects_box_under_heavy_capping(self):
        """The projection never returns a point outside the box (issue #708).

        Constructs a budget-feasible (sum == 1) but box-violating candidate of the
        kind a degenerate vertex produces: several weights a hair over a tight cap,
        the rest compensating below. A plain clip-then-rescale would re-inflate the
        capped weights past the cap; the capped-simplex projection must not.
        """
        n = 10
        cap = 0.15
        lower, upper = np.zeros(n), np.full(n, cap)
        a, b = np.ones((1, n)), np.ones(1)
        g, h, active = _no_inequalities(n)

        over = cap + 1e-4
        weights = np.full(n, over)
        weights[6:] = (1.0 - 6 * over) / (n - 6)  # restore sum == 1 below the cap
        assert np.isclose(weights.sum(), 1.0)
        assert weights.max() > cap  # genuinely box-infeasible

        projected = project_feasible(weights, lower, upper, a, b, g, h, active)
        assert np.all(projected >= -1e-12)
        assert np.all(projected <= cap + 1e-12)
        assert np.isclose(projected.sum(), 1.0)

        # already-feasible candidates pass through untouched (exact no-op)
        feasible = np.full(n, 0.1)
        assert np.array_equal(project_feasible(feasible, lower, upper, a, b, g, h, active), feasible)

    def test_project_feasible_general_constraint(self):
        """The general (multi-row) projection restores box feasibility on A w = b.

        A candidate that satisfies A w = b but violates the box must be projected
        back inside the box while staying on the equality set (the alternating
        box / affine projection used for a general A).
        """
        n = 12
        half = np.r_[np.ones(n // 2), np.zeros(n - n // 2)]
        a = np.vstack([np.ones(n), half])
        b = np.array([1.0, 0.5])  # sum(w) = 1 and sum(first half) = 0.5
        lower, upper = np.zeros(n), np.ones(n)
        g, h, active = _no_inequalities(n)

        # start from the uniform feasible point, then push one weight below 0 while
        # preserving both equalities (offset within the first half)
        w = np.full(n, 1.0 / n)
        w[0] += 0.15
        w[1] -= 0.15
        assert np.allclose(a @ w, b, atol=1e-12)
        assert w.min() < 0.0  # box-infeasible

        projected = project_feasible(w, lower, upper, a, b, g, h, active)
        assert np.all(projected >= -1e-9)
        assert np.all(projected <= 1.0 + 1e-9)
        assert np.allclose(a @ projected, b, atol=1e-7)

    def test_project_feasible_with_active_row(self):
        """The projection restores box feasibility while holding an active row at equality."""
        n = 8
        g, h = self._group_cap(n, 0.5)
        a, b = np.ones((1, n)), np.ones(1)
        lower, upper = np.zeros(n), np.full(n, 0.34)

        # Build a point on {sum(w)=1, sum(first half)=0.5} that breaches the box,
        # then project with the cap row active: it must come back inside the box
        # while preserving both the budget and the (active) cap held at equality.
        w = np.full(n, 1.0 / n)
        w[: n // 2] = 0.5 / (n // 2)  # first half sums to the cap
        w[0] += 0.3
        w[1] -= 0.3  # still on both affine sets, but now box-infeasible
        assert w.min() < 0.0
        active = np.array([True])
        projected = project_feasible(w, lower, upper, a, b, g, h, active)
        assert np.all(projected >= -1e-9)
        assert np.all(projected <= 0.34 + 1e-9)
        assert np.isclose(projected.sum(), 1.0, atol=1e-7)
        assert np.isclose(g @ projected, h, atol=1e-7)
