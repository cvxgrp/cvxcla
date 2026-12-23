"""Tests for the private kernels behind the CLA: active set, KKT solve and event ratios."""

import numpy as np
import pytest

from cvxcla import CLA
from cvxcla._events import event_ratios, ineq_event_ratios
from cvxcla._kkt import active_set, solve_kkt
from cvxcla.pathtracer import select_next_event


def _no_inequalities(n):
    """Empty ``G w <= h`` system for an ``n``-asset problem.

    Returns the ``(0, n)`` matrix, the empty right-hand side, and the empty
    active-row mask that the projection/KKT helpers expect when a problem has no
    inequality rows.
    """
    return np.zeros((0, n)), np.zeros(0), np.zeros(0, dtype=bool)


class TestCLAInternals:
    """Unit tests for the extracted per-iteration helpers of the trace.

    The turning-point loop (``cvxcla.pathtracer.trace``) delegates to three
    focused CLA helpers (``_active_set``, ``_solve_kkt``, ``_event_ratios``) plus
    the generic ``select_next_event``. These tests exercise each in isolation on a
    small, well-conditioned problem, asserting the contract the loop relies on.
    """

    @pytest.fixture
    def cla(self):
        """A small, well-conditioned long-only CLA whose helpers we probe."""
        n = 4
        rng = np.random.default_rng(7)
        m = rng.standard_normal((n, n))
        return CLA(
            mean=np.array([0.10, 0.12, 0.15, 0.20]),
            covariance=m @ m.T + n * np.eye(n),
            lower_bounds=np.zeros(n),
            upper_bounds=np.ones(n),
            a=np.ones((1, n)),
            b=np.ones(1),
        )

    def test_active_set_partitions_and_pins_bounds(self, cla):
        """at_upper/at_lower/free_in partition the assets; fixed weights sit on bounds."""
        last = cla.turning_points[0]
        at_upper, at_lower, free_in, fixed = active_set(
            last.free, last.weights, cla.lower_bounds, cla.upper_bounds, cla.tol
        )

        # A blocked asset is either at its upper or lower bound, never both;
        # free_in is exactly the complement of the union.
        assert not np.any(at_upper & at_lower)
        np.testing.assert_array_equal(free_in, ~(at_upper | at_lower))
        np.testing.assert_allclose(fixed[at_upper], cla.upper_bounds[at_upper])
        np.testing.assert_allclose(fixed[at_lower], cla.lower_bounds[at_lower])
        assert np.all(fixed[free_in] == 0.0)  # in-set entries are not pinned

    def test_active_set_all_blocked_raises(self, cla):
        """An all-blocked active set makes the reduced system singular and is rejected."""
        n = cla.mean.size
        weights = np.zeros(n)
        weights[0] = 1.0
        with pytest.raises(RuntimeError, match="All variables cannot be blocked"):
            active_set(np.zeros(n, dtype=bool), weights, cla.lower_bounds, cla.upper_bounds, cla.tol)

    def test_active_set_all_blocked_allowed_without_rows(self, cla):
        """With no constraint rows an all-blocked vertex is accepted and nothing is in the solve."""
        n = cla.mean.size
        weights = np.zeros(n)
        weights[0] = 1.0
        at_upper, at_lower, free_in, fixed = active_set(
            np.zeros(n, dtype=bool), weights, cla.lower_bounds, cla.upper_bounds, cla.tol, allow_empty=True
        )
        assert not free_in.any()
        assert np.all(at_upper | at_lower)
        np.testing.assert_array_equal(fixed, weights)

    def test_solve_kkt_is_feasible_and_optimal_segment(self, cla):
        """The KKT solve returns an affine segment satisfying the equality constraints.

        ``r_alpha`` must satisfy ``A r_alpha = b`` and ``r_beta`` must lie in the
        null space of ``A`` (``A r_beta = 0``), so every point ``r_alpha + lam
        r_beta`` along the segment stays budget-feasible.
        """
        last = cla.turning_points[0]
        _, _, free_in, fixed = active_set(last.free, last.weights, cla.lower_bounds, cla.upper_bounds, cla.tol)
        _, _, active = _no_inequalities(cla.mean.size)
        r_alpha, r_beta, gamma, delta, eta_alpha, eta_beta, _, _ = solve_kkt(
            cla.covariance_operator, cla.mean, cla.a, cla.b, cla.g_matrix, cla.h_vector, free_in, fixed, active
        )

        np.testing.assert_allclose(cla.a @ r_alpha, cla.b, atol=1e-10)
        np.testing.assert_allclose(cla.a @ r_beta, np.zeros(cla.a.shape[0]), atol=1e-10)
        assert gamma.shape == cla.mean.shape
        assert delta.shape == cla.mean.shape
        # No inequality rows on this fixture, so the multipliers are empty.
        assert eta_alpha.shape == (0,)
        assert eta_beta.shape == (0,)

    def test_event_ratios_shape_and_inactive_entries(self, cla):
        """The event matrix is (n, 4) and respects which events each asset can fire."""
        last = cla.turning_points[0]
        at_upper, at_lower, free_in, fixed = active_set(
            last.free, last.weights, cla.lower_bounds, cla.upper_bounds, cla.tol
        )
        _, _, active = _no_inequalities(cla.mean.size)
        r_alpha, r_beta, gamma, delta, _, _, _, _ = solve_kkt(
            cla.covariance_operator, cla.mean, cla.a, cla.b, cla.g_matrix, cla.h_vector, free_in, fixed, active
        )
        l_mat = event_ratios(
            r_alpha, r_beta, gamma, delta, free_in, at_upper, at_lower, cla.lower_bounds, cla.upper_bounds
        )

        assert l_mat.shape == (cla.mean.size, 4)
        # A free asset has no "leave a bound" event (columns 2, 3); a blocked
        # asset has no "move to a bound" event (columns 0, 1).
        assert np.all(l_mat[free_in][:, 2:] == -np.inf)
        assert np.all(l_mat[~free_in][:, :2] == -np.inf)

    def test_ineq_event_ratios_without_rows(self):
        """With no inequality rows the row-event block is empty, with the box block's four columns."""
        n = 3
        l_mat = ineq_event_ratios(
            np.ones(n), np.ones(n), np.zeros(0), np.zeros(0), np.zeros(0, dtype=bool), np.zeros((0, n)), np.zeros(0)
        )
        assert l_mat.shape == (0, 4)

    def test_select_next_event_bland_lowest_index_tiebreak(self, cla):
        """Among ratios tied within tol, the lowest (asset, event) index wins."""
        l_mat = np.full((cla.mean.size, 4), -np.inf)
        l_mat[3, 1] = 0.5
        l_mat[1, 0] = 0.5 + cla.tol / 2  # tied with [3, 1] to within tol
        event = select_next_event(l_mat, lam=np.inf, tol=cla.tol)
        assert event is not None
        secchg, dirchg, _ = event
        assert (secchg, dirchg) == (1, 0)

    def test_select_next_event_no_valid_event_returns_none(self, cla):
        """When every ratio lies above the current lam window, the trace stops."""
        l_mat = np.full((cla.mean.size, 4), -np.inf)
        l_mat[0, 0] = 5.0  # above the window -> filtered out
        assert select_next_event(l_mat, lam=1.0, tol=cla.tol) is None

    def test_select_next_event_does_not_mutate_input(self, cla):
        """Selection works on a copy, leaving the caller's matrix untouched."""
        l_mat = np.full((cla.mean.size, 4), -np.inf)
        l_mat[0, 0] = 5.0
        before = l_mat.copy()
        select_next_event(l_mat, lam=1.0, tol=cla.tol)
        np.testing.assert_array_equal(l_mat, before)
