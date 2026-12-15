"""A trace holds its start still above the first finite lambda, and the certificate checks that it does.

From ``lambda = inf`` down to the first event the path stays at its start: the weights are
affine in ``lambda``, so a free weight with a slope there would be unbounded. On the free
assets the returns must therefore be a combination of the active rows. Two defects broke
this, both on problems with sector caps that bind together with the boxes (#1052):

* The face minimiser dropped a row that binds at the maximum-return vertex: its own face
  row ``mean^T w = const`` made the cap redundant there. The first segment then moved the
  free weights and the path jumped between the start and the first turning point.
* The certificate tested the start only at two and four times the first finite ``lambda``,
  and a jump that is optimal again by then went unnoticed (seed 233, silently wrong between
  ``lambda = 2.39`` and ``3.57``). It now tests the first finite ``lambda`` too.

Turning points also keep their held weights on their bounds when the feasibility
projection acts: a Euclidean projection spreads a residual over every weight below its cap,
which lifted held weights ``1e-8`` off their bounds, outside the certificate's tolerance.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from cvxcla import CLA
from cvxcla._projection import project_feasible
from cvxcla.certificate import OPTIMALITY_THRESHOLD, certify, trace_points


def _coinciding_caps(seed: int) -> dict[str, Any]:
    """Sector caps at (fractions of) the sum of the sector's upper bounds, rounded returns."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(8, 30))
    k = int(rng.integers(2, 4))
    factors = rng.standard_normal((n, 2))
    covariance = factors @ factors.T + np.diag(rng.uniform(0.1, 1, n))
    mean = np.round(rng.standard_normal(n), int(rng.integers(0, 2)))
    upper = np.full(n, rng.uniform(1.5, 3.0) / n)
    g, h = np.zeros((k, n)), np.zeros(k)
    for j, sector in enumerate(np.array_split(rng.permutation(n), k)):
        g[j, sector] = 1.0
        h[j] = upper[sector].sum() * rng.choice([1.0, 0.5, 0.75])
    return {
        "mean": mean,
        "covariance": covariance,
        "lower_bounds": np.zeros(n),
        "upper_bounds": upper,
        "a": np.ones((1, n)),
        "b": np.ones(1),
        "g": g,
        "h": h,
    }


@pytest.mark.parametrize("seed", [34, 233])
def test_the_start_is_held_until_the_first_event(seed: int) -> None:
    """The first finite turning point is the start itself, and the frontier certifies."""
    cla = CLA(**_coinciding_caps(seed))
    start, first = cla.turning_points[0], cla.turning_points[1]
    np.testing.assert_allclose(first.weights, start.weights, atol=1e-12)
    assert certify(cla).holds(OPTIMALITY_THRESHOLD)


def test_the_face_start_keeps_the_rows_the_vertex_binds() -> None:
    """Seed 34: the sector row tight at the maximum-return vertex stays active at the face start."""
    cla = CLA(**_coinciding_caps(34))
    start = cla.turning_points[0]
    slack = cla.h_vector - cla.g_matrix @ start.weights
    tight = np.abs(slack) <= cla.tol
    assert tight.any()
    assert np.array_equal(start.active_ineq, tight)


def test_the_certificate_tests_the_start_at_the_first_finite_lambda() -> None:
    """The start is tested where the first segment ends, not only far above it."""
    cla = CLA(**_coinciding_caps(34))
    first = cla.turning_points[1].lamb
    starts = [lam for lam, w in trace_points(cla) if w is cla.turning_points[0].weights]
    assert starts == [first, 2 * first, 4 * first]


class TestHeldWeightsStayOnTheirBounds:
    """Where the feasibility projection acts, the held weights stay exactly on their bounds."""

    n = 5
    lower, upper = np.zeros(5), np.ones(5)
    # A held weight a hair below its bound triggers the projection; the budget is 6e-8 short.
    weights = np.array([0.3, 0.3, 0.0, -1e-17, 0.4 - 6e-8])
    free = np.array([True, True, False, False, True])

    def test_the_projection_alone_lifts_the_held_weights(self) -> None:
        """The Euclidean projection spreads the budget residual over the held weights too."""
        no_rows = np.zeros((0, self.n))
        projected = project_feasible(
            self.weights,
            self.lower,
            self.upper,
            np.ones((1, self.n)),
            np.ones(1),
            no_rows,
            np.zeros(0),
            np.zeros(0, dtype=bool),
        )
        assert projected[~self.free].min() > 1e-9

    def test_a_turning_point_keeps_them_on_their_bounds(self) -> None:
        """The emitted point has its held weights on their bounds and the budget on the free ones."""
        cla = CLA(
            mean=np.arange(self.n, dtype=float),
            covariance=np.eye(self.n),
            lower_bounds=self.lower,
            upper_bounds=self.upper,
            a=np.ones((1, self.n)),
            b=np.ones(1),
        )
        cla._emit(0.5, self.weights, self.free, np.zeros(0, dtype=bool), np.zeros(self.n), np.zeros(0))
        emitted = cla.turning_points[-1].weights
        np.testing.assert_array_equal(emitted[~self.free], 0.0)
        assert emitted.sum() == pytest.approx(1.0, abs=1e-15)
        assert emitted.min() >= 0.0
