"""A box narrower than ``tol``, and a fixed weight, trace like any other bound (#1070).

A blocked weight within ``tol`` of both its bounds was read as held at its lower bound, so
an asset held at the top of a box of width ``5e-6`` (``tol = 1e-5``) had its multiplier
tested for the wrong sign, and the trace stopped with a :class:`DegenerateProblemError`
that blamed a degenerate tie. Such a weight now sits on the nearer bound; one whose bounds
coincide (``lower == upper``) sits on both, and its multiplier may take either sign.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from cvxcla import CLA
from cvxcla._kkt import active_set, bound_masks
from cvxcla.certificate import certify


def _problem(cap: float) -> dict[str, Any]:
    """The issue's three assets, the first held in ``[0, cap]``."""
    return {
        "mean": np.array([0.3, 0.2, 0.1]),
        "covariance": np.diag([0.04, 0.02, 0.01]),
        "lower_bounds": np.zeros(3),
        "upper_bounds": np.array([cap, 1.0, 1.0]),
        "a": np.ones((1, 3)),
        "b": np.ones(1),
    }


@pytest.mark.parametrize("cap", [5e-6, 1e-5, 2e-6, 0.0])
def test_a_narrow_box_traces_as_with_a_tight_tolerance(cap: float) -> None:
    """At the default tol the frontier is the one a tol far below the box width gives (0.0: a fixed weight)."""
    cla = CLA(**_problem(cap))  # raised DegenerateProblemError
    reference = CLA(**_problem(cap), tol=1e-9)
    assert len(cla) == len(reference) == 3
    for tp, ref in zip(cla.turning_points, reference.turning_points, strict=True):
        np.testing.assert_allclose(tp.weights, ref.weights, atol=1e-12)
    np.testing.assert_allclose(cla.turning_points[-1].weights, [cap, (1 - cap) / 3, 2 * (1 - cap) / 3], atol=1e-12)
    assert certify(cla).holds()


def test_a_fixed_weight_away_from_zero_with_rows_and_leverage() -> None:
    """A weight fixed at 0.05 and a narrow box next to it, under a cap on a group and a leverage cap."""
    rng = np.random.default_rng(1)
    n = 8
    f = rng.standard_normal((n, 3))
    lower, upper = np.full(n, -0.2), np.full(n, 0.5)
    lower[2] = upper[2] = 0.05
    lower[5], upper[5] = 0.01, 0.01 + 4e-6
    problem = {
        "mean": rng.uniform(0.0, 1.0, n),
        "covariance": f @ f.T / 3 + np.diag(rng.uniform(0.1, 0.5, n)),
        "lower_bounds": lower,
        "upper_bounds": upper,
        "a": np.ones((1, n)),
        "b": np.ones(1),
        "g": np.r_[np.ones(4), np.zeros(n - 4)][None, :],
        "h": np.array([0.6]),
    }
    for extra in ({}, {"leverage": 1.6}):
        cla = CLA(**problem, **extra)
        weights = np.array([tp.weights for tp in cla.turning_points])
        np.testing.assert_allclose(weights[:, 2], 0.05, atol=1e-12)
        assert np.all((weights[:, 5] >= lower[5] - 1e-12) & (weights[:, 5] <= upper[5] + 1e-12))
        assert certify(cla).holds()


def test_bound_masks() -> None:
    """The nearer bound in a narrow box, the lower one on a tie, both when the bounds coincide."""
    lower = np.array([0.0, 0.0, 0.0, 0.0, 0.3, 0.0])
    upper = np.array([5e-6, 5e-6, 4e-6, 1.0, 0.3, 1.0])
    weights = np.array([5e-6, 0.0, 2e-6, 1.0, 0.3, 0.5])
    at_upper, at_lower = bound_masks(weights, lower, upper, 1e-5)
    np.testing.assert_array_equal(at_upper, [True, False, False, True, True, False])
    np.testing.assert_array_equal(at_lower, [False, True, True, False, True, False])


def test_active_set_holds_a_narrow_box_at_the_bound_it_sits_on() -> None:
    """The weight held at the top of the box is fixed there, not moved to the bottom."""
    at_upper, at_lower, free_in, fixed = active_set(
        np.array([False, True, True]),
        np.array([5e-6, 0.5, 0.5]),
        np.zeros(3),
        np.array([5e-6, 1.0, 1.0]),
        1e-5,
    )
    np.testing.assert_array_equal(at_upper, [True, False, False])
    np.testing.assert_array_equal(at_lower, [False, False, False])
    np.testing.assert_array_equal(free_in, [False, True, True])
    np.testing.assert_array_equal(fixed, [5e-6, 0.0, 0.0])
