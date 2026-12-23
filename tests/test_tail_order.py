"""Near lambda = 0, events still fire in order of decreasing lambda.

A low-rank covariance has turning points many decades below its first one. The tie window
used to have an absolute floor at the problem's natural lambda scale, so in such a tail it
was wider than lambda itself: events a factor of four apart counted as tied, the
lowest-index one fired first, and the events it skipped were lost for good. With free
blocks this ill-conditioned the path then jumped, and the lambda = 0 end failed the
optimality check (#1052). Below the round-off floor the trace fixes from its first event,
the window is now relative to |lambda|.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from cvxcla import CLA
from cvxcla.certificate import OPTIMALITY_THRESHOLD, certify
from cvxcla.pathtracer import trace


def _rank_deficient(seed: int) -> dict[str, Any]:
    """A low-rank covariance (assets with no idiosyncratic risk) and returns tied by rounding."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(6, 25))
    r = int(rng.integers(1, 4))
    loadings = rng.standard_normal((n, r))
    idio = np.where(rng.random(n) < 0.5, 0.0, rng.uniform(0.1, 1, n))
    return {
        "mean": np.round(rng.standard_normal(n), 0),
        "covariance": loadings @ loadings.T + np.diag(idio) + 1e-9 * np.eye(n),
        "lower_bounds": np.zeros(n),
        "upper_bounds": np.full(n, rng.uniform(1.5, 3) / n),
        "a": np.ones((1, n)),
        "b": np.ones(1),
    }


TAILS = [pytest.param(_rank_deficient(seed), id=f"rank-deficient-{seed}") for seed in (180, 290, 70)]


@pytest.mark.parametrize("problem", TAILS)
def test_the_tail_passes_the_check(problem: dict[str, Any]) -> None:
    """The frontier, down to lambda = 0, passes the optimality check."""
    cla = CLA(**problem)
    assert cla.turning_points[-1].lamb == 0.0
    assert certify(cla).holds(OPTIMALITY_THRESHOLD)


class _FixedEvents:
    """A problem whose coordinates each fire once, at a given ``lambda``; it records the order."""

    def __init__(self, lambdas: list[float], lambda_scale: float) -> None:
        self.lambdas = np.array(lambdas)
        self.lambda_scale = lambda_scale
        self.dimension = len(lambdas)
        self.tol = 1e-5
        self.order: list[int] = []

    def begin(self) -> tuple[float, Any]:
        """Start with every coordinate still to fire."""
        return np.inf, np.ones(self.dimension, dtype=bool)

    def segment(self, state: Any) -> Any:
        """No segment data is needed."""

    def event_matrix(self, state: Any, segment: Any) -> np.ndarray:
        """One event per coordinate that has not fired."""
        return np.where(state, self.lambdas, -np.inf)[:, None]

    def step(self, state: Any, segment: Any, sec: int, direction: int, lam: float) -> Any:
        """Fire ``sec``."""
        self.order.append(sec)
        return state & (np.arange(self.dimension) != sec)

    def finish(self, state: Any, segment: Any) -> None:
        """Nothing to record at the end."""


def test_events_deep_in_the_tail_fire_in_order() -> None:
    """Events a factor of four apart at 1e-12 of the first are not tied, so none is skipped."""
    problem = _FixedEvents([1e-12, 4e-12, 1.0], lambda_scale=1.0)
    trace(problem)
    assert problem.order == [2, 1, 0]


def test_the_first_event_is_picked_at_the_natural_scale() -> None:
    """Before the first event the window is relative to ``lambda_scale``: these two are tied."""
    problem = _FixedEvents([1.0, 1.0 + 1e-5], lambda_scale=1e6)
    trace(problem)
    assert problem.order[0] == 0
    # At a scale of 1 the same two events are distinct, and the larger one fires first.
    problem = _FixedEvents([1.0, 1.0 + 1e-5], lambda_scale=1.0)
    trace(problem)
    assert problem.order == [1, 0]
