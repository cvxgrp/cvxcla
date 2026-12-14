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
from cvxcla import pathtracer as pathtracer_module
from cvxcla.certificate import OPTIMALITY_THRESHOLD, certify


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
def test_no_event_is_skipped_for_a_lower_one(monkeypatch: pytest.MonkeyPatch, problem: dict[str, Any]) -> None:
    """Every fired event sits at the largest valid lambda, to round-off, however deep the tail."""
    select = pathtracer_module.select_next_event
    skipped: list[tuple[float, float]] = []
    deepest = [np.inf]

    def checked(l_mat: Any, lam: float, tol: float, scale: float = 1.0, floor: float = 0.0, prefer: Any = None) -> Any:
        event = select(l_mat, lam, tol, scale, floor, prefer)
        valid = l_mat[(l_mat <= lam) & (l_mat > floor)]
        if event is not None and valid.size:
            highest = float(valid.max())
            deepest[0] = min(deepest[0], event[2] / highest if highest else 1.0)
            if event[2] < highest * (1 - 1e-9):
                skipped.append((event[2], highest))
        return event

    monkeypatch.setattr(pathtracer_module, "select_next_event", checked)
    CLA(**problem)
    assert not skipped


@pytest.mark.parametrize("problem", TAILS)
def test_the_tail_passes_the_check(problem: dict[str, Any]) -> None:
    """The frontier, down to lambda = 0, passes the optimality check."""
    cla = CLA(**problem)
    assert cla.turning_points[-1].lamb == 0.0
    assert certify(cla).holds(OPTIMALITY_THRESHOLD)


def test_the_window_floor_follows_the_first_event(monkeypatch: pytest.MonkeyPatch) -> None:
    """Until a trace's first event the window uses the natural scale; after it, the round-off floor."""
    select = pathtracer_module.select_next_event
    scales: list[tuple[float, float]] = []

    def recorded(l_mat: Any, lam: float, tol: float, scale: float = 1.0, floor: float = 0.0, prefer: Any = None) -> Any:
        scales.append((scale, floor))
        return select(l_mat, lam, tol, scale, floor, prefer)

    monkeypatch.setattr(pathtracer_module, "select_next_event", recorded)
    cla = CLA(**_rank_deficient(180))  # starts through the face minimiser: two traces' calls
    assert (cla.lambda_scale, 0.0) in scales
    assert any(floor > 0 for _, floor in scales)
    assert all(scale == floor for scale, floor in scales if floor > 0)
