"""The certificate finds sign-feasible multipliers where the active rows are dependent (#1071).

At a vertex whose tight rows are linear combinations of each other the multipliers are not
unique, and :func:`cvxcla._optimality._vertex_multipliers` picks them with a small linear
program. At its tightest tolerance, 1e-10, HiGHS can fail that program: it calls it
unbounded (it is not: its only cost is capped), or reports as optimal a point of size 1e11
that violates its rows by 80. 3.1.2 then fell back to the minimum-norm multipliers, whose
signs are wrong there, and refused correct frontiers with a dual residual of 0.73 and more.
The margin a solution reaches is now measured, and a looser tolerance tried when HiGHS fails.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest

from cvxcla import CLA, _optimality
from cvxcla.certificate import PASS_THRESHOLD, certify, check_optimal


def _windowed_caps(seed: int, n: int) -> dict[str, Any]:
    """Long-only, fully invested, 5-factor covariance and n overlapping windowed caps (the issue's family)."""
    rng = np.random.default_rng(seed)
    u = rng.standard_normal((n, 5)) / np.sqrt(n)
    delta = rng.uniform(0.5, 2.0, 5) * n
    cov = np.diag(rng.uniform(0.5, 2.0, n)) + (u * delta) @ u.T
    mean = rng.uniform(0.0, 1.0, n)
    w = max(2, n // 10)
    g = np.array([np.isin(np.arange(n), np.arange(i, i + w) % n).astype(float) for i in range(n)])
    return {
        "mean": mean,
        "covariance": cov,
        "lower_bounds": np.zeros(n),
        "upper_bounds": np.ones(n),
        "a": np.ones((1, n)),
        "b": np.ones(1),
        "g": g,
        "h": np.full(n, w / n),
    }


@pytest.mark.parametrize(("seed", "n", "points"), [(0, 60, 63), (2, 120, 247)])
def test_dependent_active_rows_are_certified(seed: int, n: int, points: int) -> None:
    """Both failures of the issue: HiGHS calls the program unbounded (n=60) or returns a wrong optimum (n=120)."""
    cla = CLA(**_windowed_caps(seed, n))  # raised OptimalityError in 3.1.2
    assert len(cla) == points  # as in 3.1.1
    assert check_optimal(cla).holds(PASS_THRESHOLD)
    residuals = certify(cla)
    assert residuals.vertices > 0
    assert residuals.holds(), residuals


def _vertex_program() -> tuple[Any, ...]:
    """A vertex whose multipliers are not unique, and the minimum-norm choice of which has the wrong sign.

    Asset 0 is free and asset 1 on its lower bound; the budget row and two copies of a cap
    on asset 0 are active, so stationarity fixes only ``y_0 + y_1 + y_2 = 1``. Signs need
    ``y_0 >= 1/2`` and ``y_1, y_2 >= 0``, met with margin ``1/6`` at ``y_0 = 2/3``; the
    minimum-norm ``y = 1/3`` misses by ``1/6``.
    """
    grad = np.array([-1.0, -0.5])
    rows = np.array([[1.0, 1.0], [1.0, 0.0], [1.0, 0.0]])  # equality row, then the two copies
    return grad, rows, 1, np.array([True, False]), np.array([False, True]), np.array([False, False]), 1.0


def _margin(mult: np.ndarray, args: tuple[Any, ...]) -> float:
    """The smallest sign margin of the multipliers: bound multipliers and inequality multipliers."""
    grad, rows, m, _, at_lower, _, _ = args
    return float(min(np.min((grad + rows.T @ mult)[at_lower]), np.min(mult[m:])))


def test_the_program_finds_sign_feasible_multipliers() -> None:
    """Without help from a failing solver, the program leaves every sign margin non-negative."""
    args = _vertex_program()
    assert _margin(_optimality._vertex_multipliers(*args), args) >= 0


# The tests below patch ``linprog`` on purpose: where HiGHS fails depends on its version and the
# platform, so each kind of failure is simulated at the solver boundary. The two problems on
# which it failed for real are certified through the public API above.
def test_a_tolerance_at_which_highs_fails_is_retried_looser(monkeypatch: pytest.MonkeyPatch) -> None:
    """A status other than optimal at 1e-10 is HiGHS's failure, not the program's: 1e-9 is tried."""
    real = _optimality.linprog
    tried: list[float] = []

    def flaky(*args: Any, **kwargs: Any) -> Any:
        tried.append(kwargs["feasibility_tolerance"])
        result = real(*args, **kwargs)
        return dataclasses.replace(result, status=3) if kwargs["feasibility_tolerance"] < 1e-9 else result

    monkeypatch.setattr(_optimality, "linprog", flaky)
    args = _vertex_program()
    assert _margin(_optimality._vertex_multipliers(*args), args) >= 0
    assert tried == [1e-10, 1e-9]


def test_a_solution_that_misses_its_claimed_margin_is_not_taken(monkeypatch: pytest.MonkeyPatch) -> None:
    """An 'optimal' point far off its rows is measured, found short, and a looser tolerance tried."""
    real = _optimality.linprog
    tried: list[float] = []

    def wrong(*args: Any, **kwargs: Any) -> Any:
        tried.append(kwargs["feasibility_tolerance"])
        result = real(*args, **kwargs)
        if kwargs["feasibility_tolerance"] < 1e-8:
            x = result.x.copy()
            x[:-1] += 1e11  # the size HiGHS returned on the issue's n = 120 problem
            return dataclasses.replace(result, x=x)
        return result

    monkeypatch.setattr(_optimality, "linprog", wrong)
    args = _vertex_program()
    assert _margin(_optimality._vertex_multipliers(*args), args) >= 0
    assert tried == [1e-10, 1e-9, 1e-8]


def test_when_every_tolerance_fails_the_minimum_norm_multipliers_stand(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no solution to take, the multipliers are the minimum-norm ones, and the failure shows."""
    real = _optimality.linprog
    monkeypatch.setattr(
        _optimality, "linprog", lambda *args, **kwargs: dataclasses.replace(real(*args, **kwargs), status=4)
    )
    args = _vertex_program()
    grad, rows, _, free, _, _, _ = args
    expected = np.linalg.lstsq(rows[:, free].T, -grad[free], rcond=None)[0]
    np.testing.assert_allclose(_optimality._vertex_multipliers(*args), expected, atol=1e-12)
    assert _margin(expected, args) < 0
