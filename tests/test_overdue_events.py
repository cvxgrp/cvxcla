"""An event late by round-off fires at the current lambda instead of being lost.

The event scans keep only events whose slope points the right way, so a critical lambda
a hair above the current one means the coordinate is already past its threshold by
round-off. The tracer used to discard such an event as a crossing outside the segment;
the weight then ran on past its bound, and the walk looped on one event or broke down.
The problems below come from a sweep over 1800 degenerate problems: two looped forever,
two failed outright; all four now trace and certify.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from cvxcla import CLA, CLAError, CycleError
from cvxcla import cla as cla_module
from cvxcla._events import OVERDUE_RATE, fire_overdue
from cvxcla.certificate import OPTIMALITY_THRESHOLD, certify


class TestFireOverdue:
    """The pure helper."""

    def test_an_event_a_hair_above_fires_now(self) -> None:
        """Within the relative gap, an event above ``lam`` moves down to it."""
        l_mat = np.array([[2.0 * (1 + OVERDUE_RATE / 2), -np.inf], [1.5, 2.0]])
        out = fire_overdue(l_mat, 2.0)
        np.testing.assert_array_equal(out, [[2.0, -np.inf], [1.5, 2.0]])

    def test_an_event_far_above_is_left_alone(self) -> None:
        """Beyond the gap the event comes from a noise-level slope and stays where the tracer drops it."""
        l_mat = np.array([[2.0 * (1 + 10 * OVERDUE_RATE), 1.0]])
        np.testing.assert_array_equal(fire_overdue(l_mat, 2.0), l_mat)

    def test_nothing_is_above_infinity_and_the_input_is_kept(self) -> None:
        """At the first vertex nothing moves, and the caller's matrix is never mutated."""
        l_mat = np.array([[3.0, -np.inf]])
        np.testing.assert_array_equal(fire_overdue(l_mat, np.inf), l_mat)
        fire_overdue(np.array([[2.0 * (1 + OVERDUE_RATE / 2)]]), 2.0)
        assert l_mat[0, 0] == 3.0


class TestResolution:
    """Below the trace's round-off floor, a gap in lambda is round-off, however large relative to lambda."""

    def test_an_event_within_the_resolution_fires_now(self) -> None:
        """Deep in a tail, a tiny absolute gap is a large relative one: it still fires."""
        lam = 5.4e-12
        l_mat = np.array([[lam + 4.6e-16, lam * 2.0]])  # relative gaps 8.5e-5 and 1
        out = fire_overdue(l_mat, lam, resolution=1.5e-13)
        np.testing.assert_array_equal(out, [[lam, lam * 2.0]])

    def test_without_a_resolution_only_the_relative_gap_counts(self) -> None:
        """The default resolution is zero: the rule is the relative one alone."""
        lam = 5.4e-12
        l_mat = np.array([[lam + 4.6e-16]])
        np.testing.assert_array_equal(fire_overdue(l_mat, lam), l_mat)

    def test_a_noise_level_slope_stays_dropped(self) -> None:
        """A noise slope's crossing lies far above, beyond the resolution as well as the rate."""
        lam = 2.7e-10
        l_mat = np.array([[4.2e-9]])  # 15 times lam
        np.testing.assert_array_equal(fire_overdue(l_mat, lam, resolution=1.5e-13), l_mat)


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


def _near_duplicates(seed: int) -> dict[str, Any]:
    """Blocks of assets equal up to a perturbation of ``1e-14`` to ``1e-8``, under a tight cap."""
    rng = np.random.default_rng(seed)
    reps, block = int(rng.integers(3, 10)), int(rng.integers(2, 6))
    n = reps * block
    noise = 10.0 ** rng.uniform(-14, -8)
    u = np.repeat(rng.standard_normal((reps, 3)), block, axis=0) + noise * rng.standard_normal((n, 3))
    mean = np.repeat(rng.standard_normal(reps), block) + noise * rng.standard_normal(n)
    return {
        "mean": mean,
        "covariance": u @ u.T + 0.5 * np.eye(n),
        "lower_bounds": np.zeros(n),
        "upper_bounds": np.full(n, rng.uniform(1.2, 3.0) / n),
        "a": np.ones((1, n)),
        "b": np.ones(1),
    }


LOOPED = [
    pytest.param(_rank_deficient(30), id="rank-deficient-30"),
    pytest.param(_rank_deficient(121), id="rank-deficient-121"),
]
FAILED = [
    pytest.param(_near_duplicates(30), id="near-duplicates-30"),
    pytest.param(_near_duplicates(12), id="near-duplicates-12"),
]


@pytest.mark.parametrize("problem", LOOPED + FAILED)
def test_the_trace_completes_and_certifies(problem: dict[str, Any]) -> None:
    """Each problem traces to a frontier that passes the optimality check."""
    assert certify(CLA(**problem)).holds(OPTIMALITY_THRESHOLD)


def test_discarding_the_late_event_loops(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the late event discarded, as before, the walk fires the same event forever.

    Only one of the two looping problems loops on every platform: whether the other one
    does hinges on the BLAS's round-off.
    """
    monkeypatch.setattr(cla_module, "fire_overdue", lambda l_mat, *args, **kwargs: l_mat)
    with pytest.raises(CycleError, match="already visited"):
        CLA(**_rank_deficient(30))


@pytest.mark.parametrize("problem", FAILED)
def test_discarding_the_late_event_breaks_the_trace(monkeypatch: pytest.MonkeyPatch, problem: dict[str, Any]) -> None:
    """With the late event discarded, as before, the trace breaks down."""
    monkeypatch.setattr(cla_module, "fire_overdue", lambda l_mat, *args, **kwargs: l_mat)
    with pytest.raises(CLAError):  # DegenerateProblemError or ProjectionError
        CLA(**problem)


def test_a_late_event_deep_in_a_face_trace_tail_fires() -> None:
    """Seed 155: a late event in the face trace's tail, at a relative gap of 1e-4, fires; the frontier certifies.

    Its free weight is already past its cap at the current lambda, with a slope of 1e8. The
    late-event rate alone left it dropped, the weight overshot its cap by ~1e-3 at lambda = 0,
    and the start of the main trace failed the optimality check (#1052).
    """
    assert certify(CLA(**_rank_deficient(155))).holds(OPTIMALITY_THRESHOLD)
