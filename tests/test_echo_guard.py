"""The CLA drops the echo of the step it has just taken.

A step at ``lam`` flips one coordinate (a weight leaves or reaches a bound, a row enters
or releases). In exact arithmetic that coordinate then moves away, so its reverse event
cannot lie at ``lam``; round-off can still put one there, within the tie window. Firing
it restores the previous state, whose own event then fires again at the same ``lam``: a
two-cycle at a fixed ``lambda`` that the lowest-index tie-break does not prevent. The
tests plant exactly that echo after every step and check that the guard absorbs it
without changing the frontier, and that without the guard the trace cycles.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from cvxcla import CLA
from cvxcla import cla as cla_module
from cvxcla._events import mask_echo
from cvxcla.errors import CycleError, NumericalError

N, P = 4, 2


def _flags(*on: int, size: int = N) -> np.ndarray:
    """A boolean mask of length ``size`` with the given positions set."""
    mask = np.zeros(size, dtype=bool)
    mask[list(on)] = True
    return mask


def _events(lam: float) -> np.ndarray:
    """An ``(N + P, 4)`` event matrix with every entry at ``lam``."""
    return np.full((N + P, 4), lam)


class TestMaskEcho:
    """The pure masking helper."""

    def test_weight_that_left_a_bound_cannot_return_at_the_same_lambda(self) -> None:
        """Asset 1 became free: its move-to-a-bound columns at ``lam`` go, nothing else does."""
        l_mat = _events(2.0)
        out = mask_echo(l_mat, _flags(0), _flags(0, 1), _flags(size=P), _flags(size=P), 2.0, 1e-10)
        assert np.all(out[1, :2] == -np.inf)
        out[1, :2] = 2.0
        np.testing.assert_array_equal(out, l_mat)

    def test_weight_that_reached_a_bound_cannot_leave_at_the_same_lambda(self) -> None:
        """Asset 0 became blocked: its leave-a-bound columns at ``lam`` go."""
        out = mask_echo(_events(2.0), _flags(0, 1), _flags(1), _flags(size=P), _flags(size=P), 2.0, 1e-10)
        assert np.all(out[0, 2:] == -np.inf)
        assert np.all(out[0, :2] == 2.0)

    def test_row_that_entered_cannot_release_and_vice_versa(self) -> None:
        """Row 0 entered (its release column goes), row 1 released (its enter column goes)."""
        out = mask_echo(_events(2.0), _flags(0), _flags(0), _flags(1, size=P), _flags(0, size=P), 2.0, 1e-10)
        assert out[N + 0, 1] == -np.inf
        assert out[N + 0, 0] == 2.0
        assert out[N + 1, 0] == -np.inf
        assert out[N + 1, 1] == 2.0

    def test_a_genuine_return_at_a_lower_lambda_still_fires(self) -> None:
        """Only reverse events within the window of ``lam`` are echoes."""
        l_mat = _events(1.0)
        out = mask_echo(l_mat, _flags(0), _flags(0, 1), _flags(size=P), _flags(size=P), 2.0, 1e-10)
        np.testing.assert_array_equal(out, l_mat)

    def test_no_flip_no_change_and_input_untouched(self) -> None:
        """With equal states nothing is masked, and the caller's matrix is never mutated."""
        l_mat = _events(2.0)
        out = mask_echo(l_mat, _flags(0), _flags(0), _flags(size=P), _flags(size=P), 2.0, 1e-10)
        np.testing.assert_array_equal(out, l_mat)
        mask_echo(l_mat, _flags(0), _flags(0, 1), _flags(size=P), _flags(size=P), 2.0, 1e-10)
        assert np.all(l_mat == 2.0)

    def test_a_step_at_infinity_masks_nothing(self) -> None:
        """At ``lam = inf`` the window is infinite and no finite ratio is an echo."""
        l_mat = _events(5.0)
        out = mask_echo(l_mat, _flags(0), _flags(0, 1), _flags(size=P), _flags(size=P), np.inf, np.inf)
        np.testing.assert_array_equal(out, l_mat)


def _problem(seed: int, n: int = 12) -> dict[str, Any]:
    """A long-only, fully invested problem with a sector cap and a sector floor."""
    rng = np.random.default_rng(seed)
    loadings = rng.standard_normal((n, 3))
    g = np.zeros((2, n))
    g[0, : n // 2] = 1.0  # sector cap
    g[1, n // 2 :] = -1.0  # sector floor: -sum <= -0.2
    return {
        "mean": rng.standard_normal(n) * 0.1,
        "covariance": loadings @ loadings.T + np.diag(rng.uniform(0.5, 2.0, n)),
        "lower_bounds": np.zeros(n),
        "upper_bounds": np.full(n, 0.3),
        "a": np.ones((1, n)),
        "b": np.ones(1),
        "g": g,
        "h": np.array([0.5, -0.2]),
    }


def _long_short(seed: int, n: int = 12) -> dict[str, Any]:
    """A 130/30-style problem, traced through the leveraged lift."""
    problem = _problem(seed, n)
    problem["lower_bounds"] = np.full(n, -0.2)
    return {**problem, "leverage": 1.6}


def _plant_echoes(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int, float]]:
    """After every step, put the flipped coordinate's reverse event at exactly its ``lam``.

    Returns the list of steps taken, recorded as ``(sec, direction, lam)``.
    """
    steps: list[tuple[int, int, float]] = []
    step: Callable[..., Any] = CLA.step
    segment_events: Callable[..., np.ndarray] = cla_module.segment_events

    def recording_step(self: CLA, state: Any, segment: Any, sec: int, direction: int, lam: float) -> Any:
        steps.append((sec, direction, lam))
        return step(self, state, segment, sec, direction, lam)

    def echoing_events(segment: Any, lower: np.ndarray, *args: Any, **kwargs: Any) -> np.ndarray:
        events = segment_events(segment, lower, *args, **kwargs)
        if steps:
            sec, direction, lam = steps[-1]
            if sec < lower.shape[0]:
                events[sec, 1 if direction >= 2 else 3] = lam  # back to a bound / off it again
            else:
                events[sec, 1 if direction == 0 else 0] = lam  # release / enter again
        return events

    monkeypatch.setattr(CLA, "step", recording_step)
    monkeypatch.setattr(cla_module, "segment_events", echoing_events)
    return steps


CASES = [pytest.param(_problem(seed), id=f"long-only-{seed}") for seed in range(4)] + [
    pytest.param(_long_short(seed), id=f"leveraged-{seed}") for seed in range(2)
]


@pytest.mark.parametrize("problem", CASES)
def test_planted_echoes_leave_the_frontier_unchanged(monkeypatch: pytest.MonkeyPatch, problem: dict) -> None:
    """With an echo planted after every step, the guard absorbs them all: same turning points."""
    clean = CLA(**problem)
    steps = _plant_echoes(monkeypatch)
    echoed = CLA(**problem)
    assert steps, "the trace took no steps, so nothing was planted"
    assert len(echoed) == len(clean)
    for got, want in zip(echoed.turning_points, clean.turning_points, strict=True):
        assert got.lamb == want.lamb
        np.testing.assert_array_equal(got.weights, want.weights)
        np.testing.assert_array_equal(got.free, want.free)


@pytest.mark.parametrize("problem", CASES[:1] + CASES[-1:])
def test_without_the_guard_a_planted_echo_cycles(monkeypatch: pytest.MonkeyPatch, problem: dict) -> None:
    """The planted echo is a real cycle: with the guard removed the cycle check catches it."""
    _plant_echoes(monkeypatch)
    monkeypatch.setattr(cla_module, "mask_echo", lambda l_mat, *args, **kwargs: l_mat)
    with pytest.raises(CycleError, match="already visited"):
        CLA(**problem)


@pytest.mark.parametrize("problem", CASES[:1])
def test_without_guard_or_cycle_check_a_planted_echo_hits_the_cap(
    monkeypatch: pytest.MonkeyPatch, problem: dict
) -> None:
    """With the cycle check off as well, the same echo runs the tracer into its iteration cap."""
    _plant_echoes(monkeypatch)
    monkeypatch.setattr(cla_module, "mask_echo", lambda l_mat, *args, **kwargs: l_mat)
    monkeypatch.setattr(CLA, "state_key", None)
    with pytest.raises(NumericalError, match="too many iterations"):
        CLA(**problem)
