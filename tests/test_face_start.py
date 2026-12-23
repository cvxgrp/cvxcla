"""The start of a trace on a tied face: its blocked weights sit exactly on their bounds.

When returns tie on a face of the maximum-return program, the trace starts at the point of
that face the covariance picks, found by a CLA on the face. That trace's round-off can leave
a blocked weight a few ``1e-8`` off its bound: inside the trace's tolerance, but outside the
certificate's, which then reads the asset as free and the start as not optimal. In a sweep
over 300 problems with near-duplicate assets this failed 33 traces whose every other point
was optimal (#1052).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from cvxcla import CLA
from cvxcla._face import snap_to_bounds
from cvxcla.certificate import OPTIMALITY_THRESHOLD, certify
from cvxcla.cla import _InternalCLA


class TestSnapToBounds:
    """The pure helper."""

    def test_blocked_weights_go_to_their_nearer_bound_and_the_rows_are_restored(self) -> None:
        """Blocked weights land on their bounds; the budget is restored on the free ones."""
        lower, upper = np.zeros(4), np.full(4, 0.4)
        weights = np.array([0.4 - 3e-8, 2e-8, 0.3, 0.3 - 1e-8])
        free = np.array([False, False, True, True])
        rows, rhs = np.ones((1, 4)), np.ones(1)
        out = snap_to_bounds(weights, free, lower, upper, rows, rhs)
        assert out[0] == 0.4
        assert out[1] == 0.0
        assert rows @ out == pytest.approx(rhs, abs=1e-15)
        assert out[2] == pytest.approx(out[3] + 1e-8, abs=1e-15)  # the minimum-norm change is shared
        assert weights[0] == 0.4 - 3e-8  # the input is left alone

    def test_with_nothing_free_only_the_snap_happens(self) -> None:
        """A point blocked everywhere has no weight to restore the rows with."""
        out = snap_to_bounds(
            np.array([1e-9, 1.0 - 1e-9]), np.zeros(2, dtype=bool), np.zeros(2), np.ones(2), np.ones((1, 2)), np.ones(1)
        )
        np.testing.assert_array_equal(out, [0.0, 1.0])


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


PROBLEMS = [pytest.param(_near_duplicates(seed), id=f"near-duplicates-{seed}") for seed in (172, 186, 261)]


@pytest.mark.parametrize("problem", PROBLEMS)
def test_the_face_start_is_exact_on_its_bounds(problem: dict[str, Any]) -> None:
    """The start comes from the face minimiser, and its blocked weights equal their bounds."""
    # Patched: the final frontier does not say which route its start took, and without the spy
    # the test would pass on a problem that never reaches the face minimiser.
    used = []
    original = _InternalCLA._face_minimiser

    def spy(self: _InternalCLA, first: Any) -> Any:
        used.append(True)
        return original(self, first)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_InternalCLA, "_face_minimiser", spy)
        start = _InternalCLA(**problem).turning_points[0]
    assert used
    blocked = ~start.free
    on_bound = (start.weights == problem["lower_bounds"]) | (start.weights == problem["upper_bounds"])
    assert on_bound[blocked].all()
    assert start.weights.sum() == pytest.approx(1.0, abs=1e-14)


@pytest.mark.parametrize("problem", PROBLEMS)
def test_the_frontier_passes_the_check(problem: dict[str, Any]) -> None:
    """The trace completes, and its start passes the certificate with the rest of it."""
    assert certify(CLA(**problem)).holds(OPTIMALITY_THRESHOLD)
