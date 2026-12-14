"""Anti-cycling: the lexicographic tie-break and the repeated-state check.

Ties in the event walk are decided by a floating-point window, so the lowest-index rule
alone does not make the walk finite. ``cvxcla._lexico`` resolves a tie by a symbolic
perturbation of ``q``, the boxes and ``h``: every event's critical ``lambda`` is linear
in that data, and its gradient (one adjoint solve) orders the tied events the way the
perturbed, tie-free problem would. Any repeat that still happens at one ``lambda`` is
caught by the tracer and raised as :class:`cvxcla.CycleError` (see ``test_cla.py``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from cvxcla import CLA
from cvxcla._events import segment_events
from cvxcla._kkt import critical_segment, needs_dense
from cvxcla._lexico import event_gradients, lex_pick
from cvxcla.certificate import certify
from cvxcla.types import TurningPoint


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


def _lambdas(cla: CLA, tp: TurningPoint, events: np.ndarray, data: np.ndarray) -> np.ndarray:
    """The critical lambdas of ``events`` below ``tp`` with ``q``, the boxes and ``h`` moved by ``data``."""
    n, p = cla.dimension, cla.g_matrix.shape[0]
    dq, dbound, dh = data[:n], data[n : 2 * n], data[2 * n :]
    assert dh.shape == (p,)
    lower, upper, h = cla.lower_bounds + dbound, cla.upper_bounds + dbound, cla.h_vector + dh
    segment = critical_segment(
        cla.covariance_operator,
        cla._traced_mean,
        cla.a,
        cla.b,
        cla.g_matrix,
        h,
        lower,
        upper,
        cla.tol,
        tp,
        cla.q_vector + dq,
        cla._free_blocks_well_conditioned,
    )
    l_mat = segment_events(segment, lower, upper, cla.g_matrix, h, *cla._scales)
    return l_mat[events[:, 0], events[:, 1]]


@pytest.mark.parametrize(("seed", "index"), [(0, 1), (2, 1)])
def test_event_gradients_match_finite_differences(seed: int, index: int) -> None:
    """Every event's adjoint gradient matches a finite difference along every direction.

    The two turning points hold assets on both bounds, free assets heading to either
    bound, and (between them) an active row about to release and an inactive row about
    to enter: all six event kinds. The critical lambdas are linear in the data, so the
    difference quotient is exact up to round-off.
    """
    cla = CLA(**_problem(seed))
    tp = cla.turning_points[index]
    segment = cla.segment(tp)
    events = np.argwhere(np.isfinite(cla.event_matrix(tp, segment)))
    dense = needs_dense(cla.covariance_operator, segment.free_in, cla._free_blocks_well_conditioned)
    grads = event_gradients(cla.covariance_operator, cla.a, cla.g_matrix, segment, events, dense)

    directions = grads.shape[1]
    step = 1e-6
    base = _lambdas(cla, tp, events, np.zeros(directions))
    numeric = np.column_stack(
        [(_lambdas(cla, tp, events, step * np.eye(directions)[k]) - base) / step for k in range(directions)]
    )
    np.testing.assert_allclose(grads, numeric, rtol=1e-5, atol=1e-6 * np.max(np.abs(numeric)))


def test_an_odd_number_of_events_is_solved_in_pairs() -> None:
    """Events are solved two per bordered solve; a lone last one gets the same gradient alone."""
    cla = CLA(**_problem(0))
    tp = cla.turning_points[1]
    segment = cla.segment(tp)
    events = np.argwhere(np.isfinite(cla.event_matrix(tp, segment)))[:3]
    together = event_gradients(cla.covariance_operator, cla.a, cla.g_matrix, segment, events, False)
    alone = event_gradients(cla.covariance_operator, cla.a, cla.g_matrix, segment, events[2:], False)
    np.testing.assert_allclose(together[2:], alone, rtol=1e-12, atol=1e-14)


class TestLexPick:
    """The pure pick over values and gradients."""

    @staticmethod
    def _unused(index: np.ndarray) -> np.ndarray:
        """Fail if called: the values alone must decide, without computing gradients."""
        pytest.fail("gradients must not be computed when the values decide")

    def test_values_alone_decide_a_merged_tie(self) -> None:
        """Events the window merged near zero but that differ in size need no gradient."""
        assert lex_pick(np.array([1.6e-12, 2.7e-12, 1.9e-12]), self._unused) == 1

    def test_gradients_decide_a_true_tie(self) -> None:
        """Equal values: the first gradient direction that differs picks the larger."""
        grads = np.array([[1.0, 5.0], [1.0, 7.0], [0.5, 9.0]])
        seen: list[np.ndarray] = []

        def gradients(index: np.ndarray) -> np.ndarray:
            seen.append(index)
            return grads[index]

        assert lex_pick(np.array([2.0, 2.0, 2.0]), gradients) == 1
        np.testing.assert_array_equal(seen[0], [0, 1, 2])

    def test_only_the_top_values_get_gradients(self) -> None:
        """An event below the others by more than the tolerance is out before any solve."""
        seen: list[np.ndarray] = []

        def gradients(index: np.ndarray) -> np.ndarray:
            seen.append(index)
            return np.array([[1.0], [2.0]])

        assert lex_pick(np.array([3.0, 1.0, 3.0]), gradients) == 2
        np.testing.assert_array_equal(seen[0], [0, 2])

    def test_a_complete_tie_falls_back_to_the_lowest_index(self) -> None:
        """Identical keys in every direction: the lowest index, as in Bland's rule."""
        assert lex_pick(np.array([2.0, 2.0]), lambda index: np.ones((len(index), 3))) == 0


def _duplicates(reps: int = 12, block: int = 4) -> dict[str, Any]:
    """Exact duplicate assets under a tight cap: their events coincide to the last bit."""
    n = reps * block
    rng = np.random.default_rng(7)
    u = np.repeat(rng.standard_normal((reps, 5)), block, axis=0)
    return {
        "mean": np.repeat(rng.standard_normal(reps), block),
        "covariance": u @ u.T + 0.5 * np.eye(n),
        "lower_bounds": np.zeros(n),
        "upper_bounds": np.full(n, 2.0 / n),
        "a": np.ones((1, n)),
        "b": np.ones(1),
    }


def _equicorrelated(n: int = 60, rho: float = 0.99) -> dict[str, Any]:
    """Equicorrelated assets with means tied in blocks of ten."""
    rng = np.random.default_rng(1)
    return {
        "mean": np.repeat(rng.standard_normal(n // 10), 10),
        "covariance": (1.0 - rho) * np.eye(n) + rho * np.ones((n, n)),
        "lower_bounds": np.zeros(n),
        "upper_bounds": np.full(n, 2.0 / n),
        "a": np.ones((1, n)),
        "b": np.ones(1),
    }


@pytest.mark.parametrize("problem", [_duplicates(), _equicorrelated()], ids=["duplicates", "equicorrelated"])
def test_tie_heavy_frontier_is_the_lowest_index_one_and_certified(
    monkeypatch: pytest.MonkeyPatch, problem: dict[str, Any]
) -> None:
    """On tie-heavy problems the lexicographic rule is used, certifies, and traces the same frontier.

    The rule only reorders zero-length steps, so the frontier as a function of lambda
    must agree with the one the plain lowest-index rule traces.
    """
    calls = []
    break_tie = CLA.break_tie

    def counting(self: CLA, *args: Any) -> int:
        calls.append(1)
        return break_tie(self, *args)

    monkeypatch.setattr(CLA, "break_tie", counting)
    lex = CLA(**problem)
    assert calls, "no tie reached the lexicographic rule"
    assert certify(lex).holds()

    monkeypatch.setattr(CLA, "break_tie", None)
    bland = CLA(**problem)
    grid = np.unique([tp.lamb for tp in lex.turning_points + bland.turning_points if np.isfinite(tp.lamb)])
    for lamb in np.concatenate([grid, (grid[1:] + grid[:-1]) / 2]):
        np.testing.assert_allclose(lex.frontier.at_lambda(lamb), bland.frontier.at_lambda(lamb), atol=1e-9)
