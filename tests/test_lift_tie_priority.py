"""The gross-exposure cap's events win ties in the leveraged trace.

Ties are otherwise broken by the lowest coordinate, and the cap is the last row of the
lifted problem. Giving it priority is what the finiteness argument for the masked walk
needs (a masked leg's multiplier slope is twice the cap's); it changes at most the order
of zero-length steps, never the frontier.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from cvxcla import CLA
from cvxcla import cla as cla_module
from cvxcla.certificate import certify


def _problem(seed: int, n: int = 30) -> dict:
    """A long-short, fully invested factor problem with a group cap."""
    rng = np.random.default_rng(seed)
    loadings = rng.standard_normal((n, 3))
    g = np.zeros((1, n))
    g[0, : n // 2] = 1.0
    return {
        "mean": rng.standard_normal(n) * 0.1,
        "covariance": loadings @ loadings.T + np.diag(rng.uniform(0.5, 2.0, n)),
        "lower_bounds": -rng.uniform(0.05, 0.3, n),
        "upper_bounds": rng.uniform(0.1, 0.5, n),
        "a": np.ones((1, n)),
        "b": np.ones(1),
        "g": g,
        "h": np.array([0.6]),
    }


# The tests below patch ``_LeveragedCLA`` on purpose. The priority reorders zero-length steps
# only, so it never shows in a public result: the lifted problem has to be captured to see it,
# and switched off to check that the frontier does not depend on it.
def _lifted(monkeypatch: pytest.MonkeyPatch, **kwargs) -> cla_module._LeveragedCLA:
    """Trace ``CLA(**kwargs)`` and return the lifted problem it built."""
    built: list[cla_module._LeveragedCLA] = []
    original = cla_module._LeveragedCLA.__post_init__

    def capture(self: cla_module._LeveragedCLA) -> None:
        original(self)
        built.append(self)

    monkeypatch.setattr(cla_module._LeveragedCLA, "__post_init__", capture)
    CLA(**kwargs)
    return built[0]


class TestTiePriority:
    """``_LeveragedCLA.tie_priority`` names the cap row, or nothing when there is none."""

    def test_names_the_cap_row(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The cap is the last row of ``G``, after the legs, in the event matrix."""
        lifted = _lifted(monkeypatch, **_problem(0), leverage=1.3)
        assert lifted.cap_row == lifted.g_matrix.shape[0] - 1
        assert lifted.tie_priority == lifted.dimension + lifted.g_matrix.shape[0] - 1

    def test_none_when_the_cap_is_resolved_into_bounds(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A cap at the smallest feasible gross exposure becomes bounds and leaves no row."""
        problem = _problem(1) | {"g": np.zeros((0, 30)), "h": np.zeros(0)}
        lifted = _lifted(monkeypatch, **problem, leverage=1.0)
        assert lifted.cap_row is None
        assert lifted.tie_priority is None

    def test_plain_cla_has_no_priority(self) -> None:
        """Without leverage the trace keeps the lowest-index rule (``stop`` aside)."""
        assert getattr(CLA(**_problem(2)), "tie_priority", None) is None


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("leverage", [1.2, 1.6, 2.5])
def test_frontier_unchanged_and_certified(seed: int, leverage: float, monkeypatch: pytest.MonkeyPatch) -> None:
    """The priority leaves the frontier as it was, and every trace passes the KKT certificate."""
    problem = _problem(seed)
    with_priority = CLA(**problem, leverage=leverage)
    assert certify(with_priority).holds()

    monkeypatch.setattr(cla_module._LeveragedCLA, "tie_priority", property(lambda self: None))
    without = CLA(**problem, leverage=leverage)

    lambdas = np.linspace(0.0, min(with_priority.turning_points[1].lamb, without.turning_points[1].lamb), 41)
    for lam in lambdas:
        np.testing.assert_allclose(_weights_at(with_priority, lam), _weights_at(without, lam), atol=1e-9)


def _weights_at(cla: CLA, lam: float) -> np.ndarray:
    """The frontier weights at ``lam``, interpolated between the bracketing turning points."""
    points = [tp for tp in cla.turning_points if np.isfinite(tp.lamb)]
    for upper, lower in itertools.pairwise(points):
        if lower.lamb <= lam <= upper.lamb:
            if upper.lamb == lower.lamb:
                return lower.weights
            t = (upper.lamb - lam) / (upper.lamb - lower.lamb)
            return (1 - t) * upper.weights + t * lower.weights
    return points[-1].weights
