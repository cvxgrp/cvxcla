"""Tests for the independent KKT certificate, :func:`cvxcla.certify`."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from cvxcla import CLA, FactorCovariance, KKTResiduals, certify
from cvxcla.certificate import PointResiduals, trace_points

N = 12


@pytest.fixture(scope="module")
def market() -> dict:
    """A long-only, fully-invested problem on a small factor market."""
    rng = np.random.default_rng(1)
    loadings = rng.standard_normal((N, 3))
    return {
        "mean": rng.uniform(0.0, 0.2, N),
        "covariance": np.diag(rng.uniform(0.5, 2.0, N)) + loadings @ loadings.T,
        "lower_bounds": np.zeros(N),
        "upper_bounds": np.ones(N),
        "a": np.ones((1, N)),
        "b": np.ones(1),
    }


def _with_points(cla: CLA, points: list) -> CLA:
    """A copy of ``cla`` whose turning points are replaced (the original is not traced again)."""
    clone = object.__new__(CLA)
    clone.__dict__.update(cla.__dict__)
    object.__setattr__(clone, "turning_points", points)
    return clone


class TestHolds:
    """The certificate passes on correct traces of every supported problem class."""

    def test_long_only(self, market):
        """The plain long-only, fully invested frontier."""
        res = certify(CLA(**market))
        assert res.holds()
        assert res.points == len(trace_points(CLA(**market)))

    def test_backend_against_dense(self, market):
        """A trace by the factor backend is certified against the explicit dense matrix."""
        rng = np.random.default_rng(2)
        loadings, idio = rng.standard_normal((N, 2)), rng.uniform(0.5, 1.0, N)
        dense = loadings @ loadings.T + np.diag(idio)
        factor = FactorCovariance(idio, loadings, np.eye(2))
        cla = CLA(**market | {"covariance": factor})
        assert certify(cla).holds()
        assert certify(cla, dense).holds()

    def test_equalities_and_inequalities(self, market):
        """A second equality row and a cap on a group of assets."""
        group = (np.arange(N) < 4).astype(float)
        cla = CLA(
            **market
            | {
                "a": np.vstack([np.ones(N), np.linspace(-1.0, 1.0, N)]),
                "b": np.array([1.0, 0.0]),
                "g": group[None, :],
                "h": np.array([0.3]),
            }
        )
        assert certify(cla).holds()

    def test_leverage(self, market):
        """A 130/30 book: the conditions of the lifted long/short problem."""
        cla = CLA(**market | {"lower_bounds": np.full(N, -0.3)}, leverage=1.6)
        res = certify(cla)
        assert res.holds()

    def test_leverage_with_one_sided_boxes(self, market):
        """Assets whose box does not straddle zero carry a single leg with its own bounds."""
        lower = np.r_[np.full(4, 0.01), np.full(4, -0.3), np.full(4, -0.2)]
        upper = np.r_[np.full(4, 0.5), np.full(4, 0.5), np.full(4, -0.01)]
        cla = CLA(**market | {"lower_bounds": lower, "upper_bounds": upper}, leverage=2.0)
        assert certify(cla).holds()

    def test_benchmark_term(self, market):
        """The active-risk frontier with ``q = Sigma w_bar``."""
        w_bar = np.full(N, 1.0 / N)
        cla = CLA(**market, q=market["covariance"] @ w_bar)
        assert certify(cla).holds()

    def test_vertex_points(self, market):
        """Points whose free set leaves the multipliers open are counted and still pass."""
        res = certify(CLA(**market | {"upper_bounds": np.full(N, 0.2)}))
        assert res.vertices > 0
        assert res.holds()


class TestDetects:
    """The certificate fails on traces that are not optimal."""

    def test_shifted_weights(self, market):
        """Weights moved along the budget, off the optimum."""
        cla = CLA(**market)
        shift = np.zeros(N)
        tps = cla.turning_points
        inside = np.flatnonzero((tps[-1].weights > 1e-3) & (tps[-1].weights < 1 - 1e-3))
        shift[inside[0]], shift[inside[1]] = 1e-3, -1e-3
        moved = [dataclasses.replace(tp, weights=tp.weights + shift) for tp in tps]
        assert not certify(_with_points(cla, moved)).holds()

    def test_wrong_lambda(self, market):
        """Turning points paired with the wrong lambda."""
        cla = CLA(**market)
        tps = cla.turning_points
        finite = [tp for tp in tps if np.isfinite(tp.lamb)]
        wrong = [tps[0]] + [dataclasses.replace(tp, lamb=2.0 * tp.lamb + 1.0) for tp in finite]
        assert not certify(_with_points(cla, wrong)).holds()

    def test_infeasible_weights(self, market):
        """Weights off the budget show up as primal infeasibility."""
        cla = CLA(**market)
        scaled = [dataclasses.replace(tp, weights=1.1 * tp.weights) for tp in cla.turning_points]
        assert certify(_with_points(cla, scaled)).primal > 1e-3

    def test_wrong_covariance(self, market):
        """A frontier certified against a different covariance fails."""
        cla = CLA(**market)
        assert not certify(cla, 2.0 * np.eye(N)).holds()


class TestResiduals:
    """The result types and the argument checks."""

    def test_no_points_does_not_hold(self):
        """An empty certificate holds nothing."""
        assert not KKTResiduals().holds()

    def test_including_takes_the_maximum(self):
        """Folding in a point keeps the largest residual of each condition."""
        res = KKTResiduals().including(PointResiduals(1e-12, 0.0, 2e-12, 0.0, vertex=True))
        res = res.including(PointResiduals(0.0, 3e-12, 0.0, 0.0, vertex=False))
        assert (res.points, res.vertices) == (2, 1)
        assert res.worst == pytest.approx(3e-12)
        assert PointResiduals(1e-12, 0.0, 2e-12, 0.0, vertex=False).worst == pytest.approx(2e-12)
        assert not res.holds(threshold=1e-12)

    @pytest.mark.parametrize("covariance", [np.eye(3), FactorCovariance(np.ones(3), np.ones((3, 1)), np.eye(1))])
    def test_covariance_shape(self, market, covariance):
        """A covariance of the wrong size is refused by name."""
        with pytest.raises(ValueError, match=r"^covariance must be 12 x 12 to certify"):
            certify(CLA(**market), covariance)
