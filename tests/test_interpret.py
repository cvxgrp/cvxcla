"""Methods for reading results: names, reprs, summaries, points at a target, polars export."""

from __future__ import annotations

import sys
from unittest.mock import patch

import numpy as np
import pytest

from cvxcla import CLA, Lasso
from cvxcla.types import Frontier, FrontierPoint, TurningPoint

MEAN = np.array([0.10, 0.20, 0.15])
COV = np.diag([0.04, 0.09, 0.0625])


@pytest.fixture
def small():
    """A three-asset long-only frontier with named assets."""
    return CLA.problem(MEAN, COV).long_only().budget().names(["A", "B", "C"]).trace()


@pytest.fixture
def sector():
    """An eight-asset frontier with a sector cap that becomes active along the trace."""
    rng = np.random.default_rng(0)
    n = 8
    f = rng.standard_normal((60, n))
    return CLA(
        mean=rng.random(n),
        covariance=f.T @ f / 60,
        lower_bounds=np.zeros(n),
        upper_bounds=np.full(n, 0.4),
        a=np.ones((1, n)),
        b=np.ones(1),
        g=(np.arange(n) < 3).astype(float)[None, :],
        h=np.array([0.3]),
    )


@pytest.fixture
def two_points():
    """A hand-built frontier whose minimum variance lies between its two points."""
    return Frontier(
        mean=np.array([0.1, 0.2]),
        covariance=np.diag([0.04, 0.09]),
        frontier=[np.array([0.0, 1.0]), np.array([1.0, 0.0])],
    )


class TestNames:
    """Asset and feature names are validated and carried to the results."""

    def test_carried_to_frontier(self, small):
        """The frontier holds the names given to the problem."""
        assert small.names == ("A", "B", "C")
        assert small.frontier.names == ("A", "B", "C")
        assert small.frontier.interpolate(num=3).names == ("A", "B", "C")

    def test_default_labels_are_indices(self):
        """Without names the assets are labelled by index."""
        frontier = CLA.problem(MEAN, COV).long_only().budget().trace().frontier
        assert frontier.names is None
        assert frontier.labels == ("0", "1", "2")

    @pytest.mark.parametrize(
        ("names", "match"),
        [
            (["A", "B"], "one entry per variable \\(3\\), got 2"),
            (["A", "A", "B"], "distinct, got duplicates \\['A'\\]"),
        ],
    )
    def test_invalid_names(self, names, match):
        """Wrong length and duplicates are refused, naming the argument."""
        with pytest.raises(ValueError, match=f"names must .*{match}"):
            CLA.problem(MEAN, COV).long_only().budget().names(names).trace()

    def test_single_string(self):
        """A bare string is not taken for a sequence of one-letter names."""
        with pytest.raises(TypeError, match="names must be a sequence of 3 strings, got a single string"):
            CLA.problem(MEAN, COV).long_only().budget().names("ABC").trace()

    def test_lasso_names(self):
        """A LASSO path validates and keeps its feature names."""
        x, y = np.eye(3), np.array([1.0, 2.0, 3.0])
        assert Lasso.problem(x, y).names(["a", "b", "c"]).trace().labels == ("a", "b", "c")
        assert Lasso(x=x, y=y).labels == ("0", "1", "2")
        with pytest.raises(ValueError, match="names must have one entry per variable"):
            Lasso(x=x, y=y, names=["a"])


class TestRepr:
    """Reprs summarise in one line instead of dumping the data."""

    def test_cla(self, small, sector):
        """The CLA repr counts assets, rows and turning points."""
        assert repr(small) == "CLA(assets=3, equalities=1, inequalities=0, turning_points=4)"
        assert repr(sector).startswith("CLA(assets=8, equalities=1, inequalities=1, turning_points=")

    def test_cla_options(self):
        """Options that change the trace are shown."""
        n = 3
        common = {"mean": MEAN, "covariance": COV, "a": np.ones((1, n)), "b": np.ones(1)}
        levered = CLA(lower_bounds=np.full(n, -1.0), upper_bounds=np.full(n, 1.0), leverage=1.5, **common)
        assert repr(levered).endswith("leverage=1.5)")
        stopped = CLA(lower_bounds=np.zeros(n), upper_bounds=np.ones(n), stop=0, q=np.zeros(n), **common)
        assert repr(stopped).endswith("stop=0, q)")

    def test_frontier(self, small):
        """The frontier repr gives its size and its ranges of return and volatility."""
        assert repr(small.frontier) == (
            "Frontier(points=4, assets=3, return=[0.136674, 0.2], volatility=[0.138527, 0.3])"
        )
        assert repr(Frontier(mean=MEAN, covariance=COV)) == "Frontier(points=0, assets=3)"

    def test_points(self, small):
        """Turning points and frontier points show their weights, eliding long vectors."""
        assert repr(small.turning_points[1]) == "TurningPoint(lamb=1.8, free=[1, 2], weights=[0., 1., 0.])"
        point = FrontierPoint(weights=np.arange(20.0), expected_return=0.5, variance=0.04)
        assert repr(point).startswith(
            "FrontierPoint(return=0.5, volatility=0.2, lamb=nan, weights=[ 0.,  1.,  2., ...,"
        )

    def test_lasso(self):
        """The LASSO and its breakpoints have one-line reprs."""
        x, y = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]), np.array([2.0, 1.0, 3.0])
        lasso = Lasso(x=x, y=y)
        assert repr(lasso) == "Lasso(features=2, breakpoints=3, lam_max=5)"
        assert repr(lasso.path[-1]) == "Breakpoint(lam=0, active=[0, 1], beta=[2., 1.])"


class TestSummary:
    """Summaries tabulate the trace and what changes at each turning point."""

    def test_names_the_changes(self, small):
        """Each asset that leaves its bound is named at the turning point where it does."""
        lines = small.frontier.summary().splitlines()
        assert lines[0] == "Efficient frontier: 4 points, 3 assets"
        assert lines[1].split() == ["#", "lambda", "return", "volatility", "sharpe", "held", "change"]
        assert lines[3].endswith("+C")
        assert lines[4].endswith("+A")
        assert lines[2].split()[1] == "inf"

    def test_inequality_rows(self, sector):
        """An inequality row that starts binding is reported as ``+g[i]``."""
        assert "+g[0]" in sector.frontier.summary()

    def test_plain_points_have_no_changes(self, small):
        """An interpolated frontier has no turning points, so no lambda and no changes."""
        lines = small.frontier.interpolate(num=3).summary().splitlines()
        assert all(line.split()[1] == "nan" for line in lines[2:])
        assert all("+" not in line for line in lines[2:])

    def test_lasso(self):
        """The LASSO summary names the feature that enters at each breakpoint."""
        x, y = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]), np.array([2.0, 1.0, 3.0])
        lines = Lasso.problem(x, y).names(["age", "dose"]).trace().summary().splitlines()
        assert lines[0] == "LASSO path: 3 breakpoints, 2 features"
        assert [line.split()[-1] for line in lines[2:4]] == ["+age", "+dose"]

    def test_lasso_feature_leaves(self):
        """A feature that drops out of the support is reported as ``-x``."""
        rng = np.random.default_rng(11)
        for _ in range(50):
            x = rng.standard_normal((8, 4))
            x[:, 3] = x[:, 0] + x[:, 1] + 0.1 * rng.standard_normal(8)
            lasso = Lasso(x=x, y=x @ np.array([1.0, 1.0, 0.0, 0.0]) + 0.1 * rng.standard_normal(8))
            changes = [line.split()[-1] for line in lasso.summary().splitlines()[2:]]
            if any(change.startswith("-") for change in changes):
                return
        pytest.fail("no path in the sample drops a feature")


class TestAtTarget:
    """Portfolios at a target return, volatility or lambda are exact."""

    @staticmethod
    def _check_scored(frontier, point):
        """The point's return and risk are those of its weights."""
        assert isinstance(point, FrontierPoint)
        assert isinstance(point.expected_return, float)
        assert isinstance(point.variance, float)
        assert point.expected_return == pytest.approx(frontier.mean @ point.weights, abs=1e-15)
        assert point.variance == pytest.approx(point.weights @ frontier.covariance @ point.weights, abs=1e-15)
        assert point.volatility == pytest.approx(np.sqrt(point.variance))

    def test_at_return(self, small, sector):
        """The portfolio has the target return, and the endpoints are the frontier's ends."""
        for cla in (small, sector):
            frontier = cla.frontier
            lo, hi = frontier.returns.min(), frontier.returns.max()
            for target in np.linspace(lo, hi, 7):
                point = frontier.at_return(target)
                self._check_scored(frontier, point)
                assert np.isclose(point.expected_return, target, atol=1e-12)
                assert np.isclose(point.weights.sum(), 1.0)
            np.testing.assert_allclose(frontier.at_return(lo).weights, frontier.weights[-1], atol=1e-12)

    def test_at_volatility(self, small, sector):
        """The portfolio has the target volatility, from the minimum to the maximum."""
        for cla in (small, sector):
            frontier = cla.frontier
            lo, hi = frontier.min_variance.volatility, frontier.volatility.max()
            for target in np.linspace(lo, hi, 7):
                point = frontier.at_volatility(target)
                self._check_scored(frontier, point)
                assert np.isclose(point.volatility, target, atol=1e-10)

    def test_lambda_of_a_lookup(self, small, sector):
        """The lambda reported by at_return is the one at which at_lambda gives the same portfolio."""
        for cla in (small, sector):
            frontier = cla.frontier
            finite = frontier.lambdas[np.isfinite(frontier.lambdas)]
            for target in np.linspace(frontier.returns.min(), frontier.returns.max(), 7):
                point = frontier.at_return(target)
                assert finite.min() <= point.lamb <= np.inf
                np.testing.assert_allclose(frontier.at_lambda(point.lamb).weights, point.weights, atol=1e-10)

    def test_lambda_at_the_maximum_return_vertex(self):
        """On the segment from lambda = inf the vertex is reported at the segment's finite lambda."""
        w = np.array([0.0, 1.0, 0.0])
        free = np.array([False, True, False])
        frontier = Frontier(
            mean=MEAN,
            covariance=COV,
            frontier=[
                TurningPoint(weights=w, free=free),
                TurningPoint(weights=w + 1e-12 * np.array([1.0, -1.0, 0.0]), free=free, lamb=1.8),
                TurningPoint(weights=np.array([0.5, 0.5, 0.0]), free=~free, lamb=0.5),
            ],
        )
        point = frontier.at_return(0.5 * (frontier.returns[0] + frontier.returns[1]))  # inside the first segment
        assert point.lamb == 1.8

    def test_lambda_unknown_off_turning_points(self, two_points):
        """A frontier of plain weight vectors knows no lambda, and neither do its lookups."""
        assert np.isnan(two_points.lambdas).all()
        assert np.isnan(two_points.at_return(0.15).lamb)
        assert np.isnan(two_points.at_volatility(0.2).lamb)

    def test_at_volatility_picks_the_higher_return(self, two_points):
        """When two frontier portfolios share a volatility, the higher-return one is returned."""
        point = two_points.at_volatility(0.2)  # w = (1, 0) at the end, and a point near the 0.3 end
        assert np.isclose(point.volatility, 0.2)
        assert point.expected_return > 0.1 + 1e-6

    def test_at_lambda(self, sector):
        """At a turning point the weights are its own; between two, they satisfy the KKT conditions."""
        frontier = sector.frontier
        for tp, scored in zip(sector.turning_points[1:], list(frontier)[1:], strict=True):
            point = frontier.at_lambda(tp.lamb)
            self._check_scored(frontier, point)
            np.testing.assert_allclose(point.weights, tp.weights, atol=1e-12)
            assert point.lamb == tp.lamb
            assert point.expected_return == pytest.approx(scored.expected_return)
        assert frontier.at_lambda(1e6).lamb == 1e6
        np.testing.assert_allclose(frontier.at_lambda(1e6).weights, sector.turning_points[1].weights)
        np.testing.assert_allclose(frontier.at_lambda(np.inf).weights, sector.turning_points[0].weights)
        for upper, lower in zip(sector.turning_points[1:-1], sector.turning_points[2:], strict=True):
            lam = 0.5 * (upper.lamb + lower.lamb)
            point = frontier.at_lambda(lam)
            assert point.lamb == lam
            w = point.weights
            # On the free assets of the segment, Sigma w - lam mean + nu 1 + eta g = 0 for one (nu, eta).
            free = lower.free & upper.free
            grad = (sector.covariance @ w - lam * sector.mean)[free]
            rows = np.vstack([sector.a, sector.g_matrix[upper.active_ineq]])[:, free]
            mult, *_ = np.linalg.lstsq(rows.T, -grad, rcond=None)
            assert np.allclose(grad + rows.T @ mult, 0.0, atol=1e-10)

    def test_optima_are_scored_points(self, small, sector):
        """max_sharpe and min_variance return frontier points, with lambda, at the optimum."""
        for cla in (small, sector):
            frontier = cla.frontier
            best, low = frontier.max_sharpe(), frontier.min_variance
            self._check_scored(frontier, best)
            self._check_scored(frontier, low)
            assert best.sharpe_ratio() >= np.nanmax(frontier.sharpe_ratio()) - 1e-12
            assert low.lamb == pytest.approx(0.0, abs=1e-12)
            np.testing.assert_allclose(frontier.at_lambda(best.lamb).weights, best.weights, atol=1e-10)

    def test_min_variance(self, small, two_points):
        """On a traced frontier the minimum is its end; on a segment it can be interior."""
        best = small.frontier.min_variance
        variance, weights = best.variance, best.weights
        assert np.isclose(variance, small.frontier.variance[-1])
        np.testing.assert_allclose(weights, small.frontier.weights[-1])
        best = two_points.min_variance
        variance, weights = best.variance, best.weights
        np.testing.assert_allclose(weights, [0.09 / 0.13, 0.04 / 0.13])
        assert variance < two_points.variance.min()

    def test_single_point(self):
        """A one-point frontier answers with its only point."""
        frontier = Frontier(mean=MEAN, covariance=COV, frontier=[np.array([0.0, 1.0, 0.0])])
        for point in (frontier.at_return(0.2), frontier.at_volatility(0.3)):
            np.testing.assert_allclose(point.weights, [0.0, 1.0, 0.0])
            assert (point.expected_return, point.volatility) == pytest.approx((0.2, 0.3))

    def test_out_of_range(self, small):
        """A target outside the frontier is refused with its range."""
        frontier = small.frontier
        with pytest.raises(ValueError, match=r"target return 0\.3 is outside the frontier's range"):
            frontier.at_return(0.3)
        with pytest.raises(ValueError, match=r"target volatility 0\.01 is outside"):
            frontier.at_volatility(0.01)
        with pytest.raises(ValueError, match="lamb -1 is outside the traced range"):
            frontier.at_lambda(-1.0)
        with pytest.raises(ValueError, match="needs the turning points"):
            frontier.interpolate(num=3).at_lambda(0.5)

    def test_empty(self):
        """An empty frontier has no portfolio to return."""
        frontier = Frontier(mean=MEAN, covariance=COV)
        for call in (lambda: frontier.at_return(0.1), lambda: frontier.min_variance):
            with pytest.raises(ValueError, match="no points"):
                call()

    def test_lambda_of_plain_points(self, two_points):
        """Points that are not turning points have no lambda."""
        assert np.isnan(two_points.lambdas).all()
        tp = TurningPoint(weights=np.ones(2) / 2, free=np.ones(2, dtype=bool), lamb=0.5)
        assert Frontier(mean=MEAN[:2], covariance=COV[:2, :2], frontier=[tp]).lambdas.tolist() == [0.5]


class TestPolars:
    """Frontiers and LASSO paths export to polars."""

    def test_frontier(self, small):
        """One row per point: risk and return columns, then the weights by name."""
        df = small.frontier.to_polars()
        assert df.columns == ["lambda", "return", "volatility", "variance", "sharpe", "A", "B", "C"]
        np.testing.assert_allclose(df.select(["A", "B", "C"]).to_numpy(), small.frontier.weights)

    def test_lasso(self):
        """One row per breakpoint: lambda, then the coefficients by name."""
        x, y = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]), np.array([2.0, 1.0, 3.0])
        df = Lasso.problem(x, y).names(["age", "dose"]).trace().to_polars()
        assert df.columns == ["lambda", "age", "dose"]
        assert df["lambda"].to_list() == [5.0, 3.0, 0.0]

    def test_clashing_names(self):
        """A name that collides with a built-in column is refused."""
        frontier = CLA.problem(MEAN, COV).long_only().budget().names(["return", "B", "C"]).trace().frontier
        with pytest.raises(ValueError, match="clash"):
            frontier.to_polars()
        with pytest.raises(ValueError, match="clash"):
            Lasso(x=np.eye(2), y=np.ones(2), names=["lambda", "b"]).to_polars()

    def test_without_polars(self, small):
        """Without polars the export explains how to install it."""
        lasso = Lasso(x=np.eye(2), y=np.ones(2))
        with patch.dict(sys.modules, {"polars": None}):
            for call in (small.frontier.to_polars, lasso.to_polars):
                with pytest.raises(ImportError, match="cvxcla\\[polars\\]"):
                    call()
