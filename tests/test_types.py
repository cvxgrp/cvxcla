"""Tests for the types module.

This module tests the core data structures used in the Critical Line Algorithm:
- FrontierPoint: Represents a point on the efficient frontier
- TurningPoint: Represents a turning point on the efficient frontier
- Frontier: Represents the entire efficient frontier
"""

import itertools
import warnings

import numpy as np
import pytest

from cvxcla.types import Frontier, FrontierPoint, TurningPoint


class TestFrontierPoint:
    """Tests for the FrontierPoint class."""

    def test_fields_and_volatility(self):
        """A frontier point carries its return, variance and lambda; volatility is the root of the variance."""
        point = FrontierPoint(weights=np.array([0.5, 0.5]), expected_return=0.15, variance=0.0325, lamb=0.5)
        assert point.expected_return == 0.15
        assert point.variance == 0.0325
        assert point.volatility == pytest.approx(np.sqrt(0.0325))
        assert point.lamb == 0.5

    def test_sharpe_ratio(self):
        """The Sharpe ratio is return over volatility, and NaN where the volatility vanishes."""
        point = FrontierPoint(weights=np.ones(1), expected_return=0.1, variance=0.04)
        assert point.sharpe_ratio() == pytest.approx(0.5)
        assert np.isnan(FrontierPoint(weights=np.zeros(1), expected_return=0.0, variance=0.0).sharpe_ratio())

    def test_equality(self):
        """Points are equal field by field, weights element-wise, with NaN lambdas equal."""
        w = np.array([0.5, 0.5])
        a = FrontierPoint(weights=w, expected_return=0.15, variance=0.0325)
        assert a == FrontierPoint(weights=w.copy(), expected_return=0.15, variance=0.0325)
        assert a == FrontierPoint(weights=w, expected_return=0.15, variance=0.0325, lamb=np.nan)
        assert a != FrontierPoint(weights=np.array([0.4, 0.6]), expected_return=0.15, variance=0.0325)
        assert a != FrontierPoint(weights=np.array([0.5, 0.5, 0.0]), expected_return=0.15, variance=0.0325)
        assert a != FrontierPoint(weights=w, expected_return=0.16, variance=0.0325)
        assert a != FrontierPoint(weights=w, expected_return=0.15, variance=0.04)
        assert a != FrontierPoint(weights=w, expected_return=0.15, variance=0.0325, lamb=1.0)
        b = FrontierPoint(weights=w, expected_return=0.15, variance=0.0325, lamb=1.0)
        assert b == FrontierPoint(weights=w, expected_return=0.15, variance=0.0325, lamb=1.0)
        assert b != FrontierPoint(weights=w, expected_return=0.15, variance=0.0325, lamb=2.0)
        assert a != "a point"
        assert a.__eq__(w) is NotImplemented  # an array is not a point; numpy then compares element-wise
        assert a in [b, a]
        assert type(a == b) is bool
        assert type(a == FrontierPoint(weights=w, expected_return=np.float64(0.15), variance=0.0325)) is bool

    def test_not_hashable(self):
        """A point holds a mutable array, so it cannot be hashed."""
        with pytest.raises(TypeError, match="unhashable"):
            hash(FrontierPoint(weights=np.ones(1), expected_return=0.1, variance=0.04))

    def test_lookups_agree(self):
        """Two routes to the same portfolio give equal points."""
        mean = np.array([0.1, 0.2])
        frontier = Frontier(mean=mean, covariance=np.diag([0.04, 0.09]), frontier=[np.array([0.0, 1.0])])
        assert frontier.max_sharpe() == frontier.max_sharpe(rf=0.0)
        assert frontier.at_return(0.2) == next(iter(frontier))

    def test_lambda_defaults_to_nan(self):
        """Without a lambda, the point records it as unknown."""
        assert np.isnan(FrontierPoint(weights=np.array([1.0]), expected_return=0.1, variance=0.04).lamb)

    def test_rounding_below_zero_variance(self):
        """A variance a rounding error below zero gives volatility 0, not NaN."""
        assert FrontierPoint(weights=np.zeros(2), expected_return=0.0, variance=-1e-18).volatility == 0.0

    def test_scored_by_the_frontier(self):
        """A frontier scores each of its points against its own mean and covariance."""
        mean = np.array([0.1, 0.2])
        covariance = np.array([[0.04, 0.01], [0.01, 0.09]])
        frontier = Frontier(mean=mean, covariance=covariance, frontier=[np.array([0.6, 0.4])])
        (point,) = frontier
        assert np.isclose(point.expected_return, 0.6 * 0.1 + 0.4 * 0.2)
        assert np.isclose(point.variance, 0.6**2 * 0.04 + 2 * 0.6 * 0.4 * 0.01 + 0.4**2 * 0.09)
        assert np.isnan(point.lamb)

    def test_frontier_accepts_scored_points(self):
        """Points of one frontier rebuild it, rescored against the new frontier's data."""
        mean = np.array([0.1, 0.2])
        covariance = np.diag([0.04, 0.09])
        first = Frontier(mean=mean, covariance=covariance, frontier=[np.array([0.5, 0.5])])
        second = Frontier(mean=2 * mean, covariance=covariance, frontier=list(first))
        assert np.isclose(second.returns[0], 2 * first.returns[0])


class TestTurningPoint:
    """Tests for the TurningPoint class."""

    def test_turning_point_creation(self):
        """Test creating a turning point with free and blocked assets."""
        weights = np.array([0.3, 0.3, 0.4])
        free = np.array([True, False, True])
        tp = TurningPoint(weights=weights, free=free, lamb=0.5)
        assert np.allclose(np.sum(tp.weights), 1.0)
        assert np.array_equal(tp.free, free)
        assert tp.lamb == 0.5

    def test_free_indices(self):
        """Test getting indices of free assets."""
        weights = np.array([0.3, 0.3, 0.4])
        free = np.array([True, False, True])
        tp = TurningPoint(weights=weights, free=free)
        free_idx = tp.free_indices
        assert np.array_equal(free_idx, np.array([0, 2]))

    def test_blocked_indices(self):
        """Test getting indices of blocked assets."""
        weights = np.array([0.3, 0.3, 0.4])
        free = np.array([True, False, True])
        tp = TurningPoint(weights=weights, free=free)
        blocked_idx = tp.blocked_indices
        assert np.array_equal(blocked_idx, np.array([1]))

    def test_default_lambda(self):
        """Test that default lambda is infinity."""
        weights = np.array([1.0])
        free = np.array([True])
        tp = TurningPoint(weights=weights, free=free)
        assert tp.lamb == np.inf


class TestFrontier:
    """Tests for the Frontier class."""

    @pytest.fixture
    def sample_frontier(self):
        """Create a sample frontier for testing."""
        mean = np.array([0.1, 0.15, 0.2])
        covariance = np.array([[0.04, 0.01, 0.0], [0.01, 0.09, 0.01], [0.0, 0.01, 0.16]])
        points = [
            np.array([0.2, 0.3, 0.5]),
            np.array([0.3, 0.4, 0.3]),
            np.array([0.5, 0.3, 0.2]),
        ]
        return Frontier(mean=mean, covariance=covariance, frontier=points)

    def test_frontier_creation(self, sample_frontier):
        """Test creating a frontier object."""
        assert len(sample_frontier) == 3
        assert sample_frontier.mean.shape == (3,)
        assert sample_frontier.covariance.shape == (3, 3)

    def test_frontier_iteration(self, sample_frontier):
        """Test iterating over frontier points."""
        points = list(sample_frontier)
        assert len(points) == 3
        for point in points:
            assert isinstance(point, FrontierPoint)

    def test_weights_property(self, sample_frontier):
        """Test weights matrix property."""
        weights_matrix = sample_frontier.weights
        assert weights_matrix.shape == (3, 3)  # 3 points, 3 assets each
        assert np.allclose(np.sum(weights_matrix, axis=1), 1.0)

    def test_returns_property(self, sample_frontier):
        """Test expected returns property."""
        returns = sample_frontier.returns
        assert returns.shape == (3,)
        # Returns should be computed as mean @ weights.T for each point
        for i, point in enumerate(sample_frontier):
            expected = sample_frontier.mean @ point.weights
            assert np.isclose(returns[i], expected)

    def test_variance_property(self, sample_frontier):
        """Test variance property."""
        variances = sample_frontier.variance
        assert variances.shape == (3,)
        assert np.all(variances >= 0)  # Variance should be non-negative

    def test_volatility_property(self, sample_frontier):
        """Test volatility property."""
        volatility = sample_frontier.volatility
        variance = sample_frontier.variance
        assert np.allclose(volatility, np.sqrt(variance))

    def test_sharpe_ratio_property(self, sample_frontier):
        """Test Sharpe ratio property."""
        sharpe = sample_frontier.sharpe_ratio()
        expected = sample_frontier.returns / sample_frontier.volatility
        assert np.allclose(sharpe, expected)

    def test_interpolate(self, sample_frontier):
        """Test frontier interpolation."""
        interpolated = sample_frontier.interpolate(num=10)
        # Should have more points after interpolation
        assert len(interpolated) > len(sample_frontier)
        # All interpolated points should have valid weights
        for point in interpolated:
            assert np.isclose(np.sum(point.weights), 1.0)

    def test_max_sharpe(self, sample_frontier):
        """Test computation of maximum Sharpe ratio."""
        best = sample_frontier.max_sharpe()
        max_sr, max_weights = best.sharpe_ratio(), best.weights
        assert isinstance(max_sr, float)
        assert max_weights.shape == (3,)
        assert np.isclose(np.sum(max_weights), 1.0)
        # Max Sharpe should be at least as good as any discrete point
        assert max_sr >= np.max(sample_frontier.sharpe_ratio()) - 1e-6

    def test_empty_frontier(self):
        """Test creating an empty frontier."""
        mean = np.array([0.1, 0.2])
        covariance = np.eye(2)
        frontier = Frontier(mean=mean, covariance=covariance, frontier=[])
        assert len(frontier) == 0

    def test_max_sharpe_edge_case_single_point(self):
        """Test max Sharpe with only one point on frontier."""
        mean = np.array([0.1, 0.15, 0.2])
        covariance = np.array([[0.04, 0.01, 0.0], [0.01, 0.09, 0.01], [0.0, 0.01, 0.16]])
        points = [np.array([0.3, 0.4, 0.3])]
        frontier = Frontier(mean=mean, covariance=covariance, frontier=points)

        best = frontier.max_sharpe()
        _max_sr, max_weights = best.sharpe_ratio(), best.weights
        # With only one point, should return that point
        assert np.allclose(max_weights, points[0], atol=1e-4)

    def test_max_sharpe_edge_case_two_points(self):
        """Test max Sharpe with exactly two points on frontier."""
        mean = np.array([0.1, 0.15, 0.2])
        covariance = np.array([[0.04, 0.01, 0.0], [0.01, 0.09, 0.01], [0.0, 0.01, 0.16]])
        points = [
            np.array([0.2, 0.3, 0.5]),
            np.array([0.5, 0.3, 0.2]),
        ]
        frontier = Frontier(mean=mean, covariance=covariance, frontier=points)

        best = frontier.max_sharpe()
        max_sr, max_weights = best.sharpe_ratio(), best.weights
        assert isinstance(max_sr, float)
        assert np.isclose(np.sum(max_weights), 1.0)

    def test_plot_with_variance(self):
        """Test plotting with variance on x-axis."""
        pytest.importorskip("plotly")
        mean = np.array([0.1, 0.15, 0.2])
        covariance = np.array([[0.04, 0.01, 0.0], [0.01, 0.09, 0.01], [0.0, 0.01, 0.16]])
        points = [
            np.array([0.2, 0.3, 0.5]),
            np.array([0.3, 0.4, 0.3]),
        ]
        frontier = Frontier(mean=mean, covariance=covariance, frontier=points)

        fig = frontier.plot(volatility=False, markers=True)
        assert fig is not None
        # Check that the figure has the expected properties
        assert len(fig.data) > 0

    def test_plot_with_volatility(self):
        """Test plotting with volatility on x-axis."""
        pytest.importorskip("plotly")
        mean = np.array([0.1, 0.15, 0.2])
        covariance = np.array([[0.04, 0.01, 0.0], [0.01, 0.09, 0.01], [0.0, 0.01, 0.16]])
        points = [
            np.array([0.2, 0.3, 0.5]),
            np.array([0.3, 0.4, 0.3]),
        ]
        frontier = Frontier(mean=mean, covariance=covariance, frontier=points)

        fig = frontier.plot(volatility=True, markers=False)
        assert fig is not None
        assert len(fig.data) > 0

    def test_max_sharpe_not_at_last_point(self):
        """Test max Sharpe when the maximum is not at the last point.

        The continuous maximum then lies on the first segment.
        """
        # Create a frontier where max Sharpe is at the first point
        # Use high return, low variance for first point
        mean = np.array([0.3, 0.15, 0.1])  # First asset has highest return
        # Low variance for first asset
        covariance = np.array([[0.01, 0.001, 0.0], [0.001, 0.09, 0.01], [0.0, 0.01, 0.16]])

        # Create points with first having most of high-return, low-variance asset
        points = [
            np.array([0.6, 0.2, 0.2]),  # Should have highest Sharpe
            np.array([0.3, 0.4, 0.3]),
            np.array([0.2, 0.3, 0.5]),  # Low Sharpe
        ]
        frontier = Frontier(mean=mean, covariance=covariance, frontier=points)

        # Verify max Sharpe is at first point (index 0)
        sr_position = np.argmax(frontier.sharpe_ratio())
        assert sr_position == 0, f"Expected max Sharpe at position 0, got {sr_position}"

        # The first segment must be searched even though it starts the frontier
        best = frontier.max_sharpe()
        max_sr, max_weights = best.sharpe_ratio(), best.weights
        assert isinstance(max_sr, float)
        assert np.isclose(np.sum(max_weights), 1.0)
        # Max Sharpe should be at least as good as the discrete maximum
        assert max_sr >= np.max(frontier.sharpe_ratio()) - 1e-6


class TestFrontierMutationHardening:
    """Targeted tests pinning behaviour that mutation testing flagged as unguarded."""

    @pytest.fixture
    def mean_cov(self):
        """A well-conditioned 3-asset mean/covariance pair."""
        mean = np.array([0.10, 0.15, 0.20])
        covariance = np.array([[0.04, 0.01, 0.0], [0.01, 0.09, 0.01], [0.0, 0.01, 0.16]])
        return mean, covariance

    def test_frontier_is_frozen(self, mean_cov):
        """Frontier is an immutable (frozen) dataclass."""
        import dataclasses

        mean, covariance = mean_cov
        frontier = Frontier(mean=mean, covariance=covariance, frontier=[])
        with pytest.raises(dataclasses.FrozenInstanceError):
            frontier.mean = np.zeros(3)

    def test_frontier_defaults_to_empty_list(self, mean_cov):
        """Omitting ``frontier`` yields an empty, iterable list (not None)."""
        mean, covariance = mean_cov
        frontier = Frontier(mean=mean, covariance=covariance)
        assert len(frontier) == 0
        assert list(frontier) == []

    def test_interpolate_point_count_two_points(self, mean_cov):
        """interpolate() yields the first point plus num-1 points per segment (one segment here)."""
        mean, covariance = mean_cov
        points = [
            np.array([0.2, 0.3, 0.5]),
            np.array([0.5, 0.3, 0.2]),
        ]
        frontier = Frontier(mean=mean, covariance=covariance, frontier=points)
        # The first point, then linspace(0, 1, num) without lamb == 0 for each pair.
        assert len(frontier.interpolate()) == 100  # default num=100
        assert len(frontier.interpolate(num=10)) == 10

    def test_interpolate_point_count_three_points(self, mean_cov):
        """Three points -> two adjacent segments -> 1 + 2*(num-1) interpolated points.

        Pins the adjacent-pair slicing ``zip(weights[0:-1], weights[1:])``.
        """
        mean, covariance = mean_cov
        points = [
            np.array([0.2, 0.3, 0.5]),
            np.array([0.3, 0.4, 0.3]),
            np.array([0.5, 0.3, 0.2]),
        ]
        frontier = Frontier(mean=mean, covariance=covariance, frontier=points)
        assert len(frontier.interpolate(num=100)) == 199

    def test_interpolate_keeps_both_ends(self, mean_cov):
        """The interpolated frontier starts at the first and ends at the last point."""
        mean, covariance = mean_cov
        points = [
            np.array([0.2, 0.3, 0.5]),
            np.array([0.3, 0.4, 0.3]),
            np.array([0.5, 0.3, 0.2]),
        ]
        frontier = Frontier(mean=mean, covariance=covariance, frontier=points)
        dense = frontier.interpolate(num=7)
        assert np.allclose(dense.weights[0], points[0])
        assert np.allclose(dense.weights[-1], points[-1])

    def test_interpolate_empty_frontier(self, mean_cov):
        """An empty frontier interpolates to an empty frontier."""
        mean, covariance = mean_cov
        assert len(Frontier(mean=mean, covariance=covariance).interpolate()) == 0

    def test_interpolated_weights_are_convex_combinations(self, mean_cov):
        """Every interpolated weight lies between the two endpoint weights.

        Pins lamb in (0, 1]: a wider lambda range (e.g. [0, 2]) would push
        weights outside the convex hull of the two adjacent points.
        """
        mean, covariance = mean_cov
        w0 = np.array([0.2, 0.3, 0.5])
        w1 = np.array([0.5, 0.3, 0.2])
        frontier = Frontier(
            mean=mean,
            covariance=covariance,
            frontier=[w0, w1],
        )
        lo = np.minimum(w0, w1)
        hi = np.maximum(w0, w1)
        for point in frontier.interpolate(num=50):
            assert np.all(point.weights >= lo - 1e-9)
            assert np.all(point.weights <= hi + 1e-9)

    def test_max_sharpe_ratio_matches_weights(self, mean_cov):
        """The returned Sharpe ratio equals the true Sharpe of the returned weights.

        This pins the entire ``neg_sharpe`` objective (the convex-combination
        formula and the -returns/sqrt(var) expression): a corrupted objective
        makes the reported ratio inconsistent with the weights it returns.
        """
        mean, covariance = mean_cov
        points = [
            np.array([0.2, 0.3, 0.5]),
            np.array([0.3, 0.4, 0.3]),
            np.array([0.5, 0.3, 0.2]),
        ]
        frontier = Frontier(mean=mean, covariance=covariance, frontier=points)

        best = frontier.max_sharpe()
        max_sr, w = best.sharpe_ratio(), best.weights
        true_sr = float(mean @ w) / np.sqrt(float(w @ covariance @ w))
        assert np.isclose(max_sr, true_sr, atol=1e-8)
        # And it must be a genuine maximum: no fine-grained convex combination of
        # adjacent points beats it.
        best = max(np.max(frontier.sharpe_ratio()), max_sr)
        for wl, wr in zip(frontier.weights[:-1], frontier.weights[1:], strict=False):
            for t in np.linspace(0.0, 1.0, 50):
                wt = t * wl + (1 - t) * wr
                sr = float(mean @ wt) / np.sqrt(float(wt @ covariance @ wt))
                best = max(best, sr)
        assert max_sr >= best - 1e-4


class TestMaxSharpeNeighbourSelection:
    """max_sharpe must find the continuous optimum wherever it lies.

    Each frontier places the true (continuous) maximum-Sharpe portfolio inside a
    specific segment next to the discrete argmax -- on its right, at the right
    end, and on its left. Missing that segment returns a strictly worse ratio, so
    asserting that max_sharpe attains the global optimum pins the segment scan.
    """

    @staticmethod
    def _global_max_sharpe(frontier, mean, covariance, n=400):
        """Brute-force the best Sharpe ratio over every adjacent segment."""
        weights = frontier.weights
        best = -np.inf
        for w_a, w_b in itertools.pairwise(weights):
            for t in np.linspace(0.0, 1.0, n):
                w = t * w_a + (1 - t) * w_b
                sr = float(mean @ w) / np.sqrt(float(w @ covariance @ w))
                best = max(best, sr)
        return best

    @pytest.mark.parametrize(
        ("mean", "diag", "weights"),
        [
            # argmax=2, len=5, optimum in segment (2, 3): pins the right neighbour
            # (right = sr+1, not sr-1 / sr+2).
            (
                [0.05, 0.20, 0.21, 0.10, 0.08],
                [0.02, 0.05, 0.20, 0.10, 0.30],
                [[1, 0, 0, 0, 0], [0, 0.5, 0.5, 0, 0], [0, 0.7, 0.3, 0, 0], [0, 0.2, 0, 0.8, 0], [0, 0, 0, 0, 1]],
            ),
            # argmax=2=len-2, len=4, optimum in the final segment: pins the right
            # clamp (len-1, not len-2).
            (
                [0.05, 0.20, 0.21, 0.10],
                [0.02, 0.05, 0.20, 0.10],
                [[1, 0, 0, 0], [0, 0.5, 0.5, 0], [0, 0.7, 0.3, 0], [0, 0.15, 0, 0.85]],
            ),
            # argmax=1, optimum in segment (0, 1): pins the left neighbour
            # (left = max(0, sr-1), and the sr-1 offset).
            (
                [0.10, 0.13, 0.04, 0.03],
                [0.04, 0.05, 0.25, 0.40],
                [[0.85, 0.15, 0, 0], [0.35, 0.65, 0, 0], [0, 0.4, 0.6, 0], [0, 0, 0, 1]],
            ),
        ],
    )
    def test_max_sharpe_attains_global_optimum(self, mean, diag, weights):
        """max_sharpe equals the brute-force global optimum over adjacent segments."""
        mean = np.array(mean)
        covariance = np.diag(diag)
        frontier = Frontier(
            mean=mean,
            covariance=covariance,
            frontier=[np.array(w, dtype=float) for w in weights],
        )
        best = frontier.max_sharpe()
        max_sr = best.sharpe_ratio()
        expected = self._global_max_sharpe(frontier, mean, covariance)
        assert np.isclose(max_sr, expected, atol=1e-3)


class TestRiskFreeRate:
    """The tangency portfolio for a risk-free rate maximises the excess-return Sharpe ratio."""

    @pytest.fixture
    def traced(self):
        """A long-only, fully invested frontier with several segments."""
        from cvxcla import CLA

        rng = np.random.default_rng(1)
        f = rng.standard_normal((40, 6))
        mean = 0.02 + 0.1 * rng.random(6)
        return CLA.problem(mean, f.T @ f / 40 + 0.01 * np.eye(6)).long_only().budget().trace().frontier

    @staticmethod
    def _brute(frontier, rf, n=2001):
        """Best excess-return Sharpe ratio over a fine sampling of every segment."""
        best = -np.inf
        for w0, w1 in itertools.pairwise(frontier.weights):
            for t in np.linspace(0.0, 1.0, n):
                w = (1 - t) * w0 + t * w1
                best = max(best, float((frontier.mean - rf) @ w) / np.sqrt(float(w @ frontier.covariance @ w)))
        return best

    @pytest.mark.parametrize("rf", [0.0, 0.01, 0.03])
    def test_attains_the_optimum(self, traced, rf):
        """max_sharpe(rf) is at least as good as every sampled frontier portfolio, and exact."""
        best = traced.max_sharpe(rf)
        assert best.sharpe_ratio(rf) >= self._brute(traced, rf) - 1e-12
        assert best.sharpe_ratio(rf) == pytest.approx((best.expected_return - rf) / best.volatility)

    def test_tangency_moves_up_the_frontier(self, traced):
        """A higher risk-free rate moves the tangency portfolio towards more return and risk."""
        points = [traced.max_sharpe(rf) for rf in (0.0, 0.01, 0.03)]
        returns = [p.expected_return for p in points]
        assert returns == sorted(returns)
        assert points[-1].volatility > points[0].volatility

    def test_vector_and_tables_follow_the_rate(self, traced):
        """The Sharpe vector, the summary and the polars frame all score against rf; the points do not move."""
        rf = 0.03
        expected = [(p.expected_return - rf) / p.volatility for p in traced]
        np.testing.assert_allclose(traced.sharpe_ratio(rf), expected)
        assert np.all(traced.sharpe_ratio(rf) < traced.sharpe_ratio())
        assert traced.max_sharpe(rf).sharpe_ratio(rf) >= traced.sharpe_ratio(rf).max()
        assert traced.summary(rf) != traced.summary()
        assert traced.summary(rf).splitlines()[0] == traced.summary().splitlines()[0]
        pytest.importorskip("polars")
        np.testing.assert_allclose(traced.to_polars(rf)["sharpe"].to_numpy(), expected)
        np.testing.assert_allclose(traced.to_polars(rf)["return"].to_numpy(), traced.returns)

    def test_uninvested_capital_earns_the_rate(self):
        """The excess return is (mean - rf)^T w: a dollar-neutral portfolio is unaffected by rf."""
        point = FrontierPoint(weights=np.array([1.0, -1.0]), expected_return=0.05, variance=0.01)
        assert point.sharpe_ratio(0.03) == point.sharpe_ratio() == pytest.approx(0.5)
        half = FrontierPoint(weights=np.array([0.5, 0.0]), expected_return=0.05, variance=0.01)
        assert half.sharpe_ratio(0.04) == pytest.approx((0.05 - 0.5 * 0.04) / 0.1)

    def test_rate_at_the_minimum_variance_return_warns(self, traced):
        """At or above the minimum-variance return the tangency is off the frontier, and that is said."""
        threshold = traced.min_variance.expected_return
        with pytest.warns(UserWarning, match="at or above the return of the minimum-variance portfolio"):
            best = traced.max_sharpe(threshold + 1e-3)
        assert best.sharpe_ratio(threshold + 1e-3) > 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            traced.max_sharpe(threshold - 1e-3)

    def test_one_warning_when_nothing_beats_the_rate(self, traced):
        """With no positive excess return anywhere, only that warning is raised."""
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            traced.max_sharpe(1.0)
        assert [str(w.message).split(";")[0] for w in record] == [
            "No frontier portfolio has a positive expected return over the risk-free rate"
        ]

    def test_zero_variance_end_does_not_warn(self):
        """A frontier ending at zero variance has no meaningful threshold, so no warning."""
        frontier = Frontier(
            mean=np.array([0.1, 0.2]),
            covariance=np.diag([0.04, 0.09]),
            frontier=[np.array([-1.0, 1.0]), np.array([0.0, 0.0])],  # dollar-neutral, return 0.1 down to 0
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            frontier.max_sharpe(0.05)

    def test_rate_above_every_return_warns(self, traced):
        """A risk-free rate above every frontier return leaves no positive excess return."""
        with pytest.warns(UserWarning, match="over the risk-free rate"):
            traced.max_sharpe(1.0)


class TestPlotFigure:
    """Pin the figure configuration produced by Frontier.plot()."""

    @pytest.fixture
    def frontier(self):
        """A small frontier with distinct variance/volatility values."""
        mean = np.array([0.10, 0.15, 0.20])
        covariance = np.array([[0.04, 0.01, 0.0], [0.01, 0.09, 0.01], [0.0, 0.01, 0.16]])
        points = [
            np.array([0.2, 0.3, 0.5]),
            np.array([0.5, 0.3, 0.2]),
        ]
        return Frontier(mean=mean, covariance=covariance, frontier=points)

    def test_plot_defaults(self, frontier):
        """Default plot: variance x-axis, the interpolated curve, and the turning points."""
        pytest.importorskip("plotly")
        fig = frontier.plot()

        assert fig.layout.xaxis.title.text == "Expected variance"
        assert fig.layout.yaxis.title.text == "Expected Return"
        curve, turning = fig.data
        assert curve.name == "Efficient Frontier"
        assert curve.mode == "lines"
        dense = frontier.interpolate(num=50)
        assert np.allclose(np.asarray(curve.x), dense.variance)
        assert np.allclose(np.asarray(curve.y), dense.returns)
        assert turning.name == "Turning points"
        assert turning.mode == "markers"
        assert np.allclose(np.asarray(turning.x), frontier.variance)
        assert np.allclose(np.asarray(turning.y), frontier.returns)

    def test_plot_volatility_axis(self, frontier):
        """volatility=True switches the x-axis title and data to volatility."""
        pytest.importorskip("plotly")
        fig = frontier.plot(volatility=True, num=11)

        assert fig.layout.xaxis.title.text == "Expected volatility"
        assert np.allclose(np.asarray(fig.data[0].x), frontier.interpolate(num=11).volatility)
        assert np.allclose(np.asarray(fig.data[1].x), frontier.volatility)

    def test_plot_without_markers(self, frontier):
        """markers=False draws the curve only."""
        pytest.importorskip("plotly")
        fig = frontier.plot(markers=False)

        assert len(fig.data) == 1
        assert fig.data[0].mode == "lines"

    @pytest.mark.parametrize("volatility", [False, True])
    def test_plot_curve_is_not_the_chord(self, frontier, volatility):
        """Between turning points the curve bends left of the straight chord.

        Variance is strictly convex along a segment (Sigma is positive definite and
        the weights differ), so the midpoint portfolio has a smaller variance and
        volatility than the chord's midpoint, at the same expected return.
        """
        pytest.importorskip("plotly")
        fig = frontier.plot(volatility=volatility, num=3)
        x = np.asarray(fig.data[0].x)
        y = np.asarray(fig.data[0].y)
        assert len(x) == 3
        assert np.isclose(y[1], 0.5 * (y[0] + y[2]))
        assert x[1] < 0.5 * (x[0] + x[2]) - 1e-6


class TestMaxSharpeDegenerate:
    """max_sharpe on frontiers with zero-variance points or no positive return (#919)."""

    @staticmethod
    def _brute_force(frontier, n=2001):
        """Best Sharpe ratio over a dense grid of every segment, skipping zero variance."""
        best = -np.inf
        for w_a, w_b in itertools.pairwise(frontier.weights):
            for t in np.linspace(0.0, 1.0, n):
                w = t * w_a + (1 - t) * w_b
                variance = float(w @ frontier.covariance @ w)
                if variance > 0:
                    best = max(best, float(frontier.mean @ w) / np.sqrt(variance))
        return best

    def test_dollar_neutral_frontier(self):
        """A dollar-neutral frontier ends at w = 0; the maximum elsewhere is still found."""
        from cvxcla import CLA

        rng = np.random.default_rng(0)
        n = 4
        f = rng.standard_normal((n, n))
        covariance = f @ f.T / n + 0.1 * np.eye(n)
        mean = np.array([0.3, 0.1, -0.1, -0.2])
        cla = CLA(
            mean=mean,
            covariance=covariance,
            lower_bounds=np.full(n, -1.0),
            upper_bounds=np.ones(n),
            a=np.ones((1, n)),
            b=np.zeros(1),
        )
        frontier = cla.frontier
        assert frontier.variance[-1] == 0.0
        ratios = frontier.sharpe_ratio()
        assert np.isnan(ratios[-1])
        assert np.all(np.isfinite(ratios[:-1]))

        best = frontier.max_sharpe()
        max_sr, weights = best.sharpe_ratio(), best.weights
        assert np.isfinite(max_sr)
        assert max_sr >= np.nanmax(ratios) - 1e-12
        assert np.isclose(max_sr, self._brute_force(frontier), atol=1e-6)
        assert np.isclose(float(mean @ weights) / np.sqrt(float(weights @ covariance @ weights)), max_sr)

    def test_zero_variance_point_inside_frontier(self):
        """A zero-variance point between two others neither wins nor poisons its segments."""
        mean = np.array([0.1, -0.05])
        covariance = np.diag([0.04, 0.09])
        points = [
            np.array([1.0, 0.0]),
            np.array([0.0, 0.0]),
            np.array([0.0, -1.0]),
        ]
        frontier = Frontier(mean=mean, covariance=covariance, frontier=points)
        best = frontier.max_sharpe()
        max_sr, weights = best.sharpe_ratio(), best.weights
        assert np.isclose(max_sr, 0.5)
        assert np.allclose(weights, [1.0, 0.0])

    def test_no_positive_variance_raises(self):
        """A frontier made only of zero-variance points has no Sharpe ratio."""
        frontier = Frontier(
            mean=np.array([0.1, 0.2]),
            covariance=np.eye(2),
            frontier=[np.zeros(2), np.zeros(2)],
        )
        with pytest.raises(ValueError, match="no frontier point has positive variance"):
            _ = frontier.max_sharpe()

    def test_no_positive_return_warns(self):
        """Without a positive expected return the result is the least negative ratio, with a warning."""
        from cvxcla import CLA

        mean = -np.array([0.1, 0.2, 0.3, 0.4])
        covariance = np.diag([0.04, 0.05, 0.06, 0.07])
        frontier = CLA.problem(mean, covariance).long_only().budget().trace().frontier
        with pytest.warns(UserWarning, match="No frontier portfolio has a positive expected return"):
            best = frontier.max_sharpe()
        max_sr = best.sharpe_ratio()
        assert max_sr < 0
        assert np.isclose(max_sr, self._brute_force(frontier), atol=1e-6)

    def test_positive_frontier_does_not_warn(self, recwarn):
        """An ordinary frontier raises no warning."""
        frontier = Frontier(
            mean=np.array([0.1, 0.2]),
            covariance=np.diag([0.04, 0.09]),
            frontier=[np.array([0.0, 1.0]), np.array([1.0, 0.0])],
        )
        _ = frontier.max_sharpe()
        _ = frontier.sharpe_ratio()
        assert not recwarn.list
