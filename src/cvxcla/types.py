"""Type definitions and classes for the Critical Line Algorithm.

This module defines the core data structures used in the Critical Line Algorithm:
- FrontierPoint: Represents a point on the efficient frontier.
- TurningPoint: Represents a turning point on the efficient frontier.
- Frontier: Represents the entire efficient frontier.

It also defines type aliases for commonly used types.
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import plotly.graph_objects as go
    import polars as pl

import numpy as np
from numpy.typing import NDArray

from ._frontier_math import (
    covariance_matvec,
    maximum_sharpe,
    minimum_variance,
    weights_at_lambda,
    weights_at_return,
    weights_at_volatility,
)
from ._frontier_view import frontier_figure, frontier_frame, summary_table
from ._labels import as_names, changes, labels, number, short_array
from .operators import CovarianceOperator


@dataclass(frozen=True)
class FrontierPoint:
    """A point on the efficient frontier.

    This class represents a portfolio on the efficient frontier, defined by its weights.
    It provides methods to compute the expected return and variance of the portfolio.

    Attributes:
        weights: Vector of portfolio weights for each asset.

    """

    weights: NDArray[np.float64]

    def __repr__(self) -> str:
        """Show the weights, eliding the middle of a long vector."""
        return f"FrontierPoint(weights={short_array(self.weights)})"

    def mean(self, mean: NDArray[np.float64]) -> float:
        """Compute the expected return of the portfolio.

        Args:
            mean: Vector of expected returns for each asset.

        Returns:
            The expected return of the portfolio.

        Examples:
            >>> import numpy as np
            >>> fp = FrontierPoint(weights=np.array([0.5, 0.5]))
            >>> fp.mean(np.array([0.1, 0.2]))
            0.15000000000000002

        """
        return float(mean.T @ self.weights)

    def variance(self, covariance: NDArray[np.float64] | CovarianceOperator) -> float:
        """Compute the expected variance of the portfolio.

        Args:
            covariance: Covariance matrix of asset returns, either as a dense
                matrix or as a ``CovarianceOperator`` backend.

        Returns:
            The expected variance of the portfolio.

        Examples:
            >>> import numpy as np
            >>> fp = FrontierPoint(weights=np.array([0.5, 0.5]))
            >>> covariance = np.array([[0.04, 0.0], [0.0, 0.09]])
            >>> fp.variance(covariance)
            0.0325

            A ``CovarianceOperator`` backend gives the same number without
            forming the matrix:

            >>> from cvxcla import DenseCovariance
            >>> fp.variance(DenseCovariance(covariance))
            0.0325

        """
        return float(self.weights.T @ covariance_matvec(covariance, self.weights))


@dataclass(frozen=True)
class TurningPoint(FrontierPoint):
    """Turning point.

    A turning point is a vector of weights, a lambda value, and a boolean vector
    indicating which assets are free. All assets that are not free are blocked.

    For problems with general inequality constraints ``G w <= h`` the turning
    point also records which inequality *rows* are active (held at equality
    ``g_i w = h_i``) via ``active_ineq``. These are the row analogue of the box
    active set: a free weight on a bound is a per-variable active constraint, an
    active inequality row is a per-row one. The default is an empty mask, so
    box-and-equality problems (and the LASSO path) are unaffected.

    A turning point traced by ``CLA`` also records the KKT multipliers: ``nu``
    (one entry per equality row of ``CLA.a``) and ``eta`` (one entry per row of
    ``G``, zero on the inactive rows), so that on the free assets

        ``Sigma w - q - lamb * mean + A^T nu + G^T eta = 0``,

    where ``q`` is the linear term of ``CLA(q=...)`` (zero by default).

    At ``lamb = inf`` the multipliers grow with ``lamb``, so their slopes
    ``nu / lamb`` and ``eta / lamb`` are recorded instead, and the identity reads
    ``-mean + A^T nu + G^T eta = 0`` on the free assets. Both default to empty
    arrays for a turning point built by hand. On a ``CLA(leverage=...)`` trace
    ``eta`` covers the rows of ``g`` only, so the gross-exposure cap's multiplier
    is not included.

    Examples:
        >>> import numpy as np
        >>> tp = TurningPoint(
        ...     weights=np.array([0.5, 0.5, 0.0]),
        ...     free=np.array([True, True, False]),
        ...     lamb=1.25,
        ... )
        >>> tp.free_indices
        array([0, 1])
        >>> tp.blocked_indices
        array([2])

        ``free`` and ``blocked`` partition the assets, so the two index sets are
        always complementary:

        >>> len(tp.free_indices) + len(tp.blocked_indices) == len(tp.weights)
        True
    """

    free: NDArray[np.bool_]
    lamb: float = np.inf
    active_ineq: NDArray[np.bool_] = field(default_factory=lambda: np.zeros(0, dtype=bool))
    nu: NDArray[np.float64] = field(default_factory=lambda: np.zeros(0))
    eta: NDArray[np.float64] = field(default_factory=lambda: np.zeros(0))

    def __repr__(self) -> str:
        """Show lambda, the free assets and the weights, eliding the middle of long vectors."""
        return (
            f"TurningPoint(lamb={number(self.lamb)}, free={short_array(self.free_indices)}, "
            f"weights={short_array(self.weights)})"
        )

    @property
    def free_indices(self) -> np.ndarray:
        """Returns the indices of the free assets."""
        return np.where(self.free)[0]

    @property
    def blocked_indices(self) -> np.ndarray:
        """Returns the indices of the blocked assets."""
        return np.where(~self.free)[0]


@dataclass(frozen=True)
class Frontier:
    """A frontier is a list of frontier points. Some of them might be turning points.

    The frontier owns the ``mean`` and ``covariance`` the points are scored
    against, so the risk/return properties below (``returns``, ``variance``,
    ``volatility``, ``sharpe_ratio``) are vectors with one entry per point, in
    frontier order -- from the maximum-return end towards minimum variance.

    Examples:
        >>> import numpy as np
        >>> mean = np.array([0.1, 0.2])
        >>> covariance = np.array([[0.04, 0.0], [0.0, 0.09]])
        >>> frontier = Frontier(
        ...     mean=mean,
        ...     covariance=covariance,
        ...     frontier=[
        ...         FrontierPoint(weights=np.array([0.0, 1.0])),
        ...         FrontierPoint(weights=np.array([1.0, 0.0])),
        ...     ],
        ... )
        >>> len(frontier)
        2
        >>> frontier.returns
        array([0.2, 0.1])
        >>> frontier.volatility
        array([0.3, 0.2])

        Usually you get one from a solved :class:`~cvxcla.cla.CLA` rather than
        by hand:

        >>> from cvxcla import CLA
        >>> solved = CLA.problem(mean, covariance).long_only().budget().trace()
        >>> isinstance(solved.frontier, Frontier)
        True
    """

    mean: NDArray[np.float64]
    covariance: NDArray[np.float64] | CovarianceOperator
    frontier: list[FrontierPoint] = field(default_factory=list)
    names: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        """Validate the optional asset names (one distinct name per asset).

        Raises:
            ValueError: If there is not one name per asset, or two names coincide.
        """
        object.__setattr__(self, "names", as_names(self.names, len(self.mean)))

    def __repr__(self) -> str:
        """Show the size of the frontier and the range of its returns and volatilities."""
        if not self.frontier:
            return f"Frontier(points=0, assets={len(self.mean)})"
        returns, volatility = self.returns, self.volatility
        return (
            f"Frontier(points={len(self)}, assets={len(self.mean)}, "
            f"return=[{number(returns.min())}, {number(returns.max())}], "
            f"volatility=[{number(volatility.min())}, {number(volatility.max())}])"
        )

    def interpolate(self, num: int = 100) -> Frontier:
        """Interpolate the frontier with additional points between existing points.

        The weights are linear in lambda between adjacent turning points, so convex
        combinations of the two are exactly the frontier portfolios in between. Their
        return and variance are not linear in each other (variance is quadratic along a
        segment), so a smooth plot of the frontier needs these points; straight lines
        between the turning points would lie to the right of the frontier.

        Args:
            num: The number of points per segment, both ends included. The result is
                 the first point followed by num-1 points for each adjacent pair, ending
                 with the last point.

        Returns:
            A new Frontier object with the interpolated points.

        Examples:
            >>> import numpy as np
            >>> frontier = Frontier(
            ...     mean=np.array([0.1, 0.2]),
            ...     covariance=np.array([[0.04, 0.0], [0.0, 0.09]]),
            ...     frontier=[
            ...         FrontierPoint(weights=np.array([0.0, 1.0])),
            ...         FrontierPoint(weights=np.array([1.0, 0.0])),
            ...     ],
            ... )
            >>> len(frontier.interpolate(num=10))
            10

            One adjacent pair yields ``num - 1`` points, and every interpolated
            point is a convex combination of its neighbours -- so a budget
            constraint satisfied at the turning points still holds between them:

            >>> dense = frontier.interpolate(num=10)
            >>> bool(np.allclose(dense.weights.sum(axis=1), 1.0))
            True

        """

        def _interpolate() -> Iterator[FrontierPoint]:
            """Yield the first point, then the interpolated points of each adjacent pair."""
            if len(self.frontier) > 0:
                yield FrontierPoint(weights=self.weights[0])
            for w_right, w_left in zip(self.weights[0:-1], self.weights[1:], strict=False):  # pragma: no mutate
                for lamb in np.linspace(0, 1, num):
                    if lamb > 0:
                        yield FrontierPoint(weights=lamb * w_left + (1 - lamb) * w_right)

        points = list(_interpolate())
        return Frontier(frontier=points, mean=self.mean, covariance=self.covariance, names=self.names)

    def __iter__(self) -> Iterator[FrontierPoint]:
        """Iterate over all frontier points."""
        yield from self.frontier

    def __len__(self) -> int:
        """Give number of frontier points."""
        return len(self.frontier)

    @property
    def weights(self) -> np.ndarray:
        """Matrix of weights. One row per point."""
        return np.array([point.weights for point in self])

    @property
    def returns(self) -> np.ndarray:
        """Vector of expected returns."""
        return np.array([point.mean(self.mean) for point in self])

    @property
    def variance(self) -> np.ndarray:
        """Vector of expected variances."""
        return np.array([point.variance(self.covariance) for point in self])

    @property
    def sharpe_ratio(self) -> np.ndarray:
        """Vector of expected Sharpe ratios.

        The ratio is undefined at a zero-variance point (``w = 0`` at the end of a
        dollar-neutral frontier, say) and is NaN there, without a warning.
        """
        returns = self.returns
        volatility = self.volatility
        ratios: np.ndarray = np.full_like(returns, np.nan)
        np.divide(returns, volatility, out=ratios, where=volatility > 0)
        return ratios

    @property
    def volatility(self) -> np.ndarray:
        """Vector of expected volatilities."""
        vol: np.ndarray = np.sqrt(self.variance)
        return vol

    @property
    def max_sharpe(self) -> tuple[float, np.ndarray]:
        """Maximal Sharpe ratio on the frontier.

        The frontier is piecewise affine in the weights, and on each segment the
        Sharpe ratio has a closed-form maximiser (see :func:`cvxcla._frontier_math.segment_max_sharpe`).
        Every segment is scanned, so the result is the exact maximum over the whole
        frontier and relies on no unimodality argument. Points of zero variance,
        where the ratio is undefined, are skipped.

        Returns:
            Tuple of maximal Sharpe ratio and the weights to achieve it

        Raises:
            ValueError: If no point of the frontier has positive variance.

        Warns:
            UserWarning: If the maximum is not positive -- no frontier portfolio
                has a positive expected return, so the result is the least negative
                ratio rather than a meaningful tangency portfolio.

        Examples:
            >>> import numpy as np
            >>> frontier = Frontier(
            ...     mean=np.array([0.1, 0.2]),
            ...     covariance=np.array([[0.04, 0.0], [0.0, 0.09]]),
            ...     frontier=[
            ...         FrontierPoint(weights=np.array([0.0, 1.0])),
            ...         FrontierPoint(weights=np.array([1.0, 0.0])),
            ...     ],
            ... )
            >>> sharpe, weights = frontier.max_sharpe
            >>> float(np.round(sharpe, 6))
            0.833333
            >>> bool(np.allclose(weights, [0.529412, 0.470588], atol=1e-6))
            True

            The continuous optimum sits *between* two turning points, so it
            beats every discrete point on the frontier -- which is the reason
            this is not simply ``argmax(sharpe_ratio)``:

            >>> bool(sharpe > frontier.sharpe_ratio.max())
            True

        """
        sharpe, best = maximum_sharpe(self.mean, self.covariance, self.weights, self.sharpe_ratio)
        if sharpe <= 0.0:
            warnings.warn(
                f"No frontier portfolio has a positive expected return; the maximum Sharpe ratio is {sharpe:.6g}",
                UserWarning,
                stacklevel=2,
            )
        return sharpe, best

    @property
    def lambdas(self) -> np.ndarray:
        """Vector of the ``lambda`` of each point, NaN for a point that is not a turning point.

        A frontier taken from a solved :class:`~cvxcla.cla.CLA` holds its turning points,
        from ``lambda = inf`` (maximum return) down to the end of the trace; an
        interpolated frontier holds plain points and has no ``lambda``.
        """
        return np.array([point.lamb if isinstance(point, TurningPoint) else np.nan for point in self], dtype=float)

    @property
    def labels(self) -> tuple[str, ...]:
        """The asset names, or the indices ``"0"``, ``"1"``, ... when the frontier has none."""
        return labels(self.names, len(self.mean))

    def summary(self) -> str:
        """Tabulate the frontier: one row per point, with what changes at each turning point.

        The columns are ``lambda``, the expected ``return``, ``volatility`` and Sharpe
        ratio, the number of assets ``held`` (non-zero weight) and, at a turning point,
        the ``change`` that makes it one: ``+x`` when asset ``x`` leaves its bound (it
        is free on the segment below), ``-x`` when it reaches one, and ``+g[i]`` or
        ``-g[i]`` when inequality row ``i`` starts or stops binding. Assets are named by
        :attr:`labels`.

        Returns:
            The table as text, ready to ``print``.

        Examples:
            >>> import numpy as np
            >>> from cvxcla import CLA
            >>> mean = np.array([0.10, 0.20, 0.15])
            >>> covariance = np.diag([0.04, 0.09, 0.0625])
            >>> cla = CLA.problem(mean, covariance).long_only().budget().names(["A", "B", "C"]).trace()
            >>> print(cla.frontier.summary())
            Efficient frontier: 4 points, 3 assets
            #    lambda    return  volatility    sharpe  held  change
            0       inf       0.2         0.3  0.666667     1
            1       1.8       0.2         0.3  0.666667     1  +C
            2  0.523256   0.17907    0.203405  0.880359     2  +A
            3         0  0.136674    0.138527  0.986621     3
        """
        weights = self.weights
        held = (np.abs(weights) > 1e-12 * max(1.0, float(np.abs(weights).max(initial=0.0)))).sum(axis=1)
        columns = (self.lambdas, self.returns, self.volatility, self.sharpe_ratio)
        return summary_table(len(self.mean), columns, held, self._changes())

    def _changes(self) -> list[str]:
        """What makes each point a turning point, ``""`` where its predecessor is not one."""
        moved_at = [""]
        for previous, point in itertools.pairwise(self.frontier):
            moved: list[str] = []
            if isinstance(point, TurningPoint) and isinstance(previous, TurningPoint):
                moved = changes(previous.free, point.free, self.labels)
                if previous.active_ineq.shape == point.active_ineq.shape:
                    rows_named = [f"[{i}]" for i in range(point.active_ineq.shape[0])]
                    moved += changes(previous.active_ineq, point.active_ineq, rows_named, prefix="g")
            moved_at.append(" ".join(moved))
        return moved_at[: len(self.frontier)]

    def _require_points(self) -> None:
        """Refuse an empty frontier, which has no portfolio to return."""
        if not self.frontier:
            msg = "The frontier has no points"
            raise ValueError(msg)

    def _portfolio(self, weights: np.ndarray) -> tuple[float, float, np.ndarray]:
        """Score ``weights`` as ``(expected return, volatility, weights)``, the shape every ``at_*`` lookup returns."""
        variance = float(weights @ covariance_matvec(self.covariance, weights))
        return float(self.mean @ weights), float(np.sqrt(max(variance, 0.0))), weights

    def at_return(self, target: float) -> tuple[float, float, np.ndarray]:
        """Return the frontier portfolio with expected return ``target``.

        The weights are affine along each segment between turning points, and so is
        the expected return, so the portfolio is found exactly on the segment whose
        returns bracket ``target``. Along a traced frontier the return falls
        monotonically from the maximum-return end, so the answer is unique.

        Args:
            target: The expected return, between the frontier's smallest and largest.

        Returns:
            Tuple of the portfolio's expected return, its volatility and its weights.

        Raises:
            ValueError: If the frontier is empty or ``target`` is outside its range of returns.

        Examples:
            >>> import numpy as np
            >>> from cvxcla import CLA
            >>> mean = np.array([0.10, 0.20, 0.15])
            >>> covariance = np.diag([0.04, 0.09, 0.0625])
            >>> frontier = CLA.problem(mean, covariance).long_only().budget().trace().frontier
            >>> ret, vol, w = frontier.at_return(0.15)
            >>> round(ret, 12)
            0.15
            >>> bool(np.isclose(vol, np.sqrt(w @ covariance @ w)))
            True
        """
        self._require_points()
        return self._portfolio(weights_at_return(self.weights, self.returns, target))

    def at_volatility(self, target: float) -> tuple[float, float, np.ndarray]:
        """Return the frontier portfolio with volatility ``target``.

        Along each segment the variance is quadratic in the position, so the
        portfolio is found exactly by solving that quadratic. Segments are searched
        from the maximum-return end, so when several frontier portfolios share a
        volatility (only possible off an efficient frontier, such as a ``CLA(q=...)``
        trace) the one with the highest return is returned.

        Args:
            target: The volatility (standard deviation), between the frontier's
                smallest and largest.

        Returns:
            Tuple of the portfolio's expected return, its volatility and its weights.

        Raises:
            ValueError: If the frontier is empty or ``target`` is outside its range of volatilities.

        Examples:
            >>> import numpy as np
            >>> from cvxcla import CLA
            >>> mean = np.array([0.10, 0.20, 0.15])
            >>> covariance = np.diag([0.04, 0.09, 0.0625])
            >>> frontier = CLA.problem(mean, covariance).long_only().budget().trace().frontier
            >>> ret, vol, w = frontier.at_volatility(0.2)
            >>> round(vol, 12)
            0.2
            >>> bool(np.isclose(ret, mean @ w))
            True
        """
        self._require_points()
        lowest = float(np.sqrt(max(self.min_variance[0], 0.0)))
        return self._portfolio(weights_at_volatility(self.covariance, self.weights, self.volatility, lowest, target))

    def at_lambda(self, lamb: float) -> tuple[float, float, np.ndarray]:
        """Return the frontier portfolio at risk-aversion parameter ``lamb``.

        ``lambda`` is the weight on the expected return in ``w^T Sigma w / 2 - lambda
        mean^T w``; the weights are affine in ``lambda`` between turning points, so this
        is exact. The maximum-return vertex holds for every ``lambda`` at or above the
        first finite turning point.

        Args:
            lamb: A non-negative ``lambda`` within the traced range.

        Returns:
            Tuple of the portfolio's expected return, its volatility and its weights.

        Raises:
            ValueError: If the frontier has no turning points (an interpolated one), or
                ``lamb`` is outside the traced range.

        Examples:
            >>> import numpy as np
            >>> from cvxcla import CLA
            >>> mean = np.array([0.10, 0.20, 0.15])
            >>> covariance = np.diag([0.04, 0.09, 0.0625])
            >>> frontier = CLA.problem(mean, covariance).long_only().budget().trace().frontier
            >>> ret, vol, w = frontier.at_lambda(0.0)
            >>> bool(np.allclose(w, frontier.weights[-1]))
            True
            >>> bool(np.isclose(vol, frontier.volatility[-1]))
            True
        """
        self._require_points()
        return self._portfolio(weights_at_lambda(self.weights, self.lambdas, lamb))

    @property
    def min_variance(self) -> tuple[float, np.ndarray]:
        """Minimal variance on the frontier, and the weights that achieve it.

        Along each segment the variance is a convex quadratic, minimised in closed
        form; every segment is scanned. On a traced frontier the minimum is at its
        ``lambda = 0`` end; a ``CLA(q=...)`` or ``CLA(stop=...)`` trace can end
        elsewhere, which is why the whole frontier is searched.

        Returns:
            Tuple of the minimal variance and the weights to achieve it.

        Raises:
            ValueError: If the frontier is empty.

        Examples:
            >>> import numpy as np
            >>> from cvxcla import CLA
            >>> mean = np.array([0.10, 0.20, 0.15])
            >>> covariance = np.diag([0.04, 0.09, 0.0625])
            >>> frontier = CLA.problem(mean, covariance).long_only().budget().trace().frontier
            >>> variance, weights = frontier.min_variance
            >>> bool(np.isclose(variance, frontier.variance.min()))
            True
        """
        self._require_points()
        return minimum_variance(self.covariance, self.weights, self.variance)

    def to_polars(self) -> pl.DataFrame:
        """Return the frontier as a ``polars`` DataFrame, one row per point.

        The columns are ``lambda``, ``return``, ``volatility``, ``variance`` and
        ``sharpe``, followed by one column of weights per asset, named by
        :attr:`labels`.

        Returns:
            A ``polars.DataFrame``.

        Raises:
            ImportError: If ``polars`` is not installed (``pip install "cvxcla[polars]"``).
            ValueError: If an asset name clashes with one of the frontier's own columns.
        """
        columns: dict[str, np.ndarray] = {
            "lambda": self.lambdas,
            "return": self.returns,
            "volatility": self.volatility,
            "variance": self.variance,
            "sharpe": self.sharpe_ratio,
        }
        return frontier_frame(columns, self.weights.reshape(len(self), len(self.mean)), self.labels)

    def plot(self, volatility: bool = False, markers: bool = True, num: int = 50) -> go.Figure:
        """Plot the efficient frontier.

        Expected return goes on the y-axis and variance or volatility on the x-axis. The
        curve is drawn through ``num`` frontier portfolios per segment (see
        :meth:`interpolate`), not by straight lines between the turning points: along a
        segment the frontier is a parabola in (variance, return) and a hyperbola in
        (volatility, return).

        Args:
            volatility: If True, plot volatility (standard deviation) on the x-axis.
                       If False, plot variance on the x-axis.
            markers: If True, mark the turning points in a second trace.
            num: Points per segment for the curve, both ends included.

        Returns:
            A plotly Figure object that can be displayed or saved.

        """
        curve = self.interpolate(num=num)

        def x_of(frontier: Frontier) -> np.ndarray:
            return frontier.volatility if volatility else frontier.variance

        points = (x_of(self), self.returns) if markers else None
        return frontier_figure((x_of(curve), curve.returns), points, volatility)
