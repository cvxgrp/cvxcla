"""Type definitions and classes for the Critical Line Algorithm.

This module defines the core data structures used in the Critical Line Algorithm:
- FrontierPoint: A portfolio on the frontier, with its return, risk and lambda.
- TurningPoint: A turning point of the trace, as the solver records it.
- Frontier: The entire efficient frontier.

It also defines type aliases for commonly used types.
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import plotly.graph_objects as go
    import polars as pl

import numpy as np
from numpy.typing import NDArray

from ._frontier_math import (
    between,
    covariance_matvec,
    locate_lambda,
    locate_max_sharpe,
    locate_min_variance,
    locate_return,
    locate_volatility,
)
from ._frontier_view import frontier_figure, frontier_frame, summary_table
from ._labels import as_names, changes, labels, number, short_array
from .operators import CovarianceOperator


@dataclass(frozen=True)
class FrontierPoint:
    """A portfolio on the frontier, scored against the frontier's mean and covariance.

    A :class:`Frontier` yields these when iterated, and its ``at_return``,
    ``at_volatility`` and ``at_lambda`` lookups return one.

    Attributes:
        weights: Vector of portfolio weights for each asset.
        expected_return: The expected return ``mean^T w``.
        variance: The variance ``w^T Sigma w``.
        lamb: The ``lambda`` at which the portfolio is optimal, NaN when unknown
            (a point of an interpolated or hand-built frontier).

    Examples:
        >>> import numpy as np
        >>> from cvxcla import CLA
        >>> mean = np.array([0.10, 0.20, 0.15])
        >>> covariance = np.diag([0.04, 0.09, 0.0625])
        >>> frontier = CLA.problem(mean, covariance).long_only().budget().trace().frontier
        >>> point = frontier.at_volatility(0.2)
        >>> round(point.volatility, 12)
        0.2
        >>> bool(np.isclose(point.expected_return, mean @ point.weights))
        True
        >>> bool(0.0 < point.lamb < 1.8)
        True
    """

    weights: NDArray[np.float64]
    expected_return: float
    variance: float
    lamb: float = np.nan

    # The weights are a mutable array and NaN hashes by identity, so a point is not hashable.
    __hash__ = None  # type: ignore[assignment]

    def __eq__(self, other: object) -> bool:
        """Two points are equal when their weights, return, variance and ``lambda`` are.

        The weights are compared element-wise and the numbers exactly; a NaN ``lambda``
        (unknown) equals a NaN ``lambda``.

        Examples:
            >>> import numpy as np
            >>> a = FrontierPoint(weights=np.array([0.5, 0.5]), expected_return=0.15, variance=0.0325)
            >>> a == FrontierPoint(weights=np.array([0.5, 0.5]), expected_return=0.15, variance=0.0325)
            True
            >>> a == FrontierPoint(weights=np.array([0.5, 0.5]), expected_return=0.15, variance=0.0325, lamb=1.0)
            False
        """
        if not isinstance(other, FrontierPoint):
            return NotImplemented
        return bool(
            np.array_equal(self.weights, other.weights)
            and self.expected_return == other.expected_return
            and self.variance == other.variance
            and (self.lamb == other.lamb or (np.isnan(self.lamb) and np.isnan(other.lamb)))
        )

    def __repr__(self) -> str:
        """Show return, volatility and lambda, and the weights, eliding the middle of a long vector."""
        return (
            f"FrontierPoint(return={number(self.expected_return)}, volatility={number(self.volatility)}, "
            f"lamb={number(self.lamb)}, weights={short_array(self.weights)})"
        )

    @property
    def volatility(self) -> float:
        """The volatility (standard deviation) ``sqrt(w^T Sigma w)``."""
        return float(np.sqrt(max(self.variance, 0.0)))

    def sharpe_ratio(self, rf: float = 0.0) -> float:
        """The Sharpe ratio: the expected excess return over the volatility, NaN at zero volatility.

        The excess return is ``(mean - rf)^T w = expected_return - rf * sum(w)``: capital
        not invested in the assets earns ``rf``. For a fully invested portfolio it is
        ``expected_return - rf``; a dollar-neutral one (``sum(w) = 0``) is unaffected by ``rf``.

        Args:
            rf: The risk-free rate, in the units of the expected returns.

        Returns:
            The Sharpe ratio.
        """
        volatility = self.volatility
        excess = self.expected_return - rf * float(np.sum(self.weights))
        return excess / volatility if volatility > 0.0 else np.nan


@dataclass(frozen=True)
class TurningPoint:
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

    weights: NDArray[np.float64]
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
    """The efficient frontier: a sequence of portfolios, from the maximum-return end towards minimum variance.

    It is built from turning points (as a solved :class:`~cvxcla.cla.CLA` does) or
    from plain weight vectors, and owns the ``mean`` and ``covariance`` they are
    scored against. Iterating it yields one :class:`FrontierPoint` per point, with
    its expected return, variance, volatility and ``lambda`` (NaN for a plain weight
    vector); the properties below (``returns``, ``variance``, ``volatility``,
    ``sharpe_ratio``, ``lambdas``) are the same numbers as vectors, in frontier order.

    Examples:
        >>> import numpy as np
        >>> mean = np.array([0.1, 0.2])
        >>> covariance = np.array([[0.04, 0.0], [0.0, 0.09]])
        >>> frontier = Frontier(
        ...     mean=mean,
        ...     covariance=covariance,
        ...     frontier=[
        ...         np.array([0.0, 1.0]),
        ...         np.array([1.0, 0.0]),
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
    frontier: list[TurningPoint | FrontierPoint | NDArray[np.float64]] = field(default_factory=list)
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
            ...         np.array([0.0, 1.0]),
            ...         np.array([1.0, 0.0]),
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

        def _interpolate() -> Iterator[NDArray[np.float64]]:
            """Yield the first weights, then the interpolated weights of each adjacent pair."""
            if len(self.frontier) > 0:
                yield self.weights[0]
            for w_right, w_left in zip(self.weights[0:-1], self.weights[1:], strict=False):  # pragma: no mutate
                for t in np.linspace(0, 1, num):
                    if t > 0:
                        yield t * w_left + (1 - t) * w_right

        points: list[TurningPoint | FrontierPoint | NDArray[np.float64]] = list(_interpolate())
        return Frontier(frontier=points, mean=self.mean, covariance=self.covariance, names=self.names)

    def _score(self, weights: NDArray[np.float64], lamb: float) -> FrontierPoint:
        """Score ``weights`` against the frontier's mean and covariance."""
        variance = float(weights @ covariance_matvec(self.covariance, weights))
        return FrontierPoint(weights=weights, expected_return=float(self.mean @ weights), variance=variance, lamb=lamb)

    @cached_property
    def _points(self) -> tuple[FrontierPoint, ...]:
        """The frontier's points, scored once and kept."""
        return tuple(
            self._score(np.asarray(p.weights), float(p.lamb))
            if isinstance(p, TurningPoint | FrontierPoint)
            else self._score(np.asarray(p, dtype=float), np.nan)
            for p in self.frontier
        )

    def __iter__(self) -> Iterator[FrontierPoint]:
        """Iterate over the frontier's points, scored."""
        yield from self._points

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
        return np.array([point.expected_return for point in self])

    @property
    def variance(self) -> np.ndarray:
        """Vector of expected variances."""
        return np.array([point.variance for point in self])

    def sharpe_ratio(self, rf: float = 0.0) -> np.ndarray:
        """Vector of the points' Sharpe ratios for the risk-free rate ``rf``.

        Each entry is :meth:`FrontierPoint.sharpe_ratio` of a point: the expected excess
        return ``(mean - rf)^T w`` over the volatility. The points do not depend on
        ``rf``; their ratios do. The ratio is undefined at a zero-variance point
        (``w = 0`` at the end of a dollar-neutral frontier, say) and is NaN there,
        without a warning.

        Args:
            rf: The risk-free rate, in the units of the expected returns.

        Returns:
            One Sharpe ratio per point, in frontier order.
        """
        return np.array([point.sharpe_ratio(rf) for point in self], dtype=float)

    @property
    def volatility(self) -> np.ndarray:
        """Vector of expected volatilities."""
        vol: np.ndarray = np.sqrt(self.variance)
        return vol

    def max_sharpe(self, rf: float = 0.0) -> FrontierPoint:
        """The frontier portfolio with the maximal Sharpe ratio: the tangency portfolio for ``rf``.

        The frontier is piecewise affine in the weights, and on each segment the
        Sharpe ratio has a closed-form maximiser (see :func:`cvxcla._frontier_math.segment_max_sharpe`).
        Every segment is scanned, so the result is the exact maximum over the whole
        frontier and relies on no unimodality argument. Points of zero variance,
        where the ratio is undefined, are skipped. The excess return is
        ``(mean - rf)^T w``, as in :meth:`FrontierPoint.sharpe_ratio`, so the scan runs
        on the shifted mean.

        Args:
            rf: The risk-free rate, in the units of the expected returns.

        Returns:
            The :class:`FrontierPoint` of maximal ``sharpe_ratio(rf)``.

        Raises:
            ValueError: If no point of the frontier has positive variance.

        Warns:
            UserWarning: If the maximum is not positive -- no frontier portfolio
                has a positive expected excess return, so the result is the least
                negative ratio rather than a meaningful tangency portfolio.
            UserWarning: Otherwise, if the minimum-variance portfolio has no positive
                excess return (for a fully invested frontier: ``rf`` is at or above its
                return). The tangency portfolio then lies on the inefficient half of the
                frontier, which is not traced, so the result is the best traced
                portfolio rather than a tangency portfolio.

        Examples:
            >>> import numpy as np
            >>> frontier = Frontier(
            ...     mean=np.array([0.1, 0.2]),
            ...     covariance=np.array([[0.04, 0.0], [0.0, 0.09]]),
            ...     frontier=[
            ...         np.array([0.0, 1.0]),
            ...         np.array([1.0, 0.0]),
            ...     ],
            ... )
            >>> best = frontier.max_sharpe()
            >>> float(np.round(best.sharpe_ratio(), 6))
            0.833333
            >>> bool(np.allclose(best.weights, [0.529412, 0.470588], atol=1e-6))
            True

            The continuous optimum sits *between* two turning points, so it
            beats every discrete point on the frontier -- which is the reason
            this is not simply ``argmax(sharpe_ratio)``:

            >>> bool(best.sharpe_ratio() > frontier.sharpe_ratio().max())
            True

            A risk-free rate tilts the tangency towards the riskier asset:

            >>> tangency = frontier.max_sharpe(rf=0.05)
            >>> bool(tangency.weights[1] > best.weights[1])
            True

        """
        sharpe = self.sharpe_ratio(rf)
        best = self._at(*locate_max_sharpe(self.mean - rf, self.covariance, self.weights, sharpe))
        if best.sharpe_ratio(rf) <= 0.0:
            warnings.warn(
                "No frontier portfolio has a positive expected return over the risk-free rate; "
                f"the maximum Sharpe ratio is {best.sharpe_ratio(rf):.6g}",
                UserWarning,
                stacklevel=2,
            )
        elif (low := self.min_variance).volatility > 0.0 and low.sharpe_ratio(rf) <= 0.0:
            warnings.warn(
                f"The risk-free rate {rf:.6g} is at or above the return of the minimum-variance "
                f"portfolio ({low.expected_return:.6g}); the tangency portfolio lies off the traced "
                "efficient frontier, so the result is the best traced portfolio, not a tangency portfolio",
                UserWarning,
                stacklevel=2,
            )
        return best

    @property
    def lambdas(self) -> np.ndarray:
        """Vector of the ``lambda`` of each point, NaN where it is unknown.

        A frontier taken from a solved :class:`~cvxcla.cla.CLA` holds its turning points,
        from ``lambda = inf`` (maximum return) down to the end of the trace; an
        interpolated frontier holds plain weight vectors and has no ``lambda``.
        """
        return np.array([point.lamb for point in self], dtype=float)

    @property
    def labels(self) -> tuple[str, ...]:
        """The asset names, or the indices ``"0"``, ``"1"``, ... when the frontier has none."""
        return labels(self.names, len(self.mean))

    def summary(self, rf: float = 0.0) -> str:
        """Tabulate the frontier: one row per point, with what changes at each turning point.

        The columns are ``lambda``, the expected ``return``, ``volatility`` and Sharpe
        ratio, the number of assets ``held`` (non-zero weight) and, at a turning point,
        the ``change`` that makes it one: ``+x`` when asset ``x`` leaves its bound (it
        is free on the segment below), ``-x`` when it reaches one, and ``+g[i]`` or
        ``-g[i]`` when inequality row ``i`` starts or stops binding. Assets are named by
        :attr:`labels`.

        Args:
            rf: The risk-free rate of the Sharpe ratio column.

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
        columns = (self.lambdas, self.returns, self.volatility, self.sharpe_ratio(rf))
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

    def _at(self, i: int, t: float, lamb: float | None = None) -> FrontierPoint:
        """Return the point ``(1 - t) w_i + t w_{i+1}``, with its ``lambda`` unless one is given.

        The weights are affine in ``lambda`` along a segment, so ``lambda`` is interpolated
        the same way, and is NaN where an end's ``lambda`` is unknown. On the first segment,
        from ``lambda = inf``, the weights do not move: the maximum-return vertex holds for
        every ``lambda`` from the segment's finite end up, which is the one reported.
        """
        start = self._points[i]
        if t == 0.0:
            return start if lamb is None else replace(start, lamb=lamb)
        end = self._points[i + 1]
        if lamb is None:
            lamb = end.lamb if np.isposinf(start.lamb) else (1.0 - t) * start.lamb + t * end.lamb
        return self._score(between(start.weights, end.weights, t), lamb)

    def at_return(self, target: float) -> FrontierPoint:
        """Return the frontier portfolio with expected return ``target``.

        The weights are affine along each segment between turning points, and so is
        the expected return, so the portfolio is found exactly on the segment whose
        returns bracket ``target``. Along a traced frontier the return falls
        monotonically from the maximum-return end, so the answer is unique.

        Args:
            target: The expected return, between the frontier's smallest and largest.

        Returns:
            The :class:`FrontierPoint`, with its expected return, variance, volatility and ``lambda``.

        Raises:
            ValueError: If the frontier is empty or ``target`` is outside its range of returns.

        Examples:
            >>> import numpy as np
            >>> from cvxcla import CLA
            >>> mean = np.array([0.10, 0.20, 0.15])
            >>> covariance = np.diag([0.04, 0.09, 0.0625])
            >>> frontier = CLA.problem(mean, covariance).long_only().budget().trace().frontier
            >>> point = frontier.at_return(0.15)
            >>> round(point.expected_return, 12)
            0.15
            >>> bool(np.isclose(point.volatility, np.sqrt(point.weights @ covariance @ point.weights)))
            True
        """
        self._require_points()
        return self._at(*locate_return(self.returns, target))

    def at_volatility(self, target: float) -> FrontierPoint:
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
            The :class:`FrontierPoint`, with its expected return, variance, volatility and ``lambda``.

        Raises:
            ValueError: If the frontier is empty or ``target`` is outside its range of volatilities.

        Examples:
            >>> import numpy as np
            >>> from cvxcla import CLA
            >>> mean = np.array([0.10, 0.20, 0.15])
            >>> covariance = np.diag([0.04, 0.09, 0.0625])
            >>> frontier = CLA.problem(mean, covariance).long_only().budget().trace().frontier
            >>> point = frontier.at_volatility(0.2)
            >>> round(point.volatility, 12)
            0.2
            >>> bool(np.isclose(point.expected_return, mean @ point.weights))
            True
        """
        self._require_points()
        lowest = self.min_variance.volatility
        return self._at(*locate_volatility(self.covariance, self.weights, self.volatility, lowest, target))

    def at_lambda(self, lamb: float) -> FrontierPoint:
        """Return the frontier portfolio at risk-aversion parameter ``lamb``.

        ``lambda`` is the weight on the expected return in ``w^T Sigma w / 2 - lambda
        mean^T w``; the weights are affine in ``lambda`` between turning points, so this
        is exact. The maximum-return vertex holds for every ``lambda`` at or above the
        first finite turning point.

        Args:
            lamb: A non-negative ``lambda`` within the traced range.

        Returns:
            The :class:`FrontierPoint`, with its expected return, variance, volatility and ``lambda``.

        Raises:
            ValueError: If the frontier has no turning points (an interpolated one), or
                ``lamb`` is outside the traced range.

        Examples:
            >>> import numpy as np
            >>> from cvxcla import CLA
            >>> mean = np.array([0.10, 0.20, 0.15])
            >>> covariance = np.diag([0.04, 0.09, 0.0625])
            >>> frontier = CLA.problem(mean, covariance).long_only().budget().trace().frontier
            >>> point = frontier.at_lambda(0.0)
            >>> bool(np.allclose(point.weights, frontier.weights[-1]))
            True
            >>> bool(np.isclose(point.volatility, frontier.volatility[-1]))
            True
        """
        self._require_points()
        return self._at(*locate_lambda(self.lambdas, lamb), lamb=lamb)

    @property
    def min_variance(self) -> FrontierPoint:
        """The frontier portfolio of minimal variance.

        Along each segment the variance is a convex quadratic, minimised in closed
        form; every segment is scanned. On a traced frontier the minimum is at its
        ``lambda = 0`` end; a ``CLA(q=...)`` or ``CLA(stop=...)`` trace can end
        elsewhere, which is why the whole frontier is searched.

        Returns:
            The :class:`FrontierPoint` of minimal ``variance``.

        Raises:
            ValueError: If the frontier is empty.

        Examples:
            >>> import numpy as np
            >>> from cvxcla import CLA
            >>> mean = np.array([0.10, 0.20, 0.15])
            >>> covariance = np.diag([0.04, 0.09, 0.0625])
            >>> frontier = CLA.problem(mean, covariance).long_only().budget().trace().frontier
            >>> point = frontier.min_variance
            >>> bool(np.isclose(point.variance, frontier.variance.min()))
            True
            >>> float(point.lamb)
            0.0
        """
        self._require_points()
        return self._at(*locate_min_variance(self.covariance, self.weights, self.variance))

    def to_polars(self, rf: float = 0.0) -> pl.DataFrame:
        """Return the frontier as a ``polars`` DataFrame, one row per point.

        The columns are ``lambda``, ``return``, ``volatility``, ``variance`` and
        ``sharpe``, followed by one column of weights per asset, named by
        :attr:`labels`.

        Args:
            rf: The risk-free rate of the ``sharpe`` column.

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
            "sharpe": self.sharpe_ratio(rf),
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
