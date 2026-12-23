"""The two kinds of portfolio a trace produces: :class:`FrontierPoint` and :class:`TurningPoint`.

:mod:`cvxcla.types` re-exports both; import them from there.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ._labels import number, short_array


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
