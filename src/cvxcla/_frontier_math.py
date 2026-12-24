"""Closed-form computations along the segments of a frontier.

Between two turning points the weights are affine in the position ``t``, so the
expected return is affine and the variance quadratic in ``t``. These functions use
that structure: the coefficients of the variance, the first position at which it
reaches a target, and the maximum Sharpe ratio on a segment.
"""

from __future__ import annotations

import itertools

import numpy as np
from numpy.typing import NDArray

from .operators import CovarianceOperator

Covariance = NDArray[np.float64] | CovarianceOperator


def covariance_matvec(covariance: Covariance, x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute ``Sigma @ x`` for a dense matrix or a ``CovarianceOperator`` backend."""
    if isinstance(covariance, CovarianceOperator):
        return covariance.matvec(x)
    return covariance @ x


def variance_coefficients(
    covariance: Covariance, w0: NDArray[np.float64], w1: NDArray[np.float64]
) -> tuple[float, float, float]:
    """Return ``(c0, c1, c2)`` with ``variance((1 - t) w0 + t w1) = c0 + c1 t + c2 t**2``."""
    delta = w1 - w0
    sigma_delta = covariance_matvec(covariance, delta)
    c0 = float(w0 @ covariance_matvec(covariance, w0))
    return c0, 2.0 * float(w0 @ sigma_delta), float(delta @ sigma_delta)


def segment_max_sharpe(
    mean: NDArray[np.float64], covariance: Covariance, w0: NDArray[np.float64], w1: NDArray[np.float64]
) -> tuple[float, float]:
    """Closed-form maximum Sharpe ratio on the affine segment between two points.

    Parametrise the segment as ``w(t) = (1 - t) w0 + t w1`` for ``t`` in
    ``[0, 1]``. The expected return is affine and the variance quadratic in
    ``t``, so the Sharpe ratio is::

        S(t) = (a0 + a1 t) / sqrt(c0 + c1 t + c2 t**2)

    Its derivative has a *linear* numerator (the ``t**2`` terms cancel), so
    there is a single stationary point
    ``t* = (a0 c1 - 2 a1 c0) / (a1 c1 - 2 a0 c2)``. The maximiser over the
    segment is therefore whichever of ``{0, 1, clamp(t*)}`` yields the largest
    Sharpe ratio, evaluated in closed form rather than by a bounded line search.
    A candidate of zero variance is skipped.

    Args:
        mean: The expected returns.
        covariance: The covariance, dense or a ``CovarianceOperator``.
        w0: Weights at the ``t = 0`` end of the segment.
        w1: Weights at the ``t = 1`` end of the segment.

    Returns:
        Tuple of the maximal Sharpe ratio on the segment and its position ``t``;
        the ratio is NaN if the variance vanishes at every candidate.

    """
    delta = w1 - w0
    sigma_w0 = covariance_matvec(covariance, w0)
    sigma_delta = covariance_matvec(covariance, delta)
    a0 = float(mean @ w0)
    a1 = float(mean @ delta)
    c0 = float(w0 @ sigma_w0)
    c1 = 2.0 * float(w0 @ sigma_delta)
    c2 = float(delta @ sigma_delta)

    # Candidate positions: the two endpoints and the interior stationary point
    # (only when it falls strictly inside the segment).
    candidates = [0.0, 1.0]
    denominator = a1 * c1 - 2.0 * a0 * c2
    if denominator != 0.0:
        t_star = (a0 * c1 - 2.0 * a1 * c0) / denominator
        if 0.0 < t_star < 1.0:
            candidates.append(t_star)

    best: tuple[float, float] = (np.nan, 0.0)
    for t in candidates:
        variance = c0 + c1 * t + c2 * t * t
        if variance > 0.0:
            sharpe = (a0 + a1 * t) / np.sqrt(variance)
            if np.isnan(best[0]) or sharpe > best[0]:
                best = (float(sharpe), float(t))
    return best


def first_crossing(c0: float, c1: float, c2: float, goal: float, tol: float) -> float | None:
    """Return the first ``t`` in ``[0, 1]`` with ``c2 t^2 + c1 t + c0 = goal``, or ``None``.

    The variance along a segment is that quadratic in its position ``t``. Its start counts
    when it already sits within ``tol`` of ``goal``; a root counts within ``1e-9`` of the
    interval and of the real line.
    """
    if abs(c0 - goal) <= tol:
        return 0.0
    if abs(c2) <= tol and abs(c1) <= tol:
        return None
    roots = np.atleast_1d(np.roots([c2, c1, c0 - goal]))
    hits = sorted(float(t.real) for t in roots if abs(t.imag) <= 1e-9 and -1e-9 <= t.real <= 1 + 1e-9)
    return hits[0] if hits else None


def between(w0: NDArray[np.float64], w1: NDArray[np.float64], t: float) -> NDArray[np.float64]:
    """Return ``(1 - t) w0 + t w1``."""
    return np.asarray((1.0 - t) * w0 + t * w1)


def locate_max_sharpe(
    mean: NDArray[np.float64], covariance: Covariance, weights: NDArray[np.float64], sharpe: NDArray[np.float64]
) -> tuple[int, float]:
    """Locate the largest Sharpe ratio over the points and segments (see :meth:`cvxcla.types.Frontier.max_sharpe`).

    Returns:
        ``(i, t)``: the point is ``(1 - t) w_i + t w_{i+1}``; ``t = 0`` names point ``i`` itself.

    Raises:
        ValueError: If no point of the frontier has positive variance.
    """
    points = [(float(ratio), i, 0.0) for i, ratio in enumerate(sharpe)]
    segments = [segment_max_sharpe(mean, covariance, w0, w1) for w0, w1 in itertools.pairwise(weights)]
    candidates = points + [(ratio, i, t) for i, (ratio, t) in enumerate(segments)]
    candidates = [c for c in candidates if not np.isnan(c[0])]
    if not candidates:
        msg = "The Sharpe ratio is undefined: no frontier point has positive variance"
        raise ValueError(msg)
    _, i, t = max(candidates, key=lambda item: item[0])
    return i, t


def locate_return(returns: NDArray[np.float64], target: float) -> tuple[int, float]:
    """Locate the point with expected return ``target`` (see :meth:`cvxcla.types.Frontier.at_return`).

    Returns:
        ``(i, t)``: the point is ``(1 - t) w_i + t w_{i+1}``; ``t = 0`` names point ``i`` itself.

    Raises:
        ValueError: If ``target`` is outside the range of ``returns``.
    """
    slack = 1e-12 * max(1.0, float(np.abs(returns).max()))
    if not np.min(returns) - slack <= target <= np.max(returns) + slack:
        span = f"[{np.min(returns):.6g}, {np.max(returns):.6g}]"
        msg = f"target return {target:.6g} is outside the frontier's range {span}"
        raise ValueError(msg)
    for i, (r0, r1) in enumerate(itertools.pairwise(returns)):
        if min(r0, r1) - slack <= target <= max(r0, r1) + slack and r0 != r1:
            return i, float(np.clip((target - r0) / (r1 - r0), 0.0, 1.0))
    # The return is flat across the frontier (or it has one point), so any point will do.
    return 0, 0.0


def locate_volatility(
    covariance: Covariance,
    weights: NDArray[np.float64],
    volatility: NDArray[np.float64],
    lowest: float,
    target: float,
) -> tuple[int, float]:
    """Locate the first point, from the maximum-return end, with volatility ``target``.

    Returns:
        ``(i, t)``: the point is ``(1 - t) w_i + t w_{i+1}``; ``t = 0`` names point ``i`` itself.

    Raises:
        ValueError: If ``target`` is outside ``[lowest, max(volatility)]``.
    """
    highest = float(np.max(volatility))
    slack = 1e-12 * max(1.0, highest)
    if not lowest - slack <= target <= highest + slack:
        msg = f"target volatility {target:.6g} is outside the frontier's range [{lowest:.6g}, {highest:.6g}]"
        raise ValueError(msg)
    goal = target * target
    tol = 1e-12 * max(1.0, goal)
    for i, (w0, w1) in enumerate(itertools.pairwise(weights)):
        hit = first_crossing(*variance_coefficients(covariance, w0, w1), goal, tol)
        if hit is not None:
            return i, float(np.clip(hit, 0.0, 1.0))
    return int(np.argmin(np.abs(volatility - target))), 0.0


def locate_lambda(lambdas: NDArray[np.float64], lamb: float) -> tuple[int, float]:
    """Locate the point at ``lamb``, affine between turning points (see :meth:`cvxcla.types.Frontier.at_lambda`).

    Returns:
        ``(i, t)``: the point is ``(1 - t) w_i + t w_{i+1}``; ``t = 0`` names point ``i`` itself.

    Raises:
        ValueError: If a point has no ``lambda``, or ``lamb`` is outside the traced range.
    """
    if np.isnan(lambdas).any():
        msg = "at_lambda needs the turning points of a traced frontier; this one has points without lambda"
        raise ValueError(msg)
    if not lambdas[-1] <= lamb <= lambdas[0]:
        msg = f"lamb {lamb:.6g} is outside the traced range [{lambdas[-1]:.6g}, {lambdas[0]:.6g}]"
        raise ValueError(msg)
    i = int(np.flatnonzero(lambdas <= lamb)[0])
    if i == 0 or lambdas[i] == lamb or not np.isfinite(lambdas[i - 1]):
        return i, 0.0
    hi, lo = lambdas[i - 1], lambdas[i]
    return i - 1, float((hi - lamb) / (hi - lo))


def locate_min_variance(
    covariance: Covariance, weights: NDArray[np.float64], variance: NDArray[np.float64]
) -> tuple[int, float]:
    """Locate the smallest variance over the points and segments (see :attr:`cvxcla.types.Frontier.min_variance`).

    Returns:
        ``(i, t)``: the point is ``(1 - t) w_i + t w_{i+1}``; ``t = 0`` names point ``i`` itself.
    """
    k = int(np.argmin(variance))
    lowest, best = float(variance[k]), (k, 0.0)
    for i, (w0, w1) in enumerate(itertools.pairwise(weights)):
        c0, c1, c2 = variance_coefficients(covariance, w0, w1)
        if c2 > 0.0:
            t = -c1 / (2.0 * c2)
            if 0.0 < t < 1.0 and c0 + c1 * t + c2 * t * t < lowest:
                lowest, best = c0 + c1 * t + c2 * t * t, (i, float(t))
    return best
