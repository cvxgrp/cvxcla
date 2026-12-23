"""Feasibility projection for Critical Line Algorithm turning points.

Accumulated floating-point round-off over the many turning points of a long
trace can place a candidate a hair outside its box even at a well-conditioned
vertex: the covariance there has near-flat directions (its small eigenvalues)
and the round-off lies in exactly those directions, so the candidate is optimal
to solver precision but not exactly feasible. These pure helpers project such a
candidate back onto the feasible region ``{w : lower <= w <= upper, C w = d}``.

They are a strict no-op for the well-posed, already-feasible turning points that
are the common case, so they never perturb the exact frontier. ``CLA._emit``
calls :func:`project_turning_point` at every turning point.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ._linalg import AffineProjection
from .errors import ProjectionError
from .operators import orthonormal_rows

# Alternating projections stop once the iterate violates its box by at most this
# much (weights are portfolio fractions, so the scale is 1); the affine step keeps
# C w = d to round-off throughout.
_PROJECTION_TOL = 1e-12  # pragma: no mutate
_PROJECTION_MAX_ITER = 100  # pragma: no mutate
# If the iterations stall short of _PROJECTION_TOL but within this, the clipped point
# is accepted: the remaining violation is round-off, far inside the turning-point
# validation tolerance. Only a larger violation means the projection failed.
_PROJECTION_ACCEPT = float(np.sqrt(np.finfo(np.float64).eps))  # pragma: no mutate
# The capped-simplex bracket doubles its half-width up to this; far beyond any weight
# scale, it only bounds the loop for an infeasible budget.
_BRACKET_MAX_STEP = 2.0**64  # pragma: no mutate


def project_feasible(
    weights: NDArray[np.float64],
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    g: NDArray[np.float64],
    h: NDArray[np.float64],
    active_ineq: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """Project ``weights`` onto the feasible region, clearing round-off.

    Well-posed turning points are already strictly feasible and are returned
    unchanged so the projection never perturbs the exact frontier. Otherwise the
    candidate is dispatched to the closed-form capped-simplex projection for the
    canonical all-ones budget with no active inequality row (see
    :func:`project_capped_simplex`), and to the general alternating projection
    otherwise (see :func:`project_alternating`).

    Args:
        weights: The candidate weight vector to project.
        lower: Per-asset lower bounds.
        upper: Per-asset upper bounds.
        a: Equality-constraint matrix ``A`` of ``A w = b``.
        b: Equality-constraint right-hand side ``b``.
        g: Inequality-constraint matrix ``G`` of ``G w <= h`` (``(p, n)``).
        h: Inequality-constraint right-hand side ``h`` (length ``p``).
        active_ineq: Boolean mask (length ``p``) of the active inequality rows.

    Returns:
        The projected weight vector, feasible to the box and the constraints.
    """
    # Well-posed turning points are already strictly feasible: return them
    # unchanged so the projection never perturbs the exact frontier.
    if (weights >= lower).all() and (weights <= upper).all():
        return weights

    if _is_capped_simplex(active_ineq, a):
        return project_capped_simplex(weights, lower, upper, float(b[0]))

    c = np.vstack([a, g[active_ineq]])
    d = np.concatenate([b, h[active_ineq]])
    return project_alternating(weights, lower, upper, c, d)


def _is_capped_simplex(active_ineq: NDArray[np.bool_], a: NDArray[np.float64]) -> bool:
    """Whether the projection reduces to the closed-form capped simplex.

    True when no inequality row is active and the equality is the canonical
    all-ones budget (a single row of ones), the case handled by
    :func:`project_capped_simplex`.

    Args:
        active_ineq: Boolean mask of the active inequality rows.
        a: Equality-constraint matrix ``A``.

    Returns:
        ``True`` if the closed-form capped-simplex projection applies.
    """
    return not active_ineq.any() and a.shape[0] == 1 and bool(np.allclose(a, 1.0))


def project_capped_simplex(
    weights: NDArray[np.float64],
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    budget: float,
) -> NDArray[np.float64]:
    """Euclidean projection onto the capped simplex for the all-ones budget.

    Computed by water-filling a single shift ``theta`` so that
    ``sum(clip(w - theta, lower, upper)) = budget``. A plain clip-then-rescale is
    deliberately *not* used: rescaling the clipped weights to restore the budget
    can push capped weights back over their bound when many assets are capped at
    once (heavy ties under a tight cap), re-introducing the very infeasibility
    the projection is meant to clear.

    Args:
        weights: The candidate weight vector, known to violate its box.
        lower: Per-asset lower bounds.
        upper: Per-asset upper bounds.
        budget: The all-ones budget right-hand side ``sum(w)``.

    Returns:
        The projected weight vector, on the budget and inside the box.
    """
    # sum(clip(w - theta, lower, upper)) is non-increasing in theta; bisect
    # for the theta that hits the budget. The bracket is taken around the
    # unclipped shift and widened by doubling rather than read off the bounds,
    # which may be infinite (an uncapped long-only problem would otherwise put
    # theta_lo at -inf and return inf weights).
    theta_lo, theta_hi = _bracket_shift(weights, lower, upper, budget)
    for _ in range(100):
        theta = 0.5 * (theta_lo + theta_hi)
        if float(np.clip(weights - theta, lower, upper).sum()) > budget:
            theta_lo = theta
        else:
            theta_hi = theta
    return np.clip(weights - 0.5 * (theta_lo + theta_hi), lower, upper)


def _bracket_shift(
    weights: NDArray[np.float64],
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    budget: float,
) -> tuple[float, float]:
    """Return a finite ``(theta_lo, theta_hi)`` bracketing the capped-simplex shift.

    Starts from the shift ``theta_0`` that meets the budget before clipping and
    widens each side by doubling until ``sum(clip(w - theta_lo)) >= budget`` and
    ``sum(clip(w - theta_hi)) <= budget``. Infinite bounds on either side are fine:
    the clipped sum then grows without limit in that direction, so the doubling stops.
    For a feasible problem (``sum(lower) <= budget <= sum(upper)``) a root lies in
    the bracket; the doubling is capped so an infeasible one cannot loop forever.

    Args:
        weights: The candidate weight vector.
        lower: Per-asset lower bounds.
        upper: Per-asset upper bounds.
        budget: The all-ones budget right-hand side ``sum(w)``.

    Returns:
        The finite bracket ``(theta_lo, theta_hi)``.
    """
    theta_0 = float((weights.sum() - budget) / weights.size)

    def total(theta: float) -> float:
        return float(np.clip(weights - theta, lower, upper).sum())

    step = 1.0
    while (total(theta_0 - step) < budget or total(theta_0 + step) > budget) and step < _BRACKET_MAX_STEP:
        step *= 2.0
    return theta_0 - step, theta_0 + step


def project_alternating(
    weights: NDArray[np.float64],
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    c: NDArray[np.float64],
    d: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Alternating projection onto the box and the affine set ``{C w = d}``.

    ``C`` stacks the equality rows ``A`` and the active inequality rows ``G_S``
    (held at equality ``g_i w = h_i``). The candidate already satisfies
    ``C w = d`` (the reduced KKT solve enforces it) and the inactive inequality
    rows keep a margin, so alternating a box clip with the affine projection
    converges to a point feasible to the box, the equalities, and every
    inequality, usually in one iteration. The loop stops as soon as the iterate
    violates its box by at most ``_PROJECTION_TOL``.

    Args:
        weights: The candidate weight vector, known to violate its box.
        lower: Per-asset lower bounds.
        upper: Per-asset upper bounds.
        c: Stacked equality/active-inequality matrix.
        d: Stacked equality/active-inequality right-hand side.

    Returns:
        The projected weight vector, feasible to the box and the constraints.

    Raises:
        ProjectionError: If ``_PROJECTION_MAX_ITER`` iterations leave the iterate
            outside its box by more than ``_PROJECTION_ACCEPT`` (``sqrt(eps)``);
            the message reports the remaining box violation and equality residual.
            A stall between ``_PROJECTION_TOL`` and ``_PROJECTION_ACCEPT`` is
            round-off, and the clipped point is returned.
    """
    # The same affine set in orthonormal rows: nearly dependent active rows would
    # otherwise make the Gram matrix C C^T singular to working precision.
    affine = AffineProjection(*orthonormal_rows(c, d))
    projected = weights
    for _ in range(_PROJECTION_MAX_ITER):
        projected = affine.project(np.clip(projected, lower, upper))
        if _box_violation(projected, lower, upper) <= _PROJECTION_TOL:
            return np.clip(projected, lower, upper)
    violation = _box_violation(projected, lower, upper)
    if violation <= _PROJECTION_ACCEPT:
        return np.clip(projected, lower, upper)
    residual = float(np.max(np.abs(c @ projected - d), initial=0.0))
    msg = (
        f"feasibility projection did not converge in {_PROJECTION_MAX_ITER} iterations: "
        f"box violation {violation:.1e}, equality residual {residual:.1e}. The free block is "
        "likely near-singular; a small ridge or a factor model usually cures it."
    )
    raise ProjectionError(msg)


def _box_violation(weights: NDArray[np.float64], lower: NDArray[np.float64], upper: NDArray[np.float64]) -> float:
    """Return how far ``weights`` lie outside ``[lower, upper]`` (``0`` inside the box)."""
    return float(np.max(np.maximum(np.maximum(lower - weights, weights - upper), 0.0), initial=0.0))


def snap_to_bounds(
    weights: NDArray[np.float64],
    free: NDArray[np.bool_],
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    rows: NDArray[np.float64],
    rhs: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Put the blocked weights exactly on their bounds and restore ``rows @ w = rhs`` on the free ones.

    A turning point solved from a segment has its blocked weights set from the bounds; the end
    of the face trace carries that trace's round-off instead, and a blocked weight can sit a
    few ``1e-8`` off its bound. That is far inside the trace's tolerance but outside the
    certificate's, which then reads the asset as free and the start as not optimal. Each
    blocked weight goes to its nearer bound, and the smallest change to the free weights
    (the minimum-norm solution) puts the rows back on their right-hand side.

    Args:
        weights: The point to clean.
        free: The assets strictly inside their box; the others are blocked.
        lower: Per-asset lower bounds.
        upper: Per-asset upper bounds.
        rows: The equality rows and the active inequality rows.
        rhs: Their right-hand side.

    Returns:
        The cleaned point; ``weights`` itself is left unchanged.
    """
    at_lower = ~free & (np.abs(weights - lower) <= np.abs(upper - weights))
    snapped = np.where(free, weights, np.where(at_lower, lower, upper))
    if free.any():
        correction = np.linalg.lstsq(rows[:, free], rhs - rows @ snapped, rcond=None)[0]
        snapped[free] += correction
    return snapped


def project_turning_point(
    weights: NDArray[np.float64],
    free: NDArray[np.bool_],
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    g: NDArray[np.float64],
    h: NDArray[np.float64],
    active_ineq: NDArray[np.bool_],
    rows: NDArray[np.float64],
    tol: float,
) -> NDArray[np.float64]:
    """Project a candidate turning point, keeping its held weights on their bounds.

    The projection is a Euclidean one: it spreads a residual over every weight off its cap,
    so it lifts held weights a hair off their bounds. Where it acts, the rows are first
    restored on the free weights alone (see :func:`snap_to_bounds`). A blocked weight off
    its bound by more than the tolerance is not held (the next segment frees it), so it is
    corrected as free.

    Args:
        weights: The candidate weight vector.
        free: Its free assets.
        lower: Per-asset lower bounds.
        upper: Per-asset upper bounds.
        a: Equality-constraint matrix.
        b: Equality-constraint right-hand side.
        g: Inequality matrix.
        h: Inequality right-hand side.
        active_ineq: Mask of the active inequality rows.
        rows: ``a`` stacked on the active rows of ``g``.
        tol: How far a blocked weight may lie off its bound and still be held.

    Returns:
        A feasible weight vector; ``weights`` itself if it is feasible already.
    """
    projected = project_feasible(weights, lower, upper, a, b, g, h, active_ineq)
    # project_feasible returns a feasible point itself, unchanged.
    if projected is weights or np.array_equal(projected, weights):
        return projected
    gap = np.minimum(np.abs(weights - lower), np.abs(upper - weights))
    held = ~free & (gap <= tol)  # pragma: no mutate
    snapped = snap_to_bounds(weights, ~held, lower, upper, rows, np.concatenate([b, h[active_ineq]]))
    return project_feasible(snapped, lower, upper, a, b, g, h, active_ineq)
