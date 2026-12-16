"""Reduced KKT machinery for a Critical Line Algorithm turning point.

At each turning point the active set is identified (which box bounds are held,
which assets are free) and the reduced KKT system is solved by block elimination
to produce the affine critical-line segment ``w(lam) = r_alpha + lam * r_beta``.
Both steps are pure functions of the problem data and the active set, so they
live here rather than on the ``CLA`` class; the covariance only ever enters
through the ``QuadraticForm`` interface, so structured backends never
materialise an ``n x n`` matrix.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from .errors import DegenerateProblemError, NumericalError
from .operators import RCOND_FLOOR, QuadraticForm, bordered_solve, cross
from .types import TurningPoint


def bound_masks(
    weights: NDArray[np.float64], lower: NDArray[np.float64], upper: NDArray[np.float64], tol: float
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Which weights sit on their upper and which on their lower bound, to ``tol``.

    A weight within ``tol`` of both bounds (a box narrower than the tolerance) sits on the
    nearer one, the lower on a tie: letting the lower bound always win read a weight held
    at the upper end of a box of width ``5e-6`` as held at its lower end, and the sign its
    multiplier needs as the wrong one (#1070). A weight whose bounds coincide is on both:
    it is pinned, and its multiplier may take either sign. ``lower``, ``upper`` and
    ``weights`` broadcast against each other.

    Returns:
        ``(at_upper, at_lower)``.
    """
    to_lower = np.abs(weights - lower)
    to_upper = np.abs(upper - weights)
    near_lower = to_lower <= tol  # pragma: no mutate
    near_upper = to_upper <= tol  # pragma: no mutate
    at_lower = near_lower & ((to_lower <= to_upper) | ~near_upper)
    at_upper = (near_upper & ~at_lower) | (near_lower & (upper <= lower))
    return at_upper, at_lower


def active_set(
    free: NDArray[np.bool_],
    weights: NDArray[np.float64],
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    tol: float,
    allow_empty: bool = False,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_], NDArray[np.float64]]:
    """Identify the active set at a turning point and the weights pinned to bounds.

    A blocked asset sitting (to tolerance) on a bound is held fixed there and
    excluded from the reduced KKT solve; every other asset is *in*. Returns the
    upper-bound mask, the lower-bound mask, the in-set mask, and the full-length
    vector of weights fixed at their bounds. The bound is the one :func:`bound_masks`
    assigns: the nearer one in a box narrower than ``tol``, and both for a pinned asset
    (``lower == upper``), whose multiplier has no sign to keep.

    Args:
        free: Boolean mask of the assets free at the turning point.
        weights: The turning point's weight vector.
        lower: Per-asset lower bounds.
        upper: Per-asset upper bounds.
        tol: Tolerance for classifying a weight as sitting on a bound.
        allow_empty: Accept a turning point with every asset blocked. Only valid
            when the reduced system has no constraint rows (no equality rows and
            no active inequality rows): the segment is then the vertex itself.

    Returns:
        ``(at_upper, at_lower, free_in, fixed_weights)``.

    Raises:
        NumericalError: If every asset is blocked and ``allow_empty`` is not set,
            which makes the reduced system singular.
    """
    if not free.any() and not allow_empty:
        msg = "All variables cannot be blocked"
        raise NumericalError(msg)

    blocked = ~free
    at_upper, at_lower = bound_masks(weights, lower, upper, tol)
    at_upper &= blocked
    at_lower &= blocked
    free_in = ~(at_upper | at_lower)

    # Zero, then the bound the asset is held on (a pinned asset's bounds coincide).
    fixed_weights = np.where(at_lower, lower, np.where(at_upper, upper, 0.0))
    return at_upper, at_lower, free_in, fixed_weights


def stacked_rows(a: NDArray[np.float64], g: NDArray[np.float64], active_ineq: NDArray[np.bool_]) -> NDArray[np.float64]:
    """The active constraint rows ``C = [A ; G_S]``: the equality rows, then the active inequality rows.

    With no inequality row active this is ``A`` itself (made C-contiguous, as stacking
    would), not a copy: the trace builds ``C`` at every turning point.
    """
    if active_ineq.any():
        return np.vstack([a, g[active_ineq]])
    return np.ascontiguousarray(a)


def solve_kkt(
    cov: QuadraticForm,
    mean: NDArray[np.float64],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    g: NDArray[np.float64],
    h: NDArray[np.float64],
    free_in: NDArray[np.bool_],
    fixed_weights: NDArray[np.float64],
    active_ineq: NDArray[np.bool_],
    linear: NDArray[np.float64] | None = None,
    dense: bool = False,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Solve the reduced KKT system for the current critical-line segment.

    Block elimination over the *stacked* constraint matrix ``C = [A ; G_S]``,
    where ``G_S`` are the currently-active inequality rows held at equality.
    Because an active inequality row enters the stationarity/feasibility system
    exactly as an equality row does, the same elimination handles both: a
    multi-right-hand-side solve against the free covariance block ``Sigma_FF``
    (via the backend, so structured covariances never materialise an
    ``n x n`` matrix) feeds an ``(m + |S|) x (m + |S|)`` Schur complement
    ``C_F Sigma_FF^{-1} C_F.T``. With no active inequality rows this is the
    plain equality solve.

    Args:
        cov: The covariance as a ``QuadraticForm`` backend.
        mean: Vector of expected returns.
        a: Equality-constraint matrix ``A`` of ``A w = b``.
        b: Equality-constraint right-hand side ``b``.
        g: Inequality-constraint matrix ``G`` of ``G w <= h`` (``(p, n)``).
        h: Inequality-constraint right-hand side ``h`` (length ``p``).
        free_in: Boolean mask of the assets in the reduced solve.
        fixed_weights: Full-length weights of the assets held at their bounds.
        active_ineq: Boolean mask (length ``p``) of the active inequality rows.
        linear: Optional constant linear term ``q`` of the objective
            ``w^T Sigma w / 2 - (q + lam mean)^T w``. It enters only the constant
            (``lambda``-free) system: one more term on its right-hand side and in
            ``gamma``. ``None`` means ``q = 0``.
        dense: Solve the bordered system as a whole (see
            :func:`cvxcla.operators.bordered_solve`), for a singular ``Sigma_FF``.

    Returns:
        ``(r_alpha, r_beta, gamma, delta, eta_alpha, eta_beta, nu_alpha, nu_beta)``:
        the affine segment ``w(lam) = r_alpha + lam * r_beta``, the box-multiplier
        gradients ``gamma``/``delta`` that drive the leave-a-bound events, the
        affine inequality multipliers ``eta_alpha + lam * eta_beta`` (length ``p``,
        non-zero only on active rows) that drive the release-a-row events, and the
        affine equality multipliers ``nu_alpha + lam * nu_beta`` (length ``m``).
        Together they satisfy ``Sigma w - q - lam mean + A^T nu + G^T eta = 0`` on
        the free assets.
    """
    solution = _solve_kkt(
        cov, mean, a, b, g, h, free_in, fixed_weights, active_ineq, stacked_rows(a, g, active_ineq), linear, dense
    )
    return solution[:8]


def _solve_kkt(
    cov: QuadraticForm,
    mean: NDArray[np.float64],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    g: NDArray[np.float64],
    h: NDArray[np.float64],
    free_in: NDArray[np.bool_],
    fixed_weights: NDArray[np.float64],
    active_ineq: NDArray[np.bool_],
    c: NDArray[np.float64],
    linear: NDArray[np.float64] | None,
    dense: bool,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """:func:`solve_kkt` on the stacked rows ``c`` (see :func:`stacked_rows`), also returning ``Sigma r_alpha``.

    The product ``Sigma r_alpha`` enters ``gamma`` and, later, its round-off level
    (:func:`cvxcla._units.gamma_noise`); returning it saves forming it twice.
    """
    m = a.shape[0]
    ns = len(mean)
    p = g.shape[0]
    out = ~free_in
    # The active inequality rows sit beneath the equality rows in c; they are held
    # at equality (g_i w = h_i), so C/d is the equality system of the reduced QP
    # at this vertex.
    d = np.concatenate([b, h[active_ineq]])
    c_free = c[:, free_in]
    q = np.zeros(ns) if linear is None else linear

    # The reduced KKT system is the shared bordered solve: the constant system
    # carries the blocked-weight shift -Sigma_FB w_B and the reduced constraint
    # right-hand side d - C_B w_B; the slope system carries the mean with a zero
    # constraint right-hand side (A r_beta = 0). A linear term q adds q_F to the
    # constant system only.
    x_alpha, x_beta, nu_alpha, nu_beta = bordered_solve(
        cov,
        free_in,
        c_free,
        q[free_in] - cross(cov, free_in, fixed_weights),
        mean[free_in],
        d - c[:, out] @ fixed_weights[out],
        np.zeros(c.shape[0]),
        dense=dense,
    )

    r_alpha = fixed_weights.copy()
    r_alpha[free_in] = x_alpha
    r_beta = np.zeros(ns)
    r_beta[free_in] = x_beta

    sigma_alpha = np.asarray(cov.matvec(r_alpha), dtype=np.float64)
    gamma = sigma_alpha + c.T @ nu_alpha - q
    delta = cov.matvec(r_beta) + c.T @ nu_beta - mean

    # The tail of the stacked multiplier is the inequality multiplier eta(lam)
    # = eta_alpha + lam eta_beta, scattered back to full length p (zero on the
    # inactive rows, which have no release event).
    eta_alpha = np.zeros(p)
    eta_beta = np.zeros(p)
    if c.shape[0] > m:
        eta_alpha[active_ineq] = nu_alpha[m:]
        eta_beta[active_ineq] = nu_beta[m:]
    return r_alpha, r_beta, gamma, delta, eta_alpha, eta_beta, nu_alpha[:m], nu_beta[:m], sigma_alpha


class Segment(NamedTuple):
    """The affine critical-line segment valid at one turning point.

    Bundles the affine path ``w(lam) = r_alpha + lam * r_beta``, the multiplier
    gradients ``gamma``/``delta`` that drive the leave-a-bound events, and the
    active-set masks the event scan needs. This is what ``CLA.segment`` returns
    to the generic path tracer.

    For general inequality constraints ``G w <= h`` the segment also carries the
    affine inequality multipliers ``eta_alpha + lam * eta_beta`` (one entry per
    inequality row; meaningful for *active* rows, which release when the
    multiplier crosses zero) and the active-row mask ``active_ineq``. The slacks
    that drive an *inactive* row becoming active are recomputed from
    ``r_alpha``/``r_beta`` directly in :func:`cvxcla._events.ineq_event_ratios`.
    The equality multipliers ``nu_alpha + lam * nu_beta`` are carried so the
    turning points can record them. The segment also keeps the active rows ``rows``
    (``[A ; G_S]``) and the product ``sigma_alpha`` (``Sigma r_alpha``), which the
    checks at its end reuse rather than form again.
    """

    r_alpha: NDArray[np.float64]
    r_beta: NDArray[np.float64]
    gamma: NDArray[np.float64]
    delta: NDArray[np.float64]
    at_upper: NDArray[np.bool_]
    at_lower: NDArray[np.bool_]
    free_in: NDArray[np.bool_]
    active_ineq: NDArray[np.bool_]
    eta_alpha: NDArray[np.float64]
    eta_beta: NDArray[np.float64]
    nu_alpha: NDArray[np.float64]
    nu_beta: NDArray[np.float64]
    rows: NDArray[np.float64]
    sigma_alpha: NDArray[np.float64]


def guard_active_rows(c: NDArray[np.float64], free_in: NDArray[np.bool_], lamb: float) -> None:
    """Refuse a partition whose active rows are linearly dependent on the free set.

    The Schur complement ``C_F Sigma_FF^{-1} C_F^T`` of the reduced solve is singular
    when ``C_F`` (the equality rows and the active inequality rows, restricted to the
    free assets) loses row rank: more active rows than free assets, or rows that
    coincide on the free set (several caps binding at once in the same direction).
    The partition is then outside the algorithm's domain -- the linear-independence
    assumption of its termination argument fails -- and the solve cannot be trusted,
    so it is declined here instead of producing an infeasible turning point. The
    rows are normalised first, so the test does not depend on their scaling.

    Args:
        c: The active constraint rows ``[A ; G_active]`` (``(m + |S|) x n``).
        free_in: Boolean mask of the assets in the reduced solve.
        lamb: The lambda of the turning point, for the diagnosis.

    Raises:
        DegenerateProblemError: If ``c[:, free_in]`` has fewer columns than rows, or
            a reciprocal condition number below the singularity floor.
    """
    rows = c.shape[0]
    if rows == 0:
        return
    block = c[:, free_in]
    n_free = block.shape[1]
    # The squared row norms; np.linalg.norm(block, axis=1) is their square root.
    squares = np.add.reduce(block * block, axis=1)
    if n_free >= rows and (squares > 0).all():
        if rows == 1:
            # One nonzero row has a single singular value, so its spread is 1: no SVD needed.
            return
        sv = np.linalg.svd(block / np.sqrt(squares)[:, None], compute_uv=False)
        if sv[-1] >= RCOND_FLOOR * sv[0]:
            return
    msg = (
        f"The active constraints are linearly dependent on the free set at lambda={lamb:.4g} "
        f"({rows} active rows, {n_free} free assets): the reduced KKT system is singular. This "
        "happens when several constraints bind at once in the same direction; remove redundant "
        "rows or loosen one of the caps."
    )
    raise DegenerateProblemError(msg)


def critical_segment(
    cov: QuadraticForm,
    mean: NDArray[np.float64],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    g: NDArray[np.float64],
    h: NDArray[np.float64],
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    tol: float,
    state: TurningPoint,
    linear: NDArray[np.float64] | None = None,
    well_conditioned: bool = True,
) -> Segment:
    """Solve the reduced KKT system for the critical-line segment at ``state``.

    Composes :func:`active_set` (which bounds are held at the turning point) with
    :func:`solve_kkt` (the block-eliminated reduced solve) and bundles the result
    with the masks the event scan needs.

    Args:
        cov: The covariance as a ``QuadraticForm`` backend.
        mean: Vector of expected returns.
        a: Equality-constraint matrix ``A`` of ``A w = b``.
        b: Equality-constraint right-hand side ``b``.
        g: Inequality-constraint matrix ``G`` of ``G w <= h`` (``(p, n)``).
        h: Inequality-constraint right-hand side ``h`` (length ``p``).
        lower: Per-asset lower bounds.
        upper: Per-asset upper bounds.
        tol: Tolerance for classifying a weight as sitting on a bound.
        state: The turning point the segment starts from.
        linear: Optional constant linear term ``q`` (see :func:`solve_kkt`).
        well_conditioned: Whether every free block of ``cov`` is known to be
            nonsingular (see :func:`cvxcla._checks.well_conditioned`). When it is not,
            a free block below the singularity floor is solved through the whole
            bordered system.

    Returns:
        The :class:`Segment` valid below ``state``.

    Raises:
        DegenerateProblemError: If the active rows do not have full row rank on the
            free set (see :func:`guard_active_rows`).
    """
    rows = stacked_rows(a, g, state.active_ineq)
    # With no constraint rows an all-blocked vertex is nondegenerate (free count ==
    # row count == 0): the maximum-return vertex of a box-only problem is one.
    at_upper, at_lower, free_in, fixed_weights = active_set(
        state.free, state.weights, lower, upper, tol, allow_empty=rows.shape[0] == 0
    )
    guard_active_rows(rows, free_in, state.lamb)
    dense = not well_conditioned and float(cov.rcond_free(np.flatnonzero(free_in))) < RCOND_FLOOR
    r_alpha, r_beta, gamma, delta, eta_alpha, eta_beta, nu_alpha, nu_beta, sigma_alpha = _solve_kkt(
        cov, mean, a, b, g, h, free_in, fixed_weights, state.active_ineq, rows, linear, dense
    )
    return Segment(
        r_alpha,
        r_beta,
        gamma,
        delta,
        at_upper,
        at_lower,
        free_in,
        state.active_ineq,
        eta_alpha,
        eta_beta,
        nu_alpha,
        nu_beta,
        rows,
        sigma_alpha,
    )
