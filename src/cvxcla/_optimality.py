"""The KKT check behind :mod:`cvxcla.certificate`, which documents it.

It lives here because the solver runs it on every trace. This module never imports
:mod:`cvxcla.cla`: it reads a solved problem through the :class:`SolvedProblem` protocol,
so the dependency runs one way, ``cla`` and ``certificate`` -> ``_optimality``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from itertools import islice, pairwise
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from ._kkt import bound_masks
from ._lp import linprog
from .errors import OptimalityError
from .operators import QuadraticForm
from .types import TurningPoint

ACTIVE_TOL = 1e-9  # pragma: no mutate
"""A weight within this of a bound, or a row within it of ``h``, is taken as active."""

PASS_THRESHOLD = 1e-8  # pragma: no mutate
"""The default largest residual below which :meth:`KKTResiduals.holds` passes."""

_FRACTIONS = (0.25, 0.5, 0.75)  # interior points tested on every segment
_MIDPOINT = (0.5,)  # the one interior point :func:`check_optimal` tests

OPTIMALITY_THRESHOLD = 1e-6  # pragma: no mutate
"""The largest residual :func:`check_optimal` accepts.

Looser than :data:`PASS_THRESHOLD`: on an ill-conditioned covariance (eigenvalues near
``1e-9``) round-off alone leaves residuals up to a few ``1e-7`` on correct frontiers, while
a trace that has left the frontier shows ``1e-4`` and more."""
# Feasibility tolerances of the vertex program, tightest first (see _vertex_multipliers).
# 1e-10 is HiGHS's smallest; the others are tried where HiGHS fails at the tighter ones.
_LP_TOLERANCES = (1e-10, 1e-9, 1e-8, 1e-7)
_ABOVE = (1.0, 2.0, 4.0)  # multiples of the first finite lambda at which the start is tested (see trace_points)
# The ends of that range, all :func:`check_optimal` tests: the lambda at which a fixed point is
# optimal form an interval (see trace_points), so the start optimal at both is optimal between.
_ABOVE_ENDS = (1.0, 4.0)

_MatVec = Callable[[NDArray[np.float64]], NDArray[np.float64]]


class SolvedProblem(Protocol):
    """What the check reads from a solved problem; :class:`~cvxcla.CLA` provides it."""

    @property
    def mean(self) -> NDArray[np.float64]:
        """The expected returns."""

    @property
    def lower_bounds(self) -> NDArray[np.float64]:
        """The lower bounds of the weights."""

    @property
    def upper_bounds(self) -> NDArray[np.float64]:
        """The upper bounds of the weights."""

    @property
    def a(self) -> NDArray[np.float64]:
        """The matrix of the equalities ``A w = b``."""

    @property
    def b(self) -> NDArray[np.float64]:
        """The right-hand side of the equalities."""

    @property
    def g(self) -> NDArray[np.float64] | None:
        """The matrix of the inequalities ``G w <= h``, if any."""

    @property
    def h(self) -> NDArray[np.float64] | None:
        """The right-hand side of the inequalities, if any."""

    @property
    def q(self) -> NDArray[np.float64] | None:
        """The linear cost, if any."""

    @property
    def leverage(self) -> float | None:
        """The cap on the gross exposure, if any."""

    @property
    def turning_points(self) -> list[TurningPoint]:
        """The turning points of the trace."""

    @property
    def covariance_operator(self) -> QuadraticForm:
        """The covariance the trace ran on."""

    @property
    def dimension(self) -> int:
        """The number of assets."""


@dataclass(frozen=True)
class PointResiduals:
    """The KKT residuals at one point ``(lambda, w)``.

    Attributes:
        primal: Largest violation of a bound, equality or inequality (absolute).
        stationarity: Largest entry of the Lagrangian gradient on the free coordinates.
        dual: Largest sign violation of a bound or inequality multiplier.
        complementarity: Largest product of a multiplier and its slack.
        vertex: Whether the free coordinates leave the multipliers undetermined; there a
            linear program picks the sign-feasible multipliers, if any exist.

    The last three residuals are relative to ``max(1, |Sigma w|, |q|, lambda |mu|)``
    (maximum norms).
    """

    primal: float
    stationarity: float
    dual: float
    complementarity: float
    vertex: bool

    @property
    def worst(self) -> float:
        """The largest of the four residuals."""
        return max(self.primal, self.stationarity, self.dual, self.complementarity)


@dataclass(frozen=True)
class KKTResiduals:
    """The largest residual of each KKT condition over the points tested on one trace.

    Attributes:
        points: Number of points tested.
        vertices: Number of those whose free coordinates leave the multipliers
            undetermined (see :class:`PointResiduals`).
        primal: Largest primal infeasibility (absolute).
        stationarity: Largest stationarity residual (relative).
        dual: Largest dual infeasibility (relative).
        complementarity: Largest complementarity residual (relative).
    """

    points: int = 0
    vertices: int = 0
    primal: float = 0.0
    stationarity: float = 0.0
    dual: float = 0.0
    complementarity: float = 0.0

    @property
    def worst(self) -> float:
        """The largest of the four residuals."""
        return max(self.primal, self.stationarity, self.dual, self.complementarity)

    def holds(self, threshold: float = PASS_THRESHOLD) -> bool:
        """Whether every residual is below ``threshold`` and at least one point was tested."""
        return self.points > 0 and self.worst < threshold

    def including(self, point: PointResiduals) -> KKTResiduals:
        """Return these residuals with one more point folded in."""
        return KKTResiduals(
            points=self.points + 1,
            vertices=self.vertices + int(point.vertex),
            primal=max(self.primal, point.primal),
            stationarity=max(self.stationarity, point.stationarity),
            dual=max(self.dual, point.dual),
            complementarity=max(self.complementarity, point.complementarity),
        )


def _lstsq(matrix: NDArray[np.float64], rhs: NDArray[np.float64]) -> NDArray[np.float64]:
    """Minimum-norm least-squares solution of ``matrix @ x = rhs``."""
    return np.asarray(np.linalg.lstsq(matrix, rhs, rcond=None)[0], dtype=np.float64)


def _null_space(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    """Orthonormal basis of the null space of ``matrix``, from its SVD.

    A singular value counts as zero below ``max(s) * eps * max(rows, cols)``, the
    threshold of ``scipy.linalg.null_space``; the basis is the matching rows of ``V^T``.
    """
    rows, cols = matrix.shape
    _, s, vt = np.linalg.svd(matrix, full_matrices=True)
    tol = (np.max(s) if s.size else 0.0) * np.finfo(np.float64).eps * max(rows, cols)
    rank = int(np.sum(s > tol))
    return np.asarray(vt[rank:].T, dtype=np.float64)


def _vertex_multipliers(
    grad: NDArray[np.float64],
    rows: NDArray[np.float64],
    m: int,
    free: NDArray[np.bool_],
    at_lower: NDArray[np.bool_],
    at_upper: NDArray[np.bool_],
    scale: float,
) -> NDArray[np.float64]:
    """Multipliers of ``rows`` with the largest sign margin, where the free set leaves them open.

    Stationarity on the free coordinates fixes them up to the null space of
    ``rows[:, free]^T``; over that small space a linear program maximises the smallest
    signed bound multiplier and active-row multiplier, so dual feasibility is tested
    for the best choice and a failure means no sign-feasible multipliers exist.
    """
    k = rows.shape[0]
    if free.any():
        base = _lstsq(rows[:, free].T, -grad[free])
        basis = _null_space(rows[:, free].T)
    else:
        base, basis = np.zeros(k), np.eye(k)
    blocked = at_lower ^ at_upper  # held with a sign to keep: a pinned asset is on both bounds
    sign = np.where(at_lower, 1.0, -1.0)[blocked]  # the sign the bound multiplier needs
    offset = np.concatenate([sign * (grad + rows.T @ base)[blocked], base[m:]])
    slope = np.vstack([sign[:, None] * (rows[:, blocked].T @ basis), basis[m:]])
    q = basis.shape[1]
    z = np.zeros(q)
    # The program is solved in units of its own offsets, z = size z' and t = size t', at
    # HiGHS's tightest feasibility tolerance: a margin it reports can then be wrong by at
    # most 1e-10 of the offsets, far below PASS_THRESHOLD. In absolute units its default
    # 1e-7 was the size of the data itself on a covariance of scale 1e-6: an answer off by
    # 4e-8 claimed a margin of 4e-8 where the best is 0, a false dual failure. With all
    # offsets zero, z = 0 already gives every margin zero.
    #
    # HiGHS does not always manage that tolerance: on dependent rows (#1071) it can call the
    # program unbounded, though it is feasible (t' free below) and bounded (t' capped, and
    # the only cost), or report as optimal a z' of size 1e11 that violates its rows by 80.
    # So the margin a solution reaches is measured, not taken from HiGHS: a solution that
    # reaches the margin it claims, to its tolerance, is taken; otherwise the next, looser
    # tolerance is tried, and the best margin found is kept. z = 0, the minimum-norm
    # multipliers, is the start, so the program can only improve on it.
    size = float(np.max(np.abs(offset), initial=0.0))
    if q and size > 0:
        scaled = offset / size
        best = float(np.min(scaled))
        for tolerance in _LP_TOLERANCES:
            # maximise t' subject to offset / size + slope z' >= t', with t' at most scale / size
            lp = linprog(
                c=np.r_[np.zeros(q), -1.0],
                A_ub=np.hstack([-slope, np.ones((len(offset), 1))]),
                b_ub=scaled,
                bounds=[(None, None)] * q + [(None, scale / size)],
                feasibility_tolerance=tolerance,
            )
            if lp.status != 0:
                continue
            candidate = np.asarray(lp.x[:q], dtype=np.float64)
            reached = float(np.min(scaled + slope @ candidate))
            if reached > best:
                best, z = reached, size * candidate
            if reached >= lp.x[q] - 10 * tolerance:  # pragma: no mutate
                break
    return base + basis @ z


# Points are certified in blocks: one operator product per block, and each ``n x points``
# array of a block (and its stacked multiplier SVD) holds about this many entries, so a
# block peaks at about 2 MiB whatever n is. Larger blocks are barely faster and cost
# memory: 250k entries peak at ~21 MiB, more than ten times the working memory of a factor
# trace at n = 2560, for 5% less time; 4M entries at n = 2000 peak at ~350 MiB.
_BLOCK_ENTRIES = 25_000  # pragma: no mutate


@dataclass(frozen=True)
class _Program:
    """The data of ``min 1/2 w'Sw - (q + lam mu)'w`` s.t. ``Aw = b, Gw <= h, l <= w <= u``.

    ``matvec`` applies ``S`` to one point or to a block of them, and ``tol`` is the distance
    within which a bound or an inequality row counts as active.
    """

    matvec: _MatVec
    mean: NDArray[np.float64]
    q: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    a: NDArray[np.float64]
    b: NDArray[np.float64]
    g: NDArray[np.float64]
    h: NDArray[np.float64]
    tol: float


@dataclass(frozen=True)
class _ActiveSets:
    """The active set of every point of a block, one column per point."""

    at_lower: NDArray[np.bool_]
    at_upper: NDArray[np.bool_]
    free: NDArray[np.bool_]
    slack: NDArray[np.float64]  # G w - h
    active: NDArray[np.bool_]  # the inequality rows within tol of h


def _active_sets(weights: NDArray[np.float64], program: _Program) -> _ActiveSets:
    """Read each point's active bounds and inequality rows off its weights."""
    at_upper, at_lower = bound_masks(weights, program.lower[:, None], program.upper[:, None], program.tol)
    slack = program.g @ weights - program.h[:, None]
    return _ActiveSets(at_lower, at_upper, ~(at_lower | at_upper), slack, np.abs(slack) <= program.tol)


def _gradient(
    weights: NDArray[np.float64], lams: NDArray[np.float64], program: _Program
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the objective's gradient at each point, and the scale its residuals are relative to."""
    mean, q = program.mean, program.q
    sw = np.asarray(program.matvec(weights), dtype=np.float64).reshape(weights.shape)
    grad = sw - q[:, None] - lams[None, :] * mean[:, None]
    scale = np.max(
        [
            np.ones_like(lams),
            np.max(np.abs(sw), axis=0, initial=0.0),
            np.full_like(lams, float(np.max(np.abs(q), initial=0.0))),
            lams * float(np.max(np.abs(mean), initial=0.0)),
        ],
        axis=0,
    )
    return grad, scale


def _multipliers(
    grad: NDArray[np.float64],
    scale: NDArray[np.float64],
    rows: NDArray[np.float64],
    sets: _ActiveSets,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Return each point's multipliers of ``rows = [A; G]``, and which points are vertices.

    Each point's rows ``[A; G_active]`` restricted to its free coordinates are padded to one
    shape (inactive rows and fixed coordinates zeroed), which adds only zero singular values.
    One stacked SVD then gives every point's rank, at the cutoff of :func:`numpy.linalg.lstsq`
    and :func:`numpy.linalg.matrix_rank` (``s_max * eps * max(free, active rows)``), and its
    minimum-norm multipliers. A point whose rank falls short of its rows is a vertex, and
    takes its multipliers from :func:`_vertex_multipliers`.
    """
    k, points = rows.shape[0], grad.shape[1]
    m = k - sets.active.shape[0]
    free = sets.free
    on = np.vstack([np.ones((m, points), dtype=bool), sets.active])  # (k, P)
    count = on.sum(axis=0)
    mult = np.zeros((k, points))
    vertex = count > 0
    if k:
        # (P, n, k): the rows of point p on its free coordinates, transposed and padded with zeros
        stacked = (rows.T[None, :, :] * free.T[:, :, None]) * on.T[:, None, :]
        u, sv, vt = np.linalg.svd(stacked, full_matrices=False)
        cutoff = sv[:, :1] * np.finfo(np.float64).eps * np.maximum(free.sum(axis=0), count)[:, None]
        kept = sv > cutoff
        vertex = kept.sum(axis=1) < count
        inv = np.where(kept, 1.0 / np.where(kept, sv, 1.0), 0.0)
        projected = np.einsum("pnj,np->pj", u, -(grad * free))  # U^T rhs, per point
        mult = np.einsum("pji,pj->ip", vt, inv * projected)  # V S^+ U^T rhs: the minimum-norm solution
    for j in np.flatnonzero(vertex):
        index = np.flatnonzero(on[:, j])
        mult[:, j] = 0.0
        mult[index, j] = _vertex_multipliers(
            grad[:, j], rows[index], m, free[:, j], sets.at_lower[:, j], sets.at_upper[:, j], scale[j]
        )
    return mult, vertex


def _primal(weights: NDArray[np.float64], program: _Program, sets: _ActiveSets) -> NDArray[np.float64]:
    """The largest violation of a bound, equality or inequality at each point."""
    primal: NDArray[np.float64] = np.max(
        [
            np.max(np.maximum(program.lower[:, None] - weights, 0.0), axis=0, initial=0.0),
            np.max(np.maximum(weights - program.upper[:, None], 0.0), axis=0, initial=0.0),
            np.max(np.abs(program.a @ weights - program.b[:, None]), axis=0, initial=0.0),
            np.max(np.maximum(sets.slack, 0.0), axis=0, initial=0.0),
        ],
        axis=0,
    )
    return primal


def _dual_and_complementarity(
    full: NDArray[np.float64],
    ineq_mult: NDArray[np.float64],
    weights: NDArray[np.float64],
    program: _Program,
    sets: _ActiveSets,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The largest sign violation of a multiplier, and multiplier-slack product, at each point.

    ``full`` is the gradient of the Lagrangian without the bound terms, which the bound
    multipliers balance; ``ineq_mult`` holds the multipliers of the inequality rows.
    """
    at_lower, at_upper = sets.at_lower, sets.at_upper
    # A pinned asset (on both bounds) takes any multiplier: neither is tested.
    nu_lower = np.where(at_lower & ~at_upper, full, 0.0)  # multiplier of l <= w: must be >= 0
    nu_upper = np.where(at_upper & ~at_lower, -full, 0.0)  # multiplier of w <= u: must be >= 0
    eta = np.where(sets.active, ineq_mult, 0.0)  # multipliers of the active inequality rows: >= 0
    dual = np.max(
        [
            np.max(np.maximum(-nu_lower, 0.0), axis=0, initial=0.0),
            np.max(np.maximum(-nu_upper, 0.0), axis=0, initial=0.0),
            np.max(np.maximum(-eta, 0.0), axis=0, initial=0.0),
        ],
        axis=0,
    )
    # Slacks are masked to the active set before the product: an infinite bound has an
    # infinite slack, and 0 * inf would turn an inactive coordinate's term into nan.
    to_lower = np.where(at_lower, weights - program.lower[:, None], 0.0)
    to_upper = np.where(at_upper, program.upper[:, None] - weights, 0.0)
    complementarity = np.max(
        [
            np.max(np.abs(nu_lower * to_lower), axis=0, initial=0.0),
            np.max(np.abs(nu_upper * to_upper), axis=0, initial=0.0),
            np.max(np.abs(eta * np.where(sets.active, sets.slack, 0.0)), axis=0, initial=0.0),
        ],
        axis=0,
    )
    return dual, complementarity


def _block(weights: NDArray[np.float64], lams: NDArray[np.float64], program: _Program) -> KKTResiduals:
    """The largest KKT residuals of ``program`` over a block of points.

    Each column of ``weights`` is one point, at the matching entry of ``lams``. Every point
    is tested on its own active set; the work is shared only in its shape: one operator
    product and one stacked SVD (see :func:`_multipliers`) cover the block.

    Returns the largest residual of each condition over the block's points, as
    :meth:`KKTResiduals.including` would fold them one at a time (a NaN residual is
    skipped, as there), without building a :class:`PointResiduals` per point.
    """
    sets = _active_sets(weights, program)
    grad, scale = _gradient(weights, lams, program)
    rows = np.vstack([program.a, program.g])
    mult, vertex = _multipliers(grad, scale, rows, sets)
    full = grad + rows.T @ mult  # gradient of the Lagrangian without the bound terms
    ineq_mult = mult[program.a.shape[0] :]
    dual, complementarity = _dual_and_complementarity(full, ineq_mult, weights, program, sets)
    stationarity = np.max(np.abs(np.where(sets.free, full, 0.0)), axis=0, initial=0.0)
    return KKTResiduals(
        points=int(lams.size),
        vertices=int(np.count_nonzero(vertex)),
        primal=_largest(_primal(weights, program, sets)),
        stationarity=_largest(stationarity / scale),
        dual=_largest(dual / scale),
        complementarity=_largest(complementarity / scale),
    )


def _largest(values: NDArray[np.float64]) -> float:
    """The largest entry, at least ``0``, skipping NaN as ``max(0.0, ...)`` folded point by point does."""
    return float(np.nanmax(values, initial=0.0))


def _merged(first: KKTResiduals, second: KKTResiduals) -> KKTResiduals:
    """The residuals of two disjoint sets of points together."""
    return KKTResiduals(
        points=first.points + second.points,
        vertices=first.vertices + second.vertices,
        primal=max(first.primal, second.primal),
        stationarity=max(first.stationarity, second.stationarity),
        dual=max(first.dual, second.dual),
        complementarity=max(first.complementarity, second.complementarity),
    )


def _fold(
    points: Iterable[tuple[float, NDArray[np.float64]]],
    certify_block: Callable[[NDArray[np.float64], NDArray[np.float64]], KKTResiduals],
    width: int,
) -> KKTResiduals:
    """Certify ``points`` in blocks of ``width`` columns and fold their residuals together.

    The points are drawn one block at a time, so a lazy ``points`` never holds more than a
    block: a trace of about ``n`` turning points has about ``n`` points of ``n`` weights,
    which held at once would cost the ``O(n^2)`` memory the structured backends avoid.
    """
    residuals = KKTResiduals()
    stream = iter(points)
    while chunk := list(islice(stream, width)):
        lams = np.array([lam for lam, _ in chunk])
        weights = np.column_stack([w for _, w in chunk])
        residuals = _merged(residuals, certify_block(weights, lams))
    return residuals


def _width(n: int, rows: int) -> int:
    """Points per block, so that the stacked ``(points, n, rows)`` SVD input stays bounded."""
    return max(1, _BLOCK_ENTRIES // max(1, n * rows))


def trace_points(cla: SolvedProblem) -> list[tuple[float, NDArray[np.float64]]]:
    """Return the ``(lambda, w)`` pairs :func:`certify` tests on a trace.

    Three interior points of every segment of positive length, interpolated between its
    turning points, and the start at one, two and four times the first finite ``lambda``.
    Zero-length steps at a tie are skipped. Above the first finite ``lambda`` the start is
    held still, and the ``lambda`` at which a fixed point is optimal form an interval (its
    KKT conditions are linear in ``lambda`` and the multipliers together), so the start
    optimal at the first finite ``lambda`` and at four times it is optimal in between.

    Args:
        cla: A solved problem.

    Returns:
        The points, in order of decreasing ``lambda``.
    """
    return list(_trace_points(cla, _FRACTIONS))


def _trace_points(
    cla: SolvedProblem, fractions: tuple[float, ...], above: tuple[float, ...] = _ABOVE
) -> Iterator[tuple[float, NDArray[np.float64]]]:
    """Yield the points of :func:`trace_points`.

    ``fractions`` of every segment are its interior points, and the start is tested at
    ``above`` times the first finite ``lambda``.
    """
    tps = cla.turning_points
    finite = [tp.lamb for tp in tps if np.isfinite(tp.lamb)]
    for hi, lo in pairwise(tps):
        if not np.isfinite(hi.lamb):
            yield from ((c * finite[0], hi.weights) for c in above)
            continue
        if hi.lamb - lo.lamb <= 1e-12 * max(1.0, abs(hi.lamb)):  # pragma: no mutate
            continue
        yield from ((lo.lamb + f * (hi.lamb - lo.lamb), lo.weights + f * (hi.weights - lo.weights)) for f in fractions)


def _as_matvec(covariance: NDArray[np.float64] | QuadraticForm, n: int) -> _MatVec:
    """Return ``w -> Sigma @ w`` for a dense covariance or a ``QuadraticForm``, checking its size."""
    if isinstance(covariance, QuadraticForm):
        size = (covariance.n, covariance.n)
        op = covariance

        def matvec(w: NDArray[np.float64]) -> NDArray[np.float64]:
            return np.asarray(op.matvec(w), dtype=np.float64)

    else:
        matrix = np.asarray(covariance, dtype=np.float64)
        size = matrix.shape

        def matvec(w: NDArray[np.float64]) -> NDArray[np.float64]:
            return matrix @ w

    if size != (n, n):
        msg = f"covariance must be {n} x {n} to certify a problem with {n} assets, got shape {size}"
        raise ValueError(msg)
    return matvec


def certify(
    cla: SolvedProblem,
    covariance: NDArray[np.float64] | QuadraticForm | None = None,
    *,
    tol: float = ACTIVE_TOL,
) -> KKTResiduals:
    """Test a traced frontier against the KKT conditions of its problem.

    Args:
        cla: A solved problem.
        covariance: The covariance to certify against, dense or a ``QuadraticForm``.
            ``None`` (the default) uses the one the frontier was traced with; pass an
            explicit dense matrix to check a structured backend as well.
        tol: A weight within ``tol`` of a bound, or a row within ``tol`` of ``h``, is
            taken as active.

    Returns:
        The largest residual of each condition over the points of :func:`trace_points`.
        :meth:`KKTResiduals.holds` compares them with a threshold.

    Raises:
        ValueError: If ``covariance`` is not ``n x n``.

    Example:
        >>> import numpy as np
        >>> from cvxcla import CLA
        >>> from cvxcla.certificate import certify
        >>> cla = CLA(mean=np.array([0.1, 0.2, 0.15]), covariance=np.diag([0.04, 0.09, 0.0625]),
        ...           lower_bounds=np.zeros(3), upper_bounds=np.ones(3),
        ...           a=np.ones((1, 3)), b=np.ones(1))
        >>> certify(cla).holds()
        True
    """
    return _residuals(cla, covariance, tol, _FRACTIONS)


def check_optimal(cla: SolvedProblem) -> KKTResiduals:
    """The safety net every trace runs: the certificate on one interior point per segment.

    Along a segment the weights and ``lambda`` are affine, and so are the KKT residuals,
    so a segment off the frontier shows it at its midpoint; testing that one point costs a
    third of :func:`certify`. The held start is tested at the two ends of the range
    :func:`certify` samples, one and four times the first finite ``lambda``: the ``lambda``
    at which it is optimal form an interval, so the point between adds nothing (and each
    costs a linear program when the start is a vertex). The trace raises when the result does not hold at
    :data:`OPTIMALITY_THRESHOLD`.

    Args:
        cla: A solved problem.

    Returns:
        The residuals of the midpoints and of the maximum-return vertex.
    """
    return _residuals(cla, None, ACTIVE_TOL, _MIDPOINT, _ABOVE_ENDS)


def require_optimal(cla: SolvedProblem) -> None:
    """Refuse a frontier that is not optimal (see :func:`check_optimal`).

    Round-off can lead the walk off its path without any per-step check noticing: the
    turning points stay feasible, but the segments between them are not optimal. The
    KKT conditions at the midpoint of every segment catch that, at about a third of the
    cost of :func:`certify`.

    Args:
        cla: A solved problem.

    Raises:
        OptimalityError: If a residual exceeds :data:`OPTIMALITY_THRESHOLD`.
    """
    residuals = check_optimal(cla)
    if not residuals.holds(OPTIMALITY_THRESHOLD):
        msg = (
            f"The traced frontier is not optimal: its largest KKT residual is {residuals.worst:.2g} "
            f"(primal {residuals.primal:.2g}, stationarity {residuals.stationarity:.2g}, dual "
            f"{residuals.dual:.2g}). Round-off led the trace off its path, which happens on a "
            "near-singular covariance or near-duplicate assets; a small ridge on the covariance "
            "or a tiny perturbation of the returns usually helps."
        )
        raise OptimalityError(msg)


def _residuals(
    cla: SolvedProblem,
    covariance: NDArray[np.float64] | QuadraticForm | None,
    tol: float,
    fractions: tuple[float, ...],
    above: tuple[float, ...] = _ABOVE,
) -> KKTResiduals:
    """The certificate of :func:`certify`, testing ``fractions`` of every segment and the start at ``above``."""
    n = cla.dimension
    matvec = _as_matvec(cla.covariance_operator if covariance is None else covariance, n)
    q, a, b, g, h = _constraints(cla)
    program = _Program(matvec, cla.mean, q, cla.lower_bounds, cla.upper_bounds, a, b, g, h, tol)
    points = _trace_points(cla, fractions, above)
    if cla.leverage is None:
        return _fold(points, lambda w, lams: _block(w, lams, program), _width(n, a.shape[0] + g.shape[0]))
    return _certify_leveraged(program, cla.leverage, points)


def _constraints(
    cla: SolvedProblem,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(q, a, b, g, h)`` of a problem, with empty arrays for the parts it does not set."""
    n = cla.dimension
    g = np.zeros((0, n)) if cla.g is None else np.atleast_2d(np.asarray(cla.g, dtype=np.float64))
    h = np.zeros(0) if cla.h is None else np.atleast_1d(np.asarray(cla.h, dtype=np.float64))
    q = np.zeros(n) if cla.q is None else np.asarray(cla.q, dtype=np.float64)
    return q, np.atleast_2d(cla.a), np.atleast_1d(cla.b), g, h


def _legs(
    lower: NDArray[np.float64], upper: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.int_], NDArray[np.float64]]:
    """Return the lift ``P``, the leg bounds, and each leg's asset and sign.

    An asset with a positive upper bound has a long leg, one with a negative lower bound a
    short leg. A long leg carries ``[max(l, 0), max(u, 0)]``, a short leg
    ``[max(-u, 0), max(-l, 0)]``: an asset whose box straddles zero gets both legs from 0,
    one on a single side gets one.
    """
    long, short = np.flatnonzero(upper > 0), np.flatnonzero(lower < 0)
    leg_asset = np.concatenate([long, short])
    leg_sign = np.concatenate([np.ones(long.size), -np.ones(short.size)])
    lift = np.zeros((lower.size, leg_asset.size))
    lift[leg_asset, np.arange(leg_asset.size)] = leg_sign
    leg_lower = np.maximum(np.concatenate([lower[long], -upper[short]]), 0.0)
    leg_upper = np.maximum(np.concatenate([upper[long], -lower[short]]), 0.0)
    return lift, leg_lower, leg_upper, leg_asset, leg_sign


def _certify_leveraged(
    program: _Program, leverage: float, points: Iterable[tuple[float, NDArray[np.float64]]]
) -> KKTResiduals:
    """Certify a leverage-capped trace on its long/short lift, where the cap is one more row."""
    lift, leg_lower, leg_upper, leg_asset, leg_sign = _legs(program.lower, program.upper)

    def lifted(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return lift.T @ program.matvec(lift @ x)

    legs = replace(
        program,
        matvec=lifted,
        mean=lift.T @ program.mean,
        q=lift.T @ program.q,
        lower=leg_lower,
        upper=leg_upper,
        a=program.a @ lift,
        g=np.vstack([program.g @ lift, np.ones((1, lift.shape[1]))]),  # G P x <= h, then the cap 1'x <= c
        h=np.concatenate([program.h, [leverage]]),
    )

    def block(w: NDArray[np.float64], lams: NDArray[np.float64]) -> KKTResiduals:
        x = np.maximum(leg_sign[:, None] * w[leg_asset], 0.0)
        return _block(x, lams, legs)

    return _fold(points, block, _width(lift.shape[1], legs.a.shape[0] + legs.g.shape[0]))
