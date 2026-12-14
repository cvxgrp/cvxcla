"""An independent Karush--Kuhn--Tucker certificate for a traced frontier.

:func:`certify` tests a solved :class:`~cvxcla.CLA` against the optimality conditions of
the problem it was given,

    ``min 1/2 w' Sigma w - (q + lambda mu)' w``  s.t.  ``A w = b, G w <= h, l <= w <= u``,

at interior points of every segment of the trace (the weights are affine in ``lambda``
between turning points, so the points are interpolations) and at two values of
``lambda`` above the first finite turning point. It uses neither the multipliers nor the
free/blocked partition the CLA recorded: the active set is read off the weights, and
the multipliers are solved for afresh. The covariance enters only through products
``Sigma @ w``, so any :data:`~cvxcla.QuadraticForm` works; passing a different (for
instance dense) covariance from the one the frontier was traced with checks the
backend as well as the trace.

With a gross-exposure cap (``leverage``) the conditions are those of the lifted
long/short problem, built here independently of the CLA's own lift: every asset whose
box straddles zero is split into legs ``x+ = max(w, 0)`` and ``x- = max(-w, 0)``, and
``||w||_1 <= c`` becomes the row ``1' x <= c``.

At run time the CLA checks each turning point for feasibility only; this certificate
is the stronger, and slower, test of optimality. Its cost is a small least-squares
solve per point, and a linear program at points whose free coordinates leave the
multipliers undetermined.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

from ._lp import linprog
from .cla import CLA
from .operators import QuadraticForm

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
_ABOVE = (2.0, 4.0)  # multiples of the first finite lambda tested above it

_MatVec = Callable[[NDArray[np.float64]], NDArray[np.float64]]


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
    tol = (s.max() if s.size else 0.0) * np.finfo(np.float64).eps * max(rows, cols)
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
    blocked = at_lower | at_upper
    sign = np.where(at_lower, 1.0, -1.0)[blocked]  # the sign the bound multiplier needs
    offset = np.concatenate([sign * (grad + rows.T @ base)[blocked], base[m:]])
    slope = np.vstack([sign[:, None] * (rows[:, blocked].T @ basis), basis[m:]])
    q = basis.shape[1]
    z = np.zeros(q)
    if q and len(offset):
        # maximise t subject to offset + slope z >= t, with t at most the scale
        lp = linprog(
            c=np.r_[np.zeros(q), -1.0],
            A_ub=np.hstack([-slope, np.ones((len(offset), 1))]),
            b_ub=offset,
            bounds=[(None, None)] * q + [(None, scale)],
        )
        if lp.status == 0:
            z = np.asarray(lp.x[:q], dtype=np.float64)
    return base + basis @ z


def _point(
    w: NDArray[np.float64],
    lam: float,
    matvec: _MatVec,
    mean: NDArray[np.float64],
    q: NDArray[np.float64],
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    g: NDArray[np.float64],
    h: NDArray[np.float64],
    tol: float,
) -> PointResiduals:
    """KKT residuals of ``min 1/2 w'Sw - (q + lam mu)'w`` s.t. ``Aw = b, Gw <= h, l <= w <= u`` at ``w``."""
    at_lower = np.abs(w - lower) <= tol
    at_upper = (np.abs(w - upper) <= tol) & ~at_lower
    free = ~(at_lower | at_upper)
    slack = g @ w - h
    active = np.abs(slack) <= tol

    sw = matvec(w)
    grad = sw - q - lam * mean
    scale = max(
        1.0,
        float(np.max(np.abs(sw), initial=0.0)),
        float(np.max(np.abs(q), initial=0.0)),
        lam * float(np.max(np.abs(mean), initial=0.0)),
    )
    rows = np.vstack([a, g[active]])
    m = a.shape[0]
    # With no free coordinate the rank is 0: older NumPy cannot take the rank of a (k, 0) matrix.
    vertex = bool(rows.shape[0] > 0 and (not free.any() or np.linalg.matrix_rank(rows[:, free]) < rows.shape[0]))
    if vertex:
        mult = _vertex_multipliers(grad, rows, m, free, at_lower, at_upper, scale)
    else:
        mult = _lstsq(rows[:, free].T, -grad[free]) if rows.shape[0] else np.zeros(0)
    full = grad + rows.T @ mult  # gradient of the Lagrangian without the bound terms
    nu_lower = full[at_lower]  # multiplier of l <= w: must be >= 0
    nu_upper = -full[at_upper]  # multiplier of w <= u: must be >= 0
    eta = mult[m:]  # multipliers of the active inequality rows: >= 0

    primal = max(
        float(np.max(np.maximum(lower - w, 0.0), initial=0.0)),
        float(np.max(np.maximum(w - upper, 0.0), initial=0.0)),
        float(np.max(np.abs(a @ w - b), initial=0.0)),
        float(np.max(np.maximum(slack, 0.0), initial=0.0)),
    )
    dual = max(
        float(np.max(np.maximum(-nu_lower, 0.0), initial=0.0)),
        float(np.max(np.maximum(-nu_upper, 0.0), initial=0.0)),
        float(np.max(np.maximum(-eta, 0.0), initial=0.0)),
    )
    complementarity = max(
        float(np.max(np.abs(nu_lower * (w - lower)[at_lower]), initial=0.0)),
        float(np.max(np.abs(nu_upper * (upper - w)[at_upper]), initial=0.0)),
        float(np.max(np.abs(eta * slack[active]), initial=0.0)),
    )
    return PointResiduals(
        primal=primal,
        stationarity=float(np.max(np.abs(full[free]), initial=0.0)) / scale,
        dual=dual / scale,
        complementarity=complementarity / scale,
        vertex=vertex,
    )


def trace_points(cla: CLA) -> list[tuple[float, NDArray[np.float64]]]:
    """Return the ``(lambda, w)`` pairs :func:`certify` tests on a trace.

    Three interior points of every segment of positive length, interpolated between its
    turning points, and the maximum-return vertex at two and four times the first finite
    ``lambda``. Zero-length steps at a tie are skipped.

    Args:
        cla: A solved problem.

    Returns:
        The points, in order of decreasing ``lambda``.
    """
    return _trace_points(cla, _FRACTIONS)


def _trace_points(cla: CLA, fractions: tuple[float, ...]) -> list[tuple[float, NDArray[np.float64]]]:
    """The points of :func:`trace_points`, with ``fractions`` of every segment as its interior points."""
    points: list[tuple[float, NDArray[np.float64]]] = []
    tps = cla.turning_points
    finite = [tp.lamb for tp in tps if np.isfinite(tp.lamb)]
    for hi, lo in pairwise(tps):
        if not np.isfinite(hi.lamb):
            points += [(c * finite[0], hi.weights) for c in _ABOVE]
            continue
        if hi.lamb - lo.lamb <= 1e-12 * max(1.0, abs(hi.lamb)):  # pragma: no mutate
            continue
        points += [(lo.lamb + f * (hi.lamb - lo.lamb), lo.weights + f * (hi.weights - lo.weights)) for f in fractions]
    return points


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
    cla: CLA,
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


def check_optimal(cla: CLA) -> KKTResiduals:
    """The safety net every trace runs: the certificate on one interior point per segment.

    Along a segment the weights and ``lambda`` are affine, and so are the KKT residuals,
    so a segment off the frontier shows it at its midpoint; testing that one point costs a
    third of :func:`certify`. The trace raises when the result does not hold at
    :data:`OPTIMALITY_THRESHOLD`.

    Args:
        cla: A solved problem.

    Returns:
        The residuals of the midpoints and of the maximum-return vertex.
    """
    return _residuals(cla, None, ACTIVE_TOL, _MIDPOINT)


def _residuals(
    cla: CLA, covariance: NDArray[np.float64] | QuadraticForm | None, tol: float, fractions: tuple[float, ...]
) -> KKTResiduals:
    """The certificate of :func:`certify`, testing ``fractions`` of every segment."""
    n = cla.dimension
    matvec = _as_matvec(cla.covariance_operator if covariance is None else covariance, n)
    q, a, b, g, h = _constraints(cla)
    residuals = KKTResiduals()
    points = _trace_points(cla, fractions)
    if cla.leverage is None:
        for lam, w in points:
            residuals = residuals.including(
                _point(w, lam, matvec, cla.mean, q, cla.lower_bounds, cla.upper_bounds, a, b, g, h, tol)
            )
        return residuals
    return _certify_leveraged(cla, points, matvec, q, a, b, g, h, tol)


def _constraints(
    cla: CLA,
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
    cla: CLA,
    points: list[tuple[float, NDArray[np.float64]]],
    matvec: _MatVec,
    q: NDArray[np.float64],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    g: NDArray[np.float64],
    h: NDArray[np.float64],
    tol: float,
) -> KKTResiduals:
    """Certify a leverage-capped trace on its long/short lift, where the cap is one more row."""
    lift, leg_lower, leg_upper, leg_asset, leg_sign = _legs(cla.lower_bounds, cla.upper_bounds)
    g_lift = np.vstack([g @ lift, np.ones((1, lift.shape[1]))])  # G P x <= h, then the cap 1'x <= c
    h_lift = np.concatenate([h, [cla.leverage]])

    def lifted(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return lift.T @ matvec(lift @ x)

    residuals = KKTResiduals()
    for lam, w in points:
        x = np.maximum(leg_sign * w[leg_asset], 0.0)
        point = _point(
            x, lam, lifted, lift.T @ cla.mean, lift.T @ q, leg_lower, leg_upper, a @ lift, b, g_lift, h_lift, tol
        )
        residuals = residuals.including(point)
    return residuals
