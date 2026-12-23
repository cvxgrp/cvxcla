"""The start of a trace whose maximum return is attained on a face.

When returns tie on a whole face of the first linear program, the maximum-return
vertex is not the limit of the path at ``lambda = inf``. :func:`tied_start` detects
that case. The limit is the end of a CLA on the face: :func:`face_problem` sets that CLA
up, with :class:`FaceShift` making the covariance usable there,
:meth:`cvxcla.cla.CLA._face_minimiser` traces it, and :func:`face_vertex` turns its end
into the first turning point.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ._kkt import Segment
from ._linalg import DenseOperator
from ._projection import snap_to_bounds
from .first import reject_degenerate_vertex, vertex_partition
from .operators import QuadraticForm
from .types import TurningPoint


def tied_start(segment: Segment, lam_scale: float, mu_scale: float) -> bool:
    """Whether the first segment holds a tied asset on a bound it should leave at ``lambda = inf``.

    An asset whose multiplier has no slope in ``lambda`` (``delta = 0``: its return ties
    with the free assets') and the wrong sign in its intercept ``gamma`` should have left
    its bound before the trace starts.

    Args:
        segment: The critical-line segment at the maximum-return vertex.
        lam_scale: The natural scale of ``lambda``.
        mu_scale: The natural scale of the returns.

    Returns:
        True if some asset is tied and on the wrong side of its bound.
    """
    root = float(np.sqrt(np.finfo(np.float64).eps))
    floor = root * max(lam_scale * mu_scale, float(np.max(np.abs(segment.gamma), initial=0.0)))
    tied = np.abs(segment.delta) <= root * mu_scale
    on_lower, on_upper = segment.at_lower & ~segment.at_upper, segment.at_upper & ~segment.at_lower  # pinned: both
    wrong = (on_lower & (segment.gamma < -floor)) | (on_upper & (segment.gamma > floor))
    return bool(np.any(tied & wrong))


class FaceShift(QuadraticForm):
    """The form ``base + c u u^T``, which agrees with ``base`` on ``u^T w = const`` up to a constant.

    On a face of constant return the shift adds curvature along every direction that changes
    the return, so a free block that is singular only along such a direction (both legs of a
    split coefficient, ``e_j+ + e_j-``, under a constant ``-1`` return) is not singular here.
    Products go through ``base``; a free-block solve forms the free block, which is small.

    Attributes:
        base: The unshifted form.
        u: The direction of the shift (the returns).
        c: Its weight.
    """

    def __init__(self, base: QuadraticForm, u: NDArray[np.float64], c: float) -> None:
        """Wrap ``base`` with the shift ``c u u^T``."""
        self.base = base
        self.u = u
        self.c = c

    @property
    def n(self) -> int:
        """Dimension of the form."""
        return int(self.base.n)

    def matvec(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return ``(base + c u u^T) x``."""
        return self.block_matvec(np.arange(self.n), np.arange(self.n), x)

    def block_matvec(self, rows: object, cols: object, v: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the ``(rows, cols)`` block of the shifted form applied to ``v``."""
        rows = np.asarray(rows, dtype=np.intp)
        cols = np.asarray(cols, dtype=np.intp)
        v = np.asarray(v, dtype=np.float64)
        shift = np.multiply.outer(self.c * self.u[rows], self.u[cols] @ v)
        return np.asarray(self.base.block_matvec(rows, cols, v), dtype=np.float64) + shift

    def _block(self, free: object) -> DenseOperator:
        """The free block as a dense form."""
        index = np.asarray(free, dtype=np.intp)
        return DenseOperator(self.block_matvec(index, index, np.eye(index.size)))

    def solve_free(self, free: object, rhs: NDArray[np.float64]) -> NDArray[np.float64]:
        """Solve on the free block."""
        index = np.asarray(free, dtype=np.intp)
        return np.asarray(self._block(index).solve_free(np.arange(index.size), rhs), dtype=np.float64)

    def rcond_free(self, free: object) -> float:
        """Reciprocal condition number of the free block."""
        index = np.asarray(free, dtype=np.intp)
        return float(self._block(index).rcond_free(np.arange(index.size)))


def face_problem(
    mean: NDArray[np.float64],
    covariance: QuadraticForm,
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    first: TurningPoint,
    scales: tuple[float, float],
    well_conditioned: bool,
) -> tuple[NDArray[np.float64], QuadraticForm, NDArray[np.float64], NDArray[np.float64]]:
    """The CLA whose ``lambda = 0`` end is the limit of the path at ``lambda = inf``.

    For large ``lambda`` the program ``min w^T Sigma w / 2 - (q + lambda mean)^T w`` is
    solved, to leading order, by any maximum-return point, and to the next order by the one
    that minimises ``w^T Sigma w / 2 - q^T w`` over the face ``mean^T w = mean^T first``. That
    point is the ``lambda = 0`` end of a CLA on the face, traced under a generic tilt so its
    own start is a unique vertex. On the face ``mean^T w`` is constant, so a covariance
    that is singular there is first shifted by ``c mean mean^T`` (see :class:`FaceShift`),
    which changes the face's objective by a constant only.

    Args:
        mean: The returns the trace runs on.
        covariance: The covariance backend.
        a: The equality rows.
        b: Their right-hand side.
        first: The maximum-return vertex.
        scales: The natural scales of ``lambda`` and of the returns.
        well_conditioned: Whether every free block of ``covariance`` is safe to solve.

    Returns:
        The tilt, the covariance, and the equality system of the CLA on the face. Bounds,
        inequality rows and the linear term are those of the original problem.
    """
    lam_scale, mu_scale = scales
    tilt: NDArray[np.float64] = np.random.default_rng(0).standard_normal(mean.shape) * mu_scale
    if not well_conditioned:
        covariance = FaceShift(covariance, mean, lam_scale / mu_scale)
    return tilt, covariance, np.vstack([a, mean]), np.append(b, float(mean @ first.weights))


def face_vertex(
    weights: NDArray[np.float64],
    active_ineq: NDArray[np.bool_],
    end_free: NDArray[np.bool_],
    first: TurningPoint,
    mean: NDArray[np.float64],
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    g: NDArray[np.float64],
    h: NDArray[np.float64],
    tol: float,
) -> TurningPoint:
    """Turn the end of the face trace into the vertex the trace starts from.

    The free set is the assets strictly inside their box at that point, not the face trace's
    own free set: there the row ``mean^T w`` can pin an asset that sits on a bound, which
    nothing pins here. On the interior assets the returns are a combination of the active
    rows (moving them along the face keeps the maximum), so the first segment holds the
    point still until an asset with a nonzero slope leaves its bound. The active rows are
    the face trace's.

    Args:
        weights: The end point of the face trace.
        active_ineq: Its active inequality rows.
        end_free: Its free assets.
        first: The maximum-return vertex.
        mean: The returns the trace runs on.
        lower: Per-asset lower bounds.
        upper: Per-asset upper bounds.
        a: The equality rows of the original problem.
        b: Their right-hand side.
        g: The inequality rows.
        h: Their right-hand side.
        tol: The trace's tolerance.

    Returns:
        The first turning point, with its blocked weights exactly on their bounds.
    """
    # A row the maximum-return vertex binds stays active where it is still tight: the
    # face trace's own row mean^T w = const can make it redundant there, so that trace
    # may release it, but without it the returns of the free assets need not lie in the
    # span of the active rows, and the first segment would not hold the point still.
    tight = np.abs(g @ weights - h) <= tol  # pragma: no mutate
    active_ineq = active_ineq | (first.active_ineq & tight)
    free = (weights > lower + tol) & (weights < upper - tol)
    # Where the point sits on a vertex, complete the basis from the face trace's free set.
    rows = np.vstack([a, g[active_ineq]])
    freed, _ = vertex_partition(rows, free, end_free & ~free, np.zeros(rows.shape[0], dtype=bool), -mean)
    free = free | freed
    reject_degenerate_vertex(a, g, free, active_ineq)
    # The face trace's round-off can leave a blocked weight a hair off its bound.
    rhs = np.concatenate([b, h[active_ineq]])
    weights = snap_to_bounds(weights, free, lower, upper, rows, rhs)
    return TurningPoint(free=free, weights=weights, active_ineq=active_ineq)
