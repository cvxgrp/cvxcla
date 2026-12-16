"""The start of a trace whose maximum return is attained on a face.

When returns tie on a whole face of the first linear program, the maximum-return
vertex is not the limit of the path at ``lambda = inf``. :func:`tied_start` detects
that case, and :class:`FaceShift` makes the covariance usable on the face, where
:meth:`cvxcla.cla.CLA._face_minimiser` traces a CLA to find the limit.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ._kkt import Segment
from ._linalg import DenseOperator
from .operators import QuadraticForm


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
