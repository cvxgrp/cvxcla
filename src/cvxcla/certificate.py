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

At run time the CLA checks each turning point for feasibility, and ends every trace with
:func:`check_optimal`: the same KKT conditions at the midpoint of each segment and at the
maximum-return vertex, raising :class:`~cvxcla.OptimalityError` on a failure.
:func:`certify` is the stronger, and slower, test: it checks three interior points per
segment instead of one, takes a tolerance for the active set, and accepts an independent
covariance. Its cost is a small least-squares solve per point, and a linear program at
points whose free coordinates leave the multipliers undetermined.
"""

from ._kkt_residuals import PASS_THRESHOLD, KKTResiduals, PointResiduals
from ._optimality import (
    ACTIVE_TOL,
    OPTIMALITY_THRESHOLD,
    certify,
    check_optimal,
    trace_points,
)

__all__ = [
    "ACTIVE_TOL",
    "OPTIMALITY_THRESHOLD",
    "PASS_THRESHOLD",
    "KKTResiduals",
    "PointResiduals",
    "certify",
    "check_optimal",
    "trace_points",
]
