"""Optimality check shared by the CLA test modules."""

import itertools

import numpy as np

from cvxcla._lasso_bounded import kkt_violation


def kkt_midpoints(cla, cov):
    """The worst optimality violation over the segment midpoints, by the LP certificate.

    :func:`cvxcla._lasso_bounded.kkt_violation` with ``gram = Sigma``, ``xty = lambda mean``
    and no penalty checks the portfolio QP's conditions: a zero gradient on the interior
    assets and the sign of each bound, with the best equality multipliers.
    """
    n = cla.dimension
    worst = 0.0
    for prev, tp in itertools.pairwise(cla.turning_points):
        if np.isfinite(prev.lamb):
            lam, w = 0.5 * (prev.lamb + tp.lamb), 0.5 * (prev.weights + tp.weights)
            empty = (np.zeros((0, n)), np.zeros(0))
            violation = kkt_violation(
                cov, lam * cla.mean, 0.0, w, cla.a, cla.b, *empty, cla.lower_bounds, cla.upper_bounds
            )
            worst = max(worst, violation)
    return worst
