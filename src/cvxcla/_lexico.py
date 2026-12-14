"""Lexicographic tie-break for the Critical Line Algorithm's event walk.

The lowest-index rule makes the walk finite only when ties are exact; ties decided by
a floating-point window can be ordered inconsistently. The rule here resolves a tie the
way the lexicographic simplex method does, by a symbolic perturbation of the data.

Perturb the problem by ``eps^1, eps^2, ...`` along a fixed sequence of ``2n + p`` unit
directions: the linear term ``q`` of each asset, the box of each asset (both bounds
shifted together), and the right-hand side ``h`` of each inequality row. A segment's
intercepts (``r_alpha``, ``gamma``, ``eta_alpha``, the row slacks) are linear in that
data and its slopes do not depend on it, so every event's critical ``lambda`` becomes an
exact polynomial ``lambda + c_1 eps + c_2 eps^2 + ...`` whose coefficients are the
event's gradient along the directions. For small ``eps`` the perturbed problem has no
ties, so its walk cannot cycle, and comparing the vectors ``(lambda, c_1, c_2, ...)``
lexicographically is following it.

The perturbed walk fires the tied event with the largest perturbed ``lambda``. Every
other tied event lies below the current perturbed ``lambda`` (the critical ``lambda`` of
the step just taken), except that step's own reverse event, which lies exactly at it and
is masked separately (see :func:`cvxcla._events.mask_echo`), so the rule needs no
comparison with the current ``lambda``.

The leading key is the event's own ``lambda``, compared relative to its size: it
separates events the tie window merged but that are distinct (near ``lambda = 0`` the
window is absolute) at no cost. Only the events still tied after it get a gradient, one
reduced KKT solve each by the adjoint (the KKT matrix is symmetric): the gradient of
``u^T x + v^T nu`` over the right-hand side ``(rhs, d)`` of ``K [x; nu] = [rhs; d]`` is the
solution of ``K [y; z] = [u; v]``. Coefficients are compared to a relative tolerance per
direction, so the rule is as exact as the solves; events still tied after the last
direction fall back to the lowest index.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from ._kkt import Segment
from .operators import QuadraticForm, bordered_solve

# Two keys are equal when they agree to this fraction of the largest magnitude among them.
_RTOL = 1e-9


def _functional(
    cov: QuadraticForm, c: NDArray[np.float64], g: NDArray[np.float64], segment: Segment, i: int, col: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], int, float]:
    """The intercept of event ``(i, col)`` as ``a^T r_alpha + v^T nu - (own datum)``, and its slope.

    The critical ``lambda`` is ``-intercept / slope``. Returns ``(a, v, own, slope)``,
    where ``own`` is the perturbation direction that enters the intercept directly with
    coefficient ``-1``, or ``-1`` for none (an active row's multiplier).
    """
    n = segment.r_alpha.shape[0]
    m = c.shape[0] - int(np.count_nonzero(segment.active_ineq))
    a = np.zeros(n)
    v = np.zeros(c.shape[0])
    if i < n and col < 2:  # a free weight reaches a bound: w_i - bound_i
        a[i] = 1.0
        return a, v, n + i, float(segment.r_beta[i])
    if i < n:  # a blocked weight's multiplier: (Sigma r_alpha)_i + c_i^T nu - q_i
        a[i] = 1.0
        return cov.matvec(a), c[:, i].copy(), i, float(segment.delta[i])
    j = i - n
    if col == 0:  # an inactive row's slack: g_j r_alpha - h_j
        return g[j].copy(), v, 2 * n + j, float(g[j] @ segment.r_beta)
    v[m + int(np.count_nonzero(segment.active_ineq[:j]))] = 1.0  # an active row's multiplier
    return a, v, -1, float(segment.eta_beta[j])


def event_gradients(
    cov: QuadraticForm,
    a_eq: NDArray[np.float64],
    g: NDArray[np.float64],
    segment: Segment,
    events: NDArray[np.intp],
    dense: bool,
) -> NDArray[np.float64]:
    """The gradient of each event's critical ``lambda`` along the ``2n + p`` perturbation directions.

    Directions ``0 .. n-1`` perturb ``q``, ``n .. 2n-1`` shift an asset's box, and
    ``2n ..`` perturb ``h``. ``events`` holds ``(row, column)`` pairs of the event matrix
    (see :func:`cvxcla._events.segment_events`). The events are solved two at a time, as
    the two right-hand sides of one bordered solve.

    Returns:
        A ``(len(events), 2n + p)`` array.
    """
    n = segment.r_alpha.shape[0]
    p = g.shape[0]
    free = segment.free_in
    held = ~free
    c = np.vstack([a_eq, g[segment.active_ineq]])
    m = a_eq.shape[0]
    parts = [_functional(cov, c, g, segment, int(i), int(col)) for i, col in events]
    out = np.zeros((len(events), 2 * n + p))
    for start in range(0, len(parts), 2):
        pair = parts[start : start + 2]
        first, second = pair[0], pair[-1]  # an odd last event is solved twice, harmlessly
        y1, y2, z1, z2 = bordered_solve(
            cov, free, c[:, free], first[0][free], second[0][free], first[1], second[1], dense
        )
        for t, ((a, _, own, slope), y, z) in enumerate(zip(pair, (y1, y2), (z1, z2), strict=False)):
            grad = np.zeros(2 * n + p)
            grad[:n][free] = y  # through q_F
            y_full = np.zeros(n)
            y_full[free] = y
            # Through the held weights (their bounds): directly, via -Sigma_FB w_B and via -C_B w_B.
            grad[n : 2 * n][held] = (a - cov.matvec(y_full))[held] - c[:, held].T @ z
            grad[2 * n :][segment.active_ineq] = z[m:]  # through h of the active rows
            if own >= 0:
                grad[own] -= 1.0
            out[start + t] = -grad / slope
    return out


def lex_pick(values: NDArray[np.float64], gradients: Callable[[NDArray[np.intp]], NDArray[np.float64]]) -> int:
    """Pick the tied event the perturbed walk fires: the one with the largest perturbed ``lambda``.

    Args:
        values: The tied events' critical ``lambda`` values, the leading key.
        gradients: ``gradients(index)`` returns the gradient rows (see
            :func:`event_gradients`) of the tied events at positions ``index``; called
            only for the events ``values`` leaves tied, and at most once.

    Returns:
        The index of the event to fire; among events still tied after the last
        direction, the lowest.
    """
    values = np.asarray(values, dtype=np.float64)
    top = np.flatnonzero(values >= values.max() - _RTOL * np.max(np.abs(values)))
    if len(top) == 1:
        return int(top[0])
    keys = gradients(top)
    for k in range(keys.shape[1]):
        column = keys[:, k]
        keep = column >= column.max() - _RTOL * np.max(np.abs(column))
        top, keys = top[keep], keys[keep]
        if len(top) == 1:
            break
    return int(top[0])
