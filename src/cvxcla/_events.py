"""Critical-lambda event scans for the Critical Line Algorithm.

Along a critical-line segment ``w(lam) = r_alpha + lam * r_beta`` two families of
events end the segment's validity: a *box* event (a free weight reaching a bound,
or a blocked weight's multiplier changing sign) and an *inequality-row* event (an
inactive ``G w <= h`` row's slack reaching zero, or an active row's multiplier
changing sign). Both reduce to the same ``-intercept / slope`` critical-lambda
ratio, computed here as pure functions and stacked by :func:`segment_events` into
the ``(n + p, 4)`` matrix the generic path tracer scans.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ._kkt import Segment

# The noise floor of a slope, sqrt(machine epsilon), taken once rather than per segment.
_SQRT_EPS = float(np.sqrt(np.finfo(np.float64).eps))


def event_ratios(
    r_alpha: NDArray[np.float64],
    r_beta: NDArray[np.float64],
    gamma: NDArray[np.float64],
    delta: NDArray[np.float64],
    free_in: NDArray[np.bool_],
    at_upper: NDArray[np.bool_],
    at_lower: NDArray[np.bool_],
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    beta_floor: float | None = None,
    delta_floor: float | None = None,
) -> NDArray[np.float64]:
    """Critical lambda for every candidate box event, as an ``(n, 4)`` matrix.

    Along the segment ``w(lam) = r_alpha + lam * r_beta`` a free weight can
    reach a box bound (columns 0/1, "moves to a bound") and a blocked weight's
    multiplier can change sign so it re-enters the free set (columns 2/3,
    "leaves a bound"). Entries with no event are ``-inf``.

    A free weight moves with even a tiny slope, so given a long enough lam
    range it still crosses a bound; filtering slopes at the classification
    tolerance would miss such crossings and let weights drift out of bounds.
    Only slopes at floating-point noise level are excluded: below
    ``sqrt(machine epsilon)`` a slope is indistinguishable from solve noise, and
    the huge ratios it would produce only amplify rounding errors.

    Args:
        r_alpha: Segment intercept ``w(0)``.
        r_beta: Segment slope ``dw/dlam``.
        gamma: Multiplier gradient for the alpha system.
        delta: Multiplier gradient for the beta system.
        free_in: Mask of assets in the reduced solve.
        at_upper: Mask of assets blocked at their upper bound.
        at_lower: Mask of assets blocked at their lower bound.
        lower: Per-asset lower bounds.
        upper: Per-asset upper bounds.
        beta_floor: Smallest weight slope treated as genuine; ``None`` uses
            ``sqrt(machine eps)``. :func:`segment_events` scales it with the problem.
        delta_floor: Smallest multiplier slope treated as genuine; ``None`` uses
            ``sqrt(machine eps)``.

    Returns:
        The ``(n, 4)`` matrix of critical lambdas.
    """
    ns = len(r_alpha)
    eps = _SQRT_EPS
    beta_eps = eps if beta_floor is None else beta_floor
    delta_eps = eps if delta_floor is None else delta_floor
    # 4 columns = the 4 event types; extra unused columns are harmless.
    l_mat = np.empty((ns, 4))
    l_mat.fill(-np.inf)  # pragma: no mutate

    # Precompute each event mask exactly once. The <,> vs <=,>= choice at
    # the eps boundary is numerically irrelevant — a slope/derivative
    # landing exactly on +/-sqrt(machine-eps) never occurs with real
    # data — so those boundary comparisons are marked no-mutate.
    beta_down = free_in & (r_beta < -beta_eps)  # pragma: no mutate
    beta_up = free_in & (r_beta > +beta_eps)  # pragma: no mutate
    # A pinned asset (on both bounds, lower == upper) never leaves its bound.
    delta_down = at_upper & ~at_lower & (delta < -delta_eps)  # pragma: no mutate
    delta_up = at_lower & ~at_upper & (delta > +delta_eps)  # pragma: no mutate

    # Columns 0,1 are "moves to a bound" (free->blocked) and 2,3 are
    # "leaves a bound" (blocked->free); the next-free update only tests
    # dirchg >= 2, so swapping a column *within* a group (0<->1 or 2<->3) is
    # behaviourally identical and marked no-mutate. Crossing the 1<->2 group
    # boundary IS exercised by the frontier tests.
    # Each ratio is divided only where its mask holds, straight into its column; the
    # other entries keep -inf. Element by element this is the same arithmetic as
    # dividing the masked entries out, without gathering and scattering them.
    np.divide(upper - r_alpha, r_beta, out=l_mat[:, 0], where=beta_down)  # pragma: no mutate
    np.divide(lower - r_alpha, r_beta, out=l_mat[:, 1], where=beta_up)
    minus_gamma = -gamma
    np.divide(minus_gamma, delta, out=l_mat[:, 2], where=delta_down)  # pragma: no mutate
    np.divide(minus_gamma, delta, out=l_mat[:, 3], where=delta_up)
    return l_mat


def ineq_event_ratios(
    r_alpha: NDArray[np.float64],
    r_beta: NDArray[np.float64],
    eta_alpha: NDArray[np.float64],
    eta_beta: NDArray[np.float64],
    active_ineq: NDArray[np.bool_],
    g: NDArray[np.float64],
    h: NDArray[np.float64],
    slack_floor: float | None = None,
    eta_floor: float | None = None,
) -> NDArray[np.float64]:
    """Critical lambda for every inequality-row event, as a ``(p, 4)`` matrix.

    The row analogue of :func:`event_ratios`. Along the segment an *inactive*
    row ``i`` becomes active when its slack ``s_i(lam) = g_i w(lam) - h_i``
    rises to zero from the feasible (negative) side (column 0); an *active*
    row releases when its multiplier ``eta_i(lam)`` falls to zero (column 1).
    Both are affine in ``lam``, so the critical lambda is the same
    ``-intercept / slope`` ratio used for the box events, with the same
    ``sqrt(machine eps)`` slope floor: a slope below noise level is
    indistinguishable from solve round-off and would only produce a huge,
    rounding-dominated ratio. Entries with no event are ``-inf``. Columns 2
    and 3 are unused (kept so the block stacks onto the ``(n, 4)`` box block).

    Args:
        r_alpha: Segment intercept ``w(0)``.
        r_beta: Segment slope ``dw/dlam``.
        eta_alpha: Affine inequality-multiplier intercept (length ``p``).
        eta_beta: Affine inequality-multiplier slope (length ``p``).
        active_ineq: Boolean mask (length ``p``) of the active inequality rows.
        g: Inequality-constraint matrix ``G`` of ``G w <= h`` (``(p, n)``).
        h: Inequality-constraint right-hand side ``h`` (length ``p``).
        slack_floor: Smallest slack slope treated as genuine; ``None`` uses
            ``sqrt(machine eps)``.
        eta_floor: Smallest row-multiplier slope treated as genuine; ``None`` uses
            ``sqrt(machine eps)``.

    Returns:
        The ``(p, 4)`` matrix of critical lambdas.
    """
    p = g.shape[0]
    l_mat = np.full((p, 4), -np.inf)  # pragma: no mutate
    if p == 0:
        return l_mat

    eps = _SQRT_EPS
    slack_eps = eps if slack_floor is None else slack_floor
    eta_eps = eps if eta_floor is None else eta_floor
    inactive = ~active_ineq

    # Enter: an inactive row's slack rises to zero. The slope/intercept split
    # comes straight from the affine weights; the slope sign mirrors the box
    # "moves to a bound" event (decreasing lam must raise the slack).
    s_alpha = g @ r_alpha - h
    s_beta = g @ r_beta
    enter = inactive & (s_beta < -slack_eps)  # pragma: no mutate
    l_mat[enter, 0] = -s_alpha[enter] / s_beta[enter]

    # Release: an active row's non-negative multiplier falls back to zero,
    # the row analogue of a blocked multiplier changing sign.
    release = active_ineq & (eta_beta > +eta_eps)  # pragma: no mutate
    l_mat[release, 1] = -eta_alpha[release] / eta_beta[release]
    return l_mat


def roundoff_events_at_zero(
    l_mat: NDArray[np.float64],
    gamma: NDArray[np.float64],
    gamma_noise: NDArray[np.float64],
    copy: bool = True,
) -> NDArray[np.float64]:
    """Put the leave-a-bound events whose intercept is round-off at ``lambda = 0``.

    A leave-a-bound event fires at ``-gamma / delta``. When ``|gamma|`` is within its
    round-off level the root belongs at zero and only rounds to either side of it, so
    the event is moved to ``lambda = 0``, where the trace ends; elsewhere it stays.
    Only candidate events (finite entries of columns 2 and 3) are moved.

    Args:
        l_mat: The event matrix whose first ``len(gamma)`` rows are the box events.
        gamma: The multiplier intercepts of the box events.
        gamma_noise: Per-asset round-off level of ``gamma``.
        copy: Work on a copy of ``l_mat``; ``False`` changes ``l_mat`` in place.

    Returns:
        The event matrix with those events at zero (a copy unless ``copy`` is ``False``).
    """
    if copy:
        l_mat = l_mat.copy()
    n = gamma.shape[0]
    box = l_mat[:n, 2:]
    at_zero = (np.abs(gamma) <= gamma_noise)[:, None] & np.isfinite(box)
    box[at_zero] = 0.0
    return l_mat


def segment_events(
    segment: Segment,
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    g: NDArray[np.float64],
    h: NDArray[np.float64],
    lam_scale: float = 1.0,
    mu_scale: float = 1.0,
) -> NDArray[np.float64]:
    """Return the ``(n + p, 4)`` matrix of candidate critical lambdas for ``segment``.

    The first ``n`` rows are the box events of :func:`event_ratios` (a free weight
    reaching a bound, a blocked multiplier changing sign); the trailing ``p`` rows
    are the inequality-row events of :func:`ineq_event_ratios` (an inactive row's
    slack reaching zero, an active row's multiplier changing sign). The generic
    tracer treats the two blocks uniformly; ``CLA.step`` decodes a row index
    ``>= n`` as a row event.

    Args:
        segment: The critical-line segment to scan.
        lower: Per-asset lower bounds.
        upper: Per-asset upper bounds.
        g: Inequality-constraint matrix ``G`` of ``G w <= h`` (``(p, n)``).
        h: Inequality-constraint right-hand side ``h`` (length ``p``).
        lam_scale: The natural scale of ``lambda`` (covariance scale over return
            scale). Weight slopes ``dw/dlam`` carry units of ``1/lambda``, so their
            noise floor is ``sqrt(eps) / lam_scale``.
        mu_scale: The scale of the expected returns. Multiplier slopes carry the
            units of ``mu``, so their noise floor is ``sqrt(eps) * mu_scale``.
            With both scales the event test is invariant under rescaling the
            returns and the covariance; ``1.0`` and ``1.0`` give the unscaled
            ``sqrt(eps)`` floor.

    Returns:
        The stacked ``(n + p, 4)`` event matrix.
    """
    eps = _SQRT_EPS
    weight_floor = eps / lam_scale
    multiplier_floor = eps * mu_scale
    box = event_ratios(
        segment.r_alpha,
        segment.r_beta,
        segment.gamma,
        segment.delta,
        segment.free_in,
        segment.at_upper,
        segment.at_lower,
        lower,
        upper,
        beta_floor=weight_floor,
        delta_floor=multiplier_floor,
    )
    if not g.shape[0]:
        return box
    ineq = ineq_event_ratios(
        segment.r_alpha,
        segment.r_beta,
        segment.eta_alpha,
        segment.eta_beta,
        segment.active_ineq,
        g,
        h,
        slack_floor=weight_floor,
        eta_floor=multiplier_floor,
    )
    return np.vstack([box, ineq])


def mask_echo(
    l_mat: NDArray[np.float64],
    free_before: NDArray[np.bool_],
    free_after: NDArray[np.bool_],
    active_before: NDArray[np.bool_],
    active_after: NDArray[np.bool_],
    lam: float,
    window: float,
    copy: bool = True,
) -> NDArray[np.float64]:
    """Drop the echo of the step just taken: its reverse event at the same ``lam``.

    A step at ``lam`` flips one coordinate. In exact arithmetic that coordinate then
    moves away from where it was, so its reverse event (back to the bound it left, or
    off the bound it reached; for a row, release after entering or the reverse) cannot
    lie at ``lam``. Round-off can still put one there, within the tie window, and firing
    it restores the previous state, whose own event then fires again at the same ``lam``:
    a two-cycle at a fixed ``lambda`` that the lowest-index tie-break does not prevent.
    Only reverse events within ``window`` of ``lam`` are dropped; a genuine return at a
    lower ``lambda`` still fires. Only the coordinates that differ between the two
    states are touched, so this is a no-op when nothing flipped.

    Args:
        l_mat: The ``(n + p, 4)`` event matrix of the segment below ``lam``.
        free_before: Free mask of the state before the step.
        free_after: Free mask of the state after the step (the current one).
        active_before: Active-row mask before the step.
        active_after: Active-row mask after the step.
        lam: The ``lambda`` of the step.
        window: The tie window at ``lam`` (see :func:`cvxcla.pathtracer.tie_window`).
        copy: Work on a copy of ``l_mat``; ``False`` changes ``l_mat`` in place.

    Returns:
        ``l_mat`` (a copy unless ``copy`` is ``False``) with the echo events set to ``-inf``.
    """
    if copy:
        l_mat = l_mat.copy()
    n = free_after.shape[0]
    threshold = lam - window
    # A weight that left a bound must not return to one (columns 0, 1); one that reached a
    # bound must not leave (columns 2, 3). A row that entered must not release (column 1);
    # one that released must not enter (column 0). Only the flipped coordinates are visited.
    for i in np.flatnonzero(free_after != free_before).tolist():
        echo = l_mat[i, :2] if free_after[i] else l_mat[i, 2:]  # a view: masked in place
        echo[echo >= threshold] = -np.inf
    for i in np.flatnonzero(active_after != active_before).tolist():
        col = 1 if active_after[i] else 0
        if l_mat[n + i, col] >= threshold:
            l_mat[n + i, col] = -np.inf
    return l_mat


# An event above the current lambda by at most this fraction of it is late by round-off.
OVERDUE_RATE = 1e-6


def fire_overdue(
    l_mat: NDArray[np.float64], lam: float, rate: float = OVERDUE_RATE, resolution: float = 0.0, copy: bool = True
) -> NDArray[np.float64]:
    """Fire now the events whose critical ``lambda`` lies just above the current one.

    The scans keep only events whose slope points the right way: a free weight moving
    towards its bound as ``lambda`` falls, a held multiplier moving towards zero, an
    inactive row's slack rising, an active row's multiplier falling. Such an event with a
    critical ``lambda`` a hair above the current one has not been missed by the segment:
    its coordinate is already past its threshold by round-off (a free weight a hair beyond
    its bound). Discarding it, as a crossing outside the segment, loses it for good: the
    weight runs on past its bound, the feasibility projection drags held weights off theirs
    to compensate, and the walk can loop on one event or leave the frontier. Such an event
    is moved to ``lam``, so it fires now.

    Only events within ``rate * lam`` above ``lam``, or within ``resolution`` of it, are
    moved. An event far above ``lam`` comes from a slope at the noise level of the solve
    (its coordinate barely moves, so a tiny overshoot projects to a distant crossing);
    firing it would pin a coordinate on a noise reading, so it is left where the tracer
    discards it, as before. ``resolution`` is the finest ``lambda`` the trace resolves (its
    round-off floor): deep in the tail of a nearly singular problem a weight slope of
    ``1e8`` turns a round-off overshoot into a relative gap of ``1e-4``, but its absolute
    gap stays far below that floor, while a noise-level slope's stays far above it.

    Args:
        l_mat: The event matrix of the segment below ``lam``.
        lam: The current ``lambda``; at ``inf`` (the first vertex) nothing is above it.
        rate: The largest relative gap above ``lam`` of an event fired now.
        resolution: The largest absolute gap above ``lam`` of an event fired now.
        copy: Work on a copy of ``l_mat``; ``False`` changes ``l_mat`` in place.

    Returns:
        ``l_mat`` (a copy unless ``copy`` is ``False``) with those events at ``lam``.
    """
    if copy:
        l_mat = l_mat.copy()
    # x <= u or x <= v is x <= max(u, v).
    late = (l_mat > lam) & (l_mat <= max(lam + rate * abs(lam), lam + resolution))
    l_mat[late] = lam  # pragma: no mutate
    return l_mat
