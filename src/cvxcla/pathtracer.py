"""Generic parametric active-set path tracer.

The Critical Line Algorithm is one instance of a broader scheme: the optimiser of
a convex quadratic program is followed as a single scalar parameter ``lambda``
varies, the solution path is piecewise linear, and it is traced exactly by
stepping from one breakpoint to the next while maintaining a *coordinate* active
set. The same scheme drives least angle regression (LARS) and the LASSO homotopy.

This module factors out the part that is identical across those problems:

* ``select_next_event`` -- the simplex-style "smallest positive ratio to the next
  event" rule with a Bland lowest-index tie-break for anti-cycling. It works on an
  ``(n, k)`` matrix of candidate critical ``lambda`` values, where the row is the
  coordinate and the column is the (problem-defined) event type.
* ``trace`` -- the control loop: build the first vertex, solve the current affine
  segment, scan events, pick the next one, flip one coordinate's activity, repeat.

Everything problem-specific (the segment solve, what an event *means*, how a vertex
is recorded) lives behind the ``ParametricProblem`` protocol. ``CLA`` (portfolio
frontier) and ``Lasso`` (regression path) are two implementations; both are driven
by the same ``trace`` here.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable
from functools import cached_property
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from .errors import CycleError, NumericalError

# An event parameter within this many ulps of zero, relative to the first event, is lambda = 0.
ROUNDOFF_FLOOR = 100 * float(np.finfo(np.float64).eps)


@runtime_checkable
class ParametricProblem(Protocol):
    """The problem-specific contract the generic ``trace`` loop drives.

    A ``State`` describes the current vertex (which coordinates are free/blocked
    and their values); a ``Segment`` describes the affine piece valid until the
    next event. Both are opaque to the tracer: it only passes them back to the
    problem. Implementations record vertices as they are discovered (the tracer
    returns nothing).
    """

    @property
    def tol(self) -> float:
        """Tolerance for the event-selection tie-break and validity window."""
        ...  # pragma: no cover

    @property
    def dimension(self) -> int:
        """Number of coordinates ``n`` (sets the iteration safety cap)."""
        ...  # pragma: no cover

    def begin(self) -> tuple[float, Any]:
        """Record the first vertex and return ``(lambda_start, initial_state)``."""
        ...  # pragma: no cover

    def segment(self, state: Any) -> Any:
        """Solve the affine segment valid at ``state`` (the reduced KKT system)."""
        ...  # pragma: no cover

    def event_matrix(self, state: Any, segment: Any) -> NDArray[np.float64]:
        """Return the ``(n, k)`` matrix of candidate critical ``lambda`` values.

        Entry ``(i, j)`` is the ``lambda`` at which coordinate ``i`` would fire
        event type ``j`` along ``segment``; ``-inf`` means "no such event".
        """
        ...  # pragma: no cover

    def step(self, state: Any, segment: Any, sec: int, direction: int, lam: float) -> Any:
        """Record the vertex at ``lam`` after flipping coordinate ``sec``'s activity.

        ``direction`` is the winning event-matrix column; the implementation maps
        it to the new activity (and, where relevant, the sign) of ``sec``. Returns
        the next ``State``. A problem may also define ``ends_trace(sec, direction)``;
        when it returns ``True`` the trace ends at the vertex ``step`` just recorded
        and no ``finish`` follows.
        """
        ...  # pragma: no cover

    def finish(self, state: Any, segment: Any) -> None:
        """Record the final ``lambda = 0`` vertex (the segment's intercept)."""
        ...  # pragma: no cover


class InequalityConstrained:
    """Mixin: normalise optional ``G x <= h`` inequality rows for a parametric problem.

    Both the CLA (``G w <= h`` exposure caps) and the LASSO (``G beta <= h``) carry an
    optional inequality system through the same bordered machinery, so normalising the
    raw ``g``/``h`` inputs -- and counting the resulting path-length coordinates -- lives
    here once rather than being duplicated in each class. A concrete problem supplies the
    ``g``/``h`` inputs (``None`` when there are no inequality rows) and a ``dimension``.
    """

    g: NDArray[np.float64] | None
    h: NDArray[np.float64] | None

    @property
    def dimension(self) -> int:
        """Number of coordinates ``n``; provided by the concrete problem class."""
        raise NotImplementedError  # pragma: no cover

    @cached_property
    def g_matrix(self) -> NDArray[np.float64]:
        """Inequality matrix ``G`` of ``G x <= h`` as a ``(p, n)`` float array.

        ``None`` is normalised to an empty ``(0, n)`` matrix, so the inequality
        machinery is a no-op and the trace reduces exactly to the unconstrained
        problem. This is the single point where the inequality input is normalised.
        """
        if self.g is None:
            return np.zeros((0, self.dimension))
        return np.atleast_2d(np.asarray(self.g, dtype=np.float64))

    @cached_property
    def h_vector(self) -> NDArray[np.float64]:
        """Inequality right-hand side ``h`` of ``G x <= h`` as a ``(p,)`` float array (empty if none)."""
        if self.h is None:
            return np.zeros(0)
        return np.atleast_1d(np.asarray(self.h, dtype=np.float64))

    @property
    def event_dimension(self) -> int:
        """Coordinate count for the tracer's path-length safety cap: ``n`` + ``p`` rows.

        Each turning point fixes the activity of exactly one coordinate -- a box bound
        (or LASSO coefficient) or an inequality row of ``G x <= h`` -- so the iteration
        cap scales with ``n + p`` rather than ``n`` alone. With no inequality rows this
        is just ``n``.
        """
        return self.dimension + int(self.g_matrix.shape[0])


def tie_window(lam: float, tol: float, scale: float = 1.0) -> float:
    """Half-width of the window within which two events at ``lam`` are the same breakpoint.

    A roundoff-scale rate (``tol`` is only an upper bound on it) relative to ``|lam|``, or to
    ``scale`` near ``lambda = 0`` so the window does not shrink to nothing there (see
    :func:`select_next_event`).
    """
    return min(tol, 1e-10) * max(scale, abs(lam))  # pragma: no mutate


def select_next_event(
    l_mat: NDArray[np.float64],
    lam: float,
    tol: float,
    scale: float = 1.0,
    floor: float = 0.0,
    prefer: int | None = None,
) -> tuple[int, int, float] | None:
    """Pick the next breakpoint from the event matrix, or ``None`` to stop.

    The current segment is valid only for ``lambda`` at or below the current value
    (the path is traced with non-increasing ``lambda``), so ratios above it are
    spurious crossings outside the segment and are discarded; if none remain the
    trace is complete. Among events tied for the largest valid ratio, a Bland-style
    lowest-``(coordinate, event type)`` rule makes the choice deterministic and
    prevents cycling on degenerate problems.

    Two events are "the same" breakpoint only when their ``lambda`` values agree to
    floating-point scale, so the validity window and the tie-break use a tolerance
    *relative* to the ``lambda`` magnitude. A fixed absolute tolerance mis-ranks the
    densely spaced breakpoints of large paths: their spacing shrinks with the problem
    size, so an absolute window eventually merges genuinely distinct events, picks the
    wrong one by the tie-break, and lets ``lambda`` step backwards. The caller's
    ``tol`` is treated as an upper bound on this relative rate; event ordering needs a
    roundoff-scale window regardless of the coarser ``tol`` used elsewhere (e.g. to
    classify a weight as sitting on a bound). Finally, the chosen ``lambda`` is clamped
    below the current value, so roundoff in the segment solve can never make a
    breakpoint appear above it.

    Args:
        l_mat: The ``(n, k)`` matrix of candidate critical ``lambda`` values.
        lam: The current (upper) ``lambda`` bound on valid events.
        tol: Upper bound on the relative event-ordering tolerance.
        scale: The ``lambda`` below which the window stops shrinking: near ``lambda = 0``
            it is taken relative to this value rather than to ``|lambda|``, so it does
            not shrink to nothing; ``1.0`` reproduces an absolute floor. :func:`trace`
            passes the problem's natural scale until its first event, then its
            round-off floor, so a tail many decades below the natural scale keeps a
            window relative to ``|lambda|``.
        floor: Events at or below this ``lambda`` are taken to be at ``lambda = 0``
            and end the trace. ``trace`` sets it relative to the first finite event,
            so a root that belongs at zero but rounds to a tiny positive value
            (e.g. ``1e-16``) does not fire.
        prefer: Optional coordinate whose event wins a tie: if any of its events
            is among those tied for the largest valid ratio, it is chosen over the
            Bland lowest-index pick.

    Returns:
        ``(sec, direction, lam_next)`` for the chosen event, or ``None`` if no
        valid event remains above ``lambda = 0``.
    """
    # A masked copy: the caller's matrix is not changed.
    l_mat = np.where(l_mat > lam + tie_window(lam, tol, scale), -np.inf, l_mat)  # pragma: no mutate

    lam_max = l_mat.max()
    # An event at lambda = 0 coincides with the endpoint ``finish`` records, so it
    # ends the trace rather than firing: under homogeneous constraints the path runs
    # along a ray into the origin and every free coordinate reaches its bound there
    # at once, which would otherwise emit one copy of the endpoint per coordinate.
    if lam_max <= floor:
        return None

    # The tie window near zero is absolute, so it can reach entries at or below the floor;
    # those are lambda = 0 (the endpoint), never the event to fire.
    tied = (l_mat >= lam_max - tie_window(lam_max, tol, scale)) & (l_mat > floor)  # pragma: no mutate
    if prefer is None:
        # The first tied entry in row-major order: the lowest (coordinate, event type).
        sec, direction = divmod(int(np.argmax(tied)), tied.shape[1])
    else:
        ties = np.argwhere(tied)
        preferred = ties[ties[:, 0] == prefer]
        sec, direction = preferred[0] if len(preferred) else ties[0]
    # lambda is non-increasing along the path: clamp away any roundoff overshoot.
    return int(sec), int(direction), float(min(lam, l_mat[sec, direction]))


def trace(problem: ParametricProblem) -> None:
    """Trace the full piecewise-linear solution path of ``problem``.

    Mirrors the turning-point loop of the Critical Line Algorithm, but driven
    entirely through the ``ParametricProblem`` interface so the same control flow
    serves any coordinate-active-set parametric quadratic program.

    Args:
        problem: The problem to trace; its ``begin``/``segment``/``event_matrix``/
            ``step``/``finish`` hooks record the discovered vertices.

    Raises:
        NumericalError: If the event loop fails to terminate within the safety cap
            (each step fixes the activity of at least one coordinate, so a correct
            trace runs ``O(n)`` times; vastly exceeding this signals cycling).
    """
    lam, state = problem.begin()

    # Safety bound: far above any valid path length; exceeding it means the event
    # loop failed to terminate, so we fail loudly rather than hang. Each step fixes
    # the activity of one coordinate -- a box bound (n of them) or an inequality row
    # (p of them) -- so the bound scales with the total n + p, not n alone; a problem
    # that exposes only ``dimension`` (no inequality rows) falls back to n.
    path_coords = getattr(problem, "event_dimension", problem.dimension)  # pragma: no mutate
    max_iterations = 100 * (path_coords + 1)  # pragma: no mutate
    scale = float(getattr(problem, "lambda_scale", 1.0))
    # Events below a floor relative to the first finite event are lambda = 0: roundoff
    # can move a root at zero to ~1e-16, and firing it would emit a turning point whose
    # free block is singular. Taken from the path itself rather than ``scale``, which a
    # covariance that cancels along the equal-weight direction can drive to roundoff.
    # The floor sits at machine precision, not at ``tol``: an ill-conditioned covariance
    # has genuine turning points many decades below the first event (~1e-13 of it for a
    # spectrum spanning 1e12), and a coarser floor truncates the frontier there.
    floor = 0.0
    # A coordinate whose events win ties: the problem's ``tie_priority`` if it names one
    # (the leveraged CLA's gross-exposure cap row), else its ``stop`` coordinate.
    prefer = getattr(problem, "tie_priority", None)
    if prefer is None:
        prefer = getattr(problem, "stop", None)
    ends_trace = getattr(problem, "ends_trace", None)
    # A problem that can name its states gets a repeat at one lambda caught at once,
    # not after the iteration cap: the states visited at the current lambda are kept.
    state_key: Callable[[Any], Hashable] | None = getattr(problem, "state_key", None)
    visits = _Visits(state_key, problem.tol, lam, state)
    iterations = 0  # pragma: no mutate

    while True:  # pragma: no mutate
        iterations += 1  # pragma: no mutate
        if iterations > max_iterations:  # pragma: no mutate
            msg = "path tracer failed to converge: too many iterations"  # pragma: no mutate
            raise NumericalError(msg)  # pragma: no mutate

        segment = problem.segment(state)
        # Once the first event fixes the round-off floor, the tie window is relative to |lambda|
        # down to that floor rather than to ``scale``: tails can run many decades below it.
        window_scale = scale if floor == 0.0 else floor  # pragma: no mutate
        event = select_next_event(problem.event_matrix(state, segment), lam, problem.tol, window_scale, floor, prefer)
        if event is None:
            problem.finish(state, segment)
            return

        sec, direction, lam = event
        if floor == 0.0:  # pragma: no mutate
            floor = ROUNDOFF_FLOOR * lam
        state = problem.step(state, segment, sec, direction, lam)
        if ends_trace is not None and ends_trace(sec, direction):
            return
        visits.record(lam, state)


class _Visits:
    """The states the walk has visited at the current ``lambda``, to catch a cycle.

    The path is traced with non-increasing ``lambda``, so a cycle can only happen at a
    fixed ``lambda``, through zero-length steps. The keys of the states visited at one
    ``lambda`` are kept; a key seen twice there is a cycle. A step that moves ``lambda``
    down by more than a round-off-scale fraction of ``|lambda|`` starts a new record.

    The window is relative to ``|lambda|`` only, unlike :func:`tie_window`, which widens to
    an absolute one near ``lambda = 0``. Near zero, distinct ``lambda`` values that the
    tie window merges are reached by real steps along the path, and a state seen again
    there is the path revisiting a face, not a cycle. Inert when the problem names no states.
    """

    def __init__(self, key: Callable[[Any], Hashable] | None, tol: float, lam: float, state: Any) -> None:
        """Start the record at the first vertex."""
        self.key = key
        self.rate = min(tol, 1e-10)  # pragma: no mutate
        self.anchor = lam
        self.seen: set[Hashable] = set() if key is None else {key(state)}

    def record(self, lam: float, state: Any) -> None:
        """Record ``state``, reached at ``lam``; raise :class:`CycleError` on a repeat."""
        if self.key is None:
            return
        # ``not >=`` rather than ``<``: from an anchor at infinity the comparison is with
        # ``inf - inf`` (nan), and any finite lam must start a new record.
        if lam != self.anchor and not lam >= self.anchor - self.rate * abs(self.anchor):
            self.seen.clear()
            self.anchor = lam
        key = self.key(state)
        if key in self.seen:
            msg = f"the event walk returned to a state it had already visited at lambda={lam:.6g}"
            raise CycleError(msg)
        self.seen.add(key)
