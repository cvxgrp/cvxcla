"""Markowitz implementation of the Critical Line Algorithm.

This module provides the CLA class, which implements the Critical Line Algorithm
as described by Harry Markowitz and colleagues. The algorithm computes the entire
efficient frontier by finding all turning points, which are the points where the
set of assets at their bounds changes.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import cast

import numpy as np
from numpy.typing import NDArray

from ._builders import ProblemBuilder
from ._checks import check_feasible, check_held_bounds, guard_degeneracy, well_conditioned
from ._events import fire_overdue, mask_echo, roundoff_events_at_zero, segment_events
from ._face import FaceShift, snap_to_bounds, tied_start
from ._inputs import check_finite_inputs, check_options, check_shapes, independent_equalities, own_inputs
from ._kkt import Segment, critical_segment, stacked_rows
from ._labels import as_names
from ._leverage import LeverageLift, SignedLift, mask_leg_events, tighten_at_minimum_gross
from ._projection import project_feasible
from ._units import MeanShift, gamma_noise, mean_shift, problem_scales, restore_mean_units
from .errors import OptimalityError
from .first import classify_vertex, first_turning_point, reject_degenerate_vertex, vertex_partition
from .operators import DenseCovariance, QuadraticForm
from .pathtracer import ROUNDOFF_FLOOR, InequalityConstrained, tie_window, trace
from .types import Frontier, TurningPoint


@dataclass(frozen=True)
class CLA(InequalityConstrained):
    """Critical Line Algorithm implementation based on Markowitz's approach.

    This class implements the Critical Line Algorithm as described by Harry Markowitz
    and colleagues. It computes the entire efficient frontier by finding all turning
    points, which are the points where the set of assets at their bounds changes.

    The algorithm starts with the first turning point (the portfolio with the highest
    expected return) and then iteratively computes the next turning point with a lower
    expected return until it reaches the minimum variance portfolio.

    Attributes:
        mean: Vector of expected returns for each asset.
        covariance: Covariance matrix of asset returns, either as a plain
            ``numpy`` array or as a ``CovarianceOperator`` backend
            (see ``cvxcla.operators``).
        lower_bounds: Vector of lower bounds for asset weights.
        upper_bounds: Vector of upper bounds for asset weights.
        a: Equality-constraint matrix ``A`` of ``A w = b`` (``m x n``). The
            canonical case is the single all-ones budget row (``sum(w) = b``),
            but an arbitrary equality system is supported: weighted single rows
            and ``m > 1`` rows (e.g. budget plus sector- or factor-neutrality).
            The all-ones budget (any right-hand side, including ``0`` for
            dollar-neutral) uses the greedy first vertex of
            :func:`cvxcla.first.init_algo`; a general ``A`` uses the
            linear-programming first vertex of
            :func:`cvxcla.first.first_vertex_lp`.
        b: Equality-constraint right-hand side ``b`` (length ``m``); ``[1]`` for
            the fully-invested budget, ``[0]`` for dollar-neutral, and so on.
        g: Optional inequality-constraint matrix ``G`` of ``G w <= h``
            (``p x n``), e.g. a group- or sector-exposure cap. ``None`` (the
            default) means no inequality rows, recovering the equality-only
            problem exactly. A ``>=`` constraint is expressed by negating both
            ``g`` and ``h``. Each *active* row (held at equality ``g_i w = h_i``)
            enters the reduced KKT system as an extra equality row, so the
            covariance is still touched only through the ``QuadraticForm``
            interface; box bounds remain a separate per-variable active set.
        h: Optional inequality-constraint right-hand side ``h`` (length ``p``).
        turning_points: List of turning points on the efficient frontier.
        tol: Tolerance for numerical calculations.
        logger: Logger instance for logging information and errors.
        leverage: Optional cap ``c`` on the gross exposure, ``||w||_1 <= c``.
            ``None`` (the default) means no cap. The 1-norm is traced exactly by
            splitting every asset whose box straddles zero into a long and a short
            leg (see :mod:`cvxcla._leverage`); the turning points are reported in
            the original asset weights, and ``active_ineq`` covers the rows of
            ``g`` only.
        stop: Optional asset index ``j``. The trace ends at the turning point where
            asset ``j`` leaves its bound, which is recorded (and is the last one);
            no ``lambda = 0`` endpoint follows. That event wins a tie with any other
            event at the same ``lambda``. With a zero-variance, zero-return cash
            asset in a fully invested problem, cash leaving zero is where the budget
            goes slack, and the free block below it can be singular. ``None`` (the
            default) traces to ``lambda = 0``. Not supported together with
            ``leverage``.
        q: Optional linear benchmark term (length ``n``). The traced problem is
            then ``min w^T Sigma w / 2 - (q + lam mean)^T w`` subject to the same
            constraints, from ``lambda = inf`` to ``0``. With ``q = Sigma w_bar`` the
            objective is, up to a constant, the tracking variance against a
            benchmark portfolio ``w_bar`` less ``lam mean^T w`` (the active-risk
            frontier); unlike a manual shift to ``w - w_bar`` it needs no solve with
            ``Sigma`` and works when ``q`` is outside its range. The turning points
            are reported in ``w``. ``q`` does not change the maximum-return vertex,
            only the path below it. ``None`` (the default) means ``q = 0``.
        names: Optional asset names, one distinct string per asset. They label the
            assets in :meth:`cvxcla.types.Frontier.summary` and
            :meth:`cvxcla.types.Frontier.to_polars`; ``None`` (the default) labels
            them by index.

    The array inputs (and a dense ``covariance``) are copied into read-only
    ``float64`` arrays when the object is built, so changing the caller's arrays
    afterwards does not affect it. A ``QuadraticForm`` backend is used as given.

    """

    mean: NDArray[np.float64]
    covariance: NDArray[np.float64] | QuadraticForm
    lower_bounds: NDArray[np.float64]
    upper_bounds: NDArray[np.float64]
    a: NDArray[np.float64]
    b: NDArray[np.float64]
    g: NDArray[np.float64] | None = None
    h: NDArray[np.float64] | None = None
    turning_points: list[TurningPoint] = field(default_factory=list)
    tol: float = 1e-5  # pragma: no mutate
    logger: logging.Logger = field(default_factory=lambda: logging.getLogger(__name__))
    leverage: float | None = None
    stop: int | None = None
    q: NDArray[np.float64] | None = None
    names: Sequence[str] | None = None

    @classmethod
    def problem(
        cls, mean: NDArray[np.float64], covariance: NDArray[np.float64] | QuadraticForm
    ) -> "ProblemBuilder[CLA]":
        """Start a fluent :class:`cvxcla._builders.ProblemBuilder` for this problem.

        A readability convenience over the explicit constructor: chain
        ``.long_only()``/``.budget()``/``.equality()``/``.inequality()`` and finish
        with ``.trace()``. The builder maps one-to-one onto the constructor
        arguments and adds no modelling power.

        ``cls`` is handed to the builder as the class it should construct, which is
        what lets the builder live in a leaf module that never imports this one.

        Args:
            mean: Vector of expected returns of length ``n``.
            covariance: Covariance matrix or ``QuadraticForm`` backend.

        Returns:
            A ``ProblemBuilder`` ready to accept constraints, whose ``.trace()``
            returns a solved ``CLA``.
        """
        return ProblemBuilder(mean, covariance, solver=cls)

    @cached_property
    def covariance_operator(self) -> QuadraticForm:
        """Return the covariance as a ``QuadraticForm`` backend.

        A plain ``numpy`` covariance matrix is wrapped in ``DenseCovariance``;
        an object already implementing the protocol is passed through. This is
        the single point where the input form is normalised.
        """
        if isinstance(self.covariance, QuadraticForm):
            return self.covariance
        return DenseCovariance(self.covariance)

    @property
    def dimension(self) -> int:
        """Number of assets ``n`` (the problem dimension for the path tracer)."""
        return len(self.mean)

    @cached_property
    def _free_blocks_well_conditioned(self) -> bool:
        """Whether every free-block solve is numerically safe (see :func:`cvxcla._checks.well_conditioned`).

        Decided once, up front: when ``True`` the per-turning-point guard in
        :meth:`_emit` is provably redundant and skipped.
        """
        return well_conditioned(self.covariance_operator)

    def __post_init__(self) -> None:
        """Initialize the CLA object and compute the efficient frontier.

        This method is automatically called after initialization. It computes
        the entire efficient frontier by finding all turning points, starting
        from the first turning point (highest expected return) and iteratively
        computing the next turning point with a lower expected return until
        it reaches the minimum variance portfolio.

        The actual walk is driven by the generic ``cvxcla.pathtracer.trace``
        loop; this class supplies the portfolio-specific hooks (``begin``,
        ``segment``, ``event_matrix``, ``step``, ``finish``) it calls.

        The reduced KKT system at each turning point is solved by block
        elimination: a single multi-RHS solve against the free covariance block
        (via the covariance backend), covering the constraint columns and the
        alpha and beta systems together so ``Sigma_FF`` is factorised once, then a
        small Schur-complement solve ``A_F @ Sigma_FF^{-1} @ A_F.T`` over the
        equality (and active inequality) rows. The covariance only enters through
        the ``QuadraticForm`` interface, so structured backends (e.g.
        ``FactorCovariance``) never materialise an n x n matrix.

        The array inputs are first copied into read-only arrays owned by the object
        (see :func:`cvxcla._inputs.own_inputs`). Redundant equality rows (a row in the span of the
        others, such as a repeated budget) are then dropped, keeping the earliest independent rows;
        ``a`` and ``b`` then hold the reduced system.

        Raises:
            ValueError: If an input has the wrong shape (see :func:`cvxcla._inputs.check_shapes`),
                ``names`` does not hold one distinct name per asset, ``tol`` or
                ``leverage`` is not a positive finite number, ``stop`` is not an asset
                index or is combined with ``leverage``, or an input is not finite (see
                :func:`cvxcla._inputs.check_finite_inputs`).
            TypeError: If ``names`` is a single string rather than a sequence of them.
            InfeasibleProblemError: If the constraints admit no portfolio, including
                an equality system whose dependent rows contradict the others.
            DegenerateProblemError: If the problem is feasible but outside the
                supported domain (see :mod:`cvxcla.errors`).
            NumericalError: If the trace breaks down numerically.
            OptimalityError: If the finished frontier fails its KKT check (see
                :meth:`_check_optimal`).

        """
        own_inputs(self)
        check_shapes(self)
        object.__setattr__(self, "names", as_names(self.names, self.dimension))
        check_finite_inputs(self)
        check_options(self)
        a, b = independent_equalities(np.atleast_2d(np.asarray(self.a, dtype=np.float64)), np.atleast_1d(self.b))
        a.setflags(write=False)
        b.setflags(write=False)
        object.__setattr__(self, "a", a)  # frozen dataclass: normalise once, before tracing
        object.__setattr__(self, "b", b)
        if self.leverage is None:
            trace(self)
        else:
            self._trace_leveraged(self.leverage)
        self._restore_mean_units()
        self._check_optimal()

    def _check_optimal(self) -> None:
        """Refuse a frontier that is not optimal (see :func:`cvxcla.certificate.check_optimal`).

        Round-off can lead the walk off its path without any per-step check noticing: the
        turning points stay feasible, but the segments between them are not optimal. The
        KKT conditions at the midpoint of every segment catch that, at about a third of the
        cost of :func:`cvxcla.certificate.certify`.

        Raises:
            OptimalityError: If a residual exceeds
                :data:`cvxcla.certificate.OPTIMALITY_THRESHOLD`.
        """
        # Imported here: the certificate module imports this one.
        from .certificate import OPTIMALITY_THRESHOLD, check_optimal

        residuals = check_optimal(self)
        if not residuals.holds(OPTIMALITY_THRESHOLD):
            msg = (
                f"The traced frontier is not optimal: its largest KKT residual is {residuals.worst:.2g} "
                f"(primal {residuals.primal:.2g}, stationarity {residuals.stationarity:.2g}, dual "
                f"{residuals.dual:.2g}). Round-off led the trace off its path, which happens on a "
                "near-singular covariance or near-duplicate assets; a small ridge on the covariance "
                "or a tiny perturbation of the returns usually helps."
            )
            raise OptimalityError(msg)

    @cached_property
    def _mean_shift(self) -> MeanShift:
        """Return ``(c, d, r)``: the trace runs on ``(mean - c) / d`` (see :func:`cvxcla._units.mean_shift`)."""
        return mean_shift(self.a, self.mean)

    @cached_property
    def _traced_mean(self) -> NDArray[np.float64]:
        """The returns the trace runs on: ``(mean - c) / d`` (see :attr:`_mean_shift`)."""
        c, d, _ = self._mean_shift
        if c == 0.0 and d == 1.0:
            return self.mean
        return (self.mean - c) / d

    def _restore_mean_units(self) -> None:
        """Map the turning points back to ``mean`` (see :func:`cvxcla._units.restore_mean_units`)."""
        c, d, _ = self._mean_shift
        if c == 0.0 and d == 1.0:
            return
        self.turning_points[:] = restore_mean_units(self.turning_points, self._mean_shift)

    def _trace_leveraged(self, leverage: float) -> None:
        """Trace the frontier under ``||w||_1 <= leverage`` via the signed lift.

        Builds the lifted problem over the long/short legs -- the covariance as a
        :class:`cvxcla._leverage.SignedLift` of this problem's backend, every
        constraint matrix mapped through ``w = P x``, and the gross-exposure row
        ``sum(x) <= leverage`` appended to ``G`` -- traces it with
        :class:`_LeveragedCLA`, and maps its turning points back to asset weights.
        A cap at the smallest feasible gross exposure is first resolved into
        tightened bounds (see :func:`cvxcla._leverage.tighten_at_minimum_gross`),
        which keeps the maximum-return vertex non-degenerate.
        The objective ``x.T P.T Sigma P x / 2 - lam mean.T P x`` is the original one
        in ``w = P x``, so the lifted ``lambda`` is the original ``lambda``.

        Args:
            leverage: The gross-exposure cap ``c``.
        """
        lower, upper, keep_cap = tighten_at_minimum_gross(
            self.lower_bounds, self.upper_bounds, self.a, self.b, self.g_matrix, self.h_vector, leverage, self.tol
        )
        lift = LeverageLift.from_bounds(lower, upper)
        g, h = lift.with_cap(self.g_matrix, self.h_vector, leverage if keep_cap else None)
        lifted = _LeveragedCLA(
            mean=self._traced_mean[lift.asset] * lift.sign,
            q=self.q_vector[lift.asset] * lift.sign,
            covariance=SignedLift(self.covariance_operator, lift.asset, lift.sign),
            lower_bounds=lift.lower,
            upper_bounds=lift.upper,
            a=lift.columns(self.a),
            b=self.b,
            g=g,
            h=h,
            tol=self.tol,
            logger=self.logger,
            lift=lift,
            cap_row=g.shape[0] - 1 if keep_cap else None,
        )
        p = self.g_matrix.shape[0]
        for tp in lifted.turning_points:
            self._append(lift.to_turning_point(tp, self.dimension, p))

    def begin(self) -> tuple[float, TurningPoint]:
        """Record the first turning point and start the trace at ``lambda = inf``.

        Returns:
            ``(inf, first_turning_point)``: the starting lambda bound and the
            initial state for the path tracer.
        """
        first = self._first_turning_point()
        if self._tied_start(first):
            first = self._face_minimiser(first)
        self._append(first)
        return np.inf, first

    def _tied_start(self, first: TurningPoint) -> bool:
        """Whether ``first`` holds a tied asset on a bound it should leave at ``lambda = inf``.

        An asset whose multiplier has no slope in ``lambda`` (``delta = 0``: its return ties
        with the free assets') and the wrong sign in its intercept ``gamma`` should have left
        its bound before the trace starts. The maximum-return vertex is then not the limit of
        the path at ``lambda = inf``: returns tie on a whole face of the linear program, and
        the limit is the point of that face the quadratic term picks (see
        :meth:`_face_minimiser`).
        """
        segment = critical_segment(
            self.covariance_operator,
            self._traced_mean,
            self.a,
            self.b,
            self.g_matrix,
            self.h_vector,
            self.lower_bounds,
            self.upper_bounds,
            self.tol,
            first,
            self.q_vector,
            self._free_blocks_well_conditioned,
        )
        return tied_start(segment, *self._scales)

    def _face_minimiser(self, first: TurningPoint) -> TurningPoint:
        """The limit of the path at ``lambda = inf`` when the maximum return is attained on a face.

        For large ``lambda`` the program ``min w^T Sigma w / 2 - (q + lambda mean)^T w`` is
        solved, to leading order, by any maximum-return point, and to the next order by the one
        that minimises ``w^T Sigma w / 2 - q^T w`` over the face ``mean^T w = mean^T first``. That
        point is the ``lambda = 0`` end of a CLA on the face, traced under a generic tilt so its
        own start is a unique vertex. On the face ``mean^T w`` is constant, so a covariance
        that is singular there is first shifted by ``c mean mean^T`` (see :class:`cvxcla._face.FaceShift`),
        which changes the face's objective by a constant only. The free set here is the assets strictly inside their
        box at that point, not the face trace's own free set: there the row ``mean^T w`` can
        pin an asset that sits on a bound, which nothing pins here. On the interior assets the
        returns are a combination of the active rows (moving them along the face keeps the
        maximum), so the first segment holds the point still until an asset with a nonzero
        slope leaves its bound. The active rows are the face trace's.
        """
        mean = self._traced_mean
        tilt = np.random.default_rng(0).standard_normal(self.dimension) * self._scales[1]
        covariance = self.covariance_operator
        if not self._free_blocks_well_conditioned:
            lam_scale, mu_scale = self._scales
            covariance = FaceShift(covariance, mean, lam_scale / mu_scale)
        face = _InternalCLA(
            mean=tilt,
            covariance=covariance,
            lower_bounds=self.lower_bounds,
            upper_bounds=self.upper_bounds,
            a=np.vstack([self.a, mean]),
            b=np.append(self.b, float(mean @ first.weights)),
            g=self.g,
            h=self.h,
            q=self.q_vector,
            tol=self.tol,
            logger=self.logger,
        )
        end = face.turning_points[-1]
        weights, active_ineq = self._settle_face_end(end.weights, end.active_ineq)
        # A row the maximum-return vertex binds stays active where it is still tight: the
        # face trace's own row mean^T w = const can make it redundant there, so that trace
        # may release it, but without it the returns of the free assets need not lie in the
        # span of the active rows, and the first segment would not hold the point still.
        tight = np.abs(self.g_matrix @ weights - self.h_vector) <= self.tol  # pragma: no mutate
        active_ineq = active_ineq | (first.active_ineq & tight)
        free = (weights > self.lower_bounds + self.tol) & (weights < self.upper_bounds - self.tol)
        # Where the point sits on a vertex, complete the basis from the face trace's free set.
        rows = np.vstack([self.a, self.g_matrix[active_ineq]])
        freed, _ = vertex_partition(rows, free, end.free & ~free, np.zeros(rows.shape[0], dtype=bool), -mean)
        free = free | freed
        reject_degenerate_vertex(self.a, self.g_matrix, free, active_ineq)
        # The face trace's round-off can leave a blocked weight a hair off its bound.
        rhs = np.concatenate([self.b, self.h_vector[active_ineq]])
        weights = snap_to_bounds(weights, free, self.lower_bounds, self.upper_bounds, rows, rhs)
        return TurningPoint(free=free, weights=weights, active_ineq=active_ineq)

    def _settle_face_end(
        self, weights: NDArray[np.float64], active_ineq: NDArray[np.bool_]
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """The face trace's end point and active rows, as the trace starts from them.

        The face trace minimises over the face as it is; the plain CLA takes its end as
        it comes. The leveraged CLA overrides this to net overlapping legs.
        """
        return weights, active_ineq

    def segment(self, state: TurningPoint) -> Segment:
        """Solve the reduced KKT system for the critical-line segment at ``state``.

        The first segment also completes the first turning point, recorded before
        any solve: at ``lambda = inf`` it gets the multiplier slopes ``nu_beta`` and
        ``eta_beta`` (see :class:`cvxcla.types.TurningPoint`).
        """
        segment = critical_segment(
            self.covariance_operator,
            self._traced_mean,
            self.a,
            self.b,
            self.g_matrix,
            self.h_vector,
            self.lower_bounds,
            self.upper_bounds,
            self.tol,
            state,
            self.q_vector,
            self._free_blocks_well_conditioned,
        )
        if state.lamb == np.inf:
            self.turning_points[0] = replace(state, nu=segment.nu_beta, eta=segment.eta_beta)
        return segment

    @cached_property
    def q_vector(self) -> NDArray[np.float64]:
        """The linear term ``q`` as a length-``n`` float array (zeros if ``q`` is ``None``)."""
        if self.q is None:
            return np.zeros(self.dimension)
        return np.atleast_1d(np.asarray(self.q, dtype=np.float64))

    @cached_property
    def _q_scale(self) -> float:
        """The largest ``|q_i|`` (``0`` when ``q`` is empty), a scale of the multipliers."""
        return float(np.max(np.abs(self.q_vector), initial=0.0))

    @cached_property
    def _scales(self) -> tuple[float, float]:
        """Return ``(lambda_scale, mu_scale)`` (see :func:`cvxcla._units.problem_scales`)."""
        return problem_scales(self._traced_mean, self.covariance_operator)

    @property
    def lambda_scale(self) -> float:
        """The natural scale of ``lambda`` (covariance scale over return scale).

        The path tracer takes its event-ordering window relative to this scale near
        ``lambda = 0`` (see :func:`cvxcla.pathtracer.select_next_event`).
        """
        return self._scales[0]

    def event_matrix(self, state: TurningPoint, segment: Segment) -> NDArray[np.float64]:
        """Return the ``(n + p, 4)`` event matrix for ``segment`` (see :func:`cvxcla._events.segment_events`).

        The first ``n`` rows are box events and the trailing ``p`` rows are
        inequality-row events; ``step`` decodes a row index ``>= n`` as a row
        event. ``state`` is part of the uniform ``ParametricProblem`` signature;
        the CLA does not need it because ``segment`` already bundles the masks.

        The step that produced ``state`` is the difference between it and the turning
        point before it; that step's echo at ``state.lamb`` is dropped (see
        :func:`cvxcla._events.mask_echo`). An event a hair above ``state.lamb`` is late
        by round-off and fires at ``state.lamb`` (see :func:`cvxcla._events.fire_overdue`).
        """
        lam_scale, mu_scale = self._scales
        events = segment_events(
            segment, self.lower_bounds, self.upper_bounds, self.g_matrix, self.h_vector, lam_scale, mu_scale
        )
        # segment_events returns a fresh matrix, so the passes below work on it in place.
        events = roundoff_events_at_zero(events, segment.gamma, self._gamma_noise(segment), copy=False)
        if len(self.turning_points) >= 2:  # after the first vertex a step has been taken
            before = self.turning_points[-2]
            events = mask_echo(
                events,
                before.free,
                state.free,
                before.active_ineq,
                state.active_ineq,
                state.lamb,
                tie_window(state.lamb, self.tol, lam_scale),
                copy=False,
            )
        return fire_overdue(events, state.lamb, resolution=self._lambda_resolution, copy=False)

    @property
    def _lambda_resolution(self) -> float:
        """The finest ``lambda`` the trace resolves: its round-off floor, ``100 eps`` of the first event.

        The path tracer takes events below it to be at ``lambda = 0`` (see
        :func:`cvxcla.pathtracer.trace`); ``0`` until the first finite turning point exists.
        """
        finite = [tp.lamb for tp in self.turning_points[1:2] if np.isfinite(tp.lamb)]
        return ROUNDOFF_FLOOR * finite[0] if finite else 0.0

    def _gamma_noise(self, segment: Segment) -> NDArray[np.float64]:
        """The round-off level of each multiplier intercept (see :func:`cvxcla._units.gamma_noise`)."""
        return gamma_noise(segment, self.q_vector)

    def state_key(self, state: TurningPoint) -> bytes:
        """The walk's state at ``state``: its free assets and its active rows.

        The path tracer stops with :class:`cvxcla.errors.CycleError` when a key repeats at
        one ``lambda``. Which bound a blocked asset holds is not part of the key: it cannot
        change at a fixed ``lambda`` without the asset first becoming free.
        """
        return np.packbits(np.concatenate([state.free, state.active_ineq])).tobytes()

    def ends_trace(self, sec: int, direction: int) -> bool:
        """Whether the event ``(sec, direction)`` ends the trace: asset ``stop`` leaving its bound."""
        return sec == self.stop and direction >= 2

    def step(self, state: TurningPoint, segment: Segment, sec: int, direction: int, lam: float) -> TurningPoint:
        """Emit the turning point at ``lam`` after flipping the activity at ``sec``.

        ``sec < n`` is a box event on asset ``sec``: a "leaves a bound" event
        (``direction`` in {2, 3}) makes it free, a "moves to a bound" event
        (``direction`` in {0, 1}) blocks it. ``sec >= n`` is an inequality-row
        event on row ``sec - n``: ``direction == 0`` activates the row (its slack
        reached zero), ``direction == 1`` releases it (its multiplier reached
        zero). The weight vector is continuous across either event.

        When the event ends the trace (see :meth:`ends_trace`), the turning point's
        weights come from the segment above it and the free block below it is never
        solved, so its degeneracy guard is skipped.
        """
        n = self.dimension
        free = state.free
        active_ineq = state.active_ineq
        self._check_held_bounds(segment, lam, sec if sec < n else -1)
        if sec < n:
            free = free.copy()
            free[sec] = direction >= 2
        else:
            active_ineq = active_ineq.copy()
            active_ineq[sec - n] = direction == 0
        self._emit(
            lam,
            segment.r_alpha + lam * segment.r_beta,
            free,
            active_ineq,
            segment.nu_alpha + lam * segment.nu_beta,
            segment.eta_alpha + lam * segment.eta_beta,
            guard=not self.ends_trace(sec, direction),
        )
        return self.turning_points[-1]

    def finish(self, state: TurningPoint, segment: Segment) -> None:
        """Emit the minimum-variance endpoint at ``lambda = 0``."""
        self._check_held_bounds(segment, 0.0, -1)
        self._emit(0.0, segment.r_alpha, state.free, state.active_ineq, segment.nu_alpha, segment.eta_alpha)

    def _check_held_bounds(self, segment: Segment, lam: float, event: int) -> None:
        """Check the segment's held bounds where it ends (see :func:`cvxcla._checks.check_held_bounds`).

        A segment that ends at ``lambda = inf`` (an event at the vertex itself) is
        empty and holds nothing, so it is not checked. The multipliers are
        ``Sigma w - q - lambda mu``, so their round-off scales with ``q`` as well as with
        ``Sigma w``: near ``lambda = 0`` the first two nearly cancel, and the probe
        estimate of ``Sigma``'s scale alone can be far smaller than either of them.
        """
        if np.isfinite(lam):
            lam_scale, mu_scale = self._scales
            check_held_bounds(
                segment,
                lam,
                event,
                segment.rows,
                self.lower_bounds,
                self.upper_bounds,
                self.tol,
                mu_scale,
                max(lam_scale * mu_scale, self._q_scale),
            )

    def __repr__(self) -> str:
        """Summarise the problem and its trace in one line, without the data."""
        options = {"leverage": self.leverage, "stop": self.stop}
        extras = [f"{key}={value}" for key, value in options.items() if value is not None]
        extras += ["q"] * (self.q is not None)
        return (
            f"CLA(assets={self.dimension}, equalities={self.a.shape[0]}, inequalities={self.g_matrix.shape[0]}, "
            f"turning_points={len(self)}{''.join(', ' + extra for extra in extras)})"
        )

    def __len__(self) -> int:
        """Get the number of turning points in the efficient frontier.

        Returns:
            The number of turning points currently stored in the object.

        """
        return len(self.turning_points)

    def _first_turning_point(self) -> TurningPoint:
        """Return the maximum-return vertex (see :func:`cvxcla.first.first_turning_point`)."""
        return first_turning_point(
            self._traced_mean,
            self.lower_bounds,
            self.upper_bounds,
            self.a,
            self.b,
            self.g_matrix,
            self.h_vector,
            self.tol,
        )

    def _append(self, tp: TurningPoint, tol: float | None = None) -> None:
        """Append a turning point to the list of turning points.

        This method validates that the turning point satisfies the constraints
        (see :func:`cvxcla._checks.check_feasible`) before adding it to the list.

        Args:
            tp: The turning point to append.
            tol: Tolerance for constraint validation. If None, uses the class's
                tol attribute. Pass 0 for exact validation.

        Raises:
            ValueError: If the turning point violates any constraints.

        """
        tol = self.tol if tol is None else tol
        check_feasible(
            tp.weights,
            self.lower_bounds,
            self.upper_bounds,
            self.a,
            self.b,
            self.g_matrix,
            self.h_vector,
            self.leverage,
            tol,
        )
        self.turning_points.append(tp)

    def _emit(
        self,
        lamb: float,
        weights: NDArray[np.float64],
        free: NDArray[np.bool_],
        active_ineq: NDArray[np.bool_],
        nu: NDArray[np.float64],
        eta: NDArray[np.float64],
        guard: bool = True,
    ) -> None:
        """Build and store a turning point, projecting away sub-tolerance round-off.

        Orchestrates the three steps taken at every turning point: refuse the point
        if the free-asset block is numerically singular (see
        :func:`cvxcla._checks.guard_degeneracy`); project the candidate back onto the feasible
        set to clear sub-tolerance round-off (see
        :func:`cvxcla._projection.project_feasible`); then validate and store it
        (see :meth:`_append`).

        On tie-heavy or near-degenerate problems (a short, near-rank-deficient
        sample covariance, duplicated assets, or many coincident events) accumulated
        floating-point round-off over the many turning points of a large trace can
        place a free weight a hair outside its box. The covariance there has
        near-flat directions (its small eigenvalues) and the round-off lies in
        exactly those directions, so the candidate is optimal to solver precision
        but not exactly feasible; the projection clears it and is a strict no-op for
        the well-posed turning points that are already feasible.
        """
        rows = stacked_rows(self.a, self.g_matrix, active_ineq)
        if guard and not self._free_blocks_well_conditioned:
            guard_degeneracy(self.covariance_operator, lamb, free, rows)
        projected = self._project(weights, active_ineq)
        # project_feasible returns a feasible point itself, unchanged.
        if projected is not weights and not np.array_equal(projected, weights):
            # The projection is a Euclidean one: it spreads a residual over every weight off
            # its cap, so it lifts held weights a hair off their bounds. Where it acts, the
            # rows are first restored on the free weights alone. A blocked weight off its
            # bound by more than the tolerance is not held (the next segment frees it), so it
            # is corrected as free.
            gap = np.minimum(np.abs(weights - self.lower_bounds), np.abs(self.upper_bounds - weights))
            held = ~free & (gap <= self.tol)  # pragma: no mutate
            rhs = np.concatenate([self.b, self.h_vector[active_ineq]])
            snapped = snap_to_bounds(weights, ~held, self.lower_bounds, self.upper_bounds, rows, rhs)
            projected = self._project(snapped, active_ineq)
        weights = projected
        self._append(TurningPoint(lamb=lamb, weights=weights, free=free, active_ineq=active_ineq, nu=nu, eta=eta))

    def _project(self, weights: NDArray[np.float64], active_ineq: NDArray[np.bool_]) -> NDArray[np.float64]:
        """Project ``weights`` onto the feasible set (see :func:`cvxcla._projection.project_feasible`)."""
        return project_feasible(
            weights,
            self.lower_bounds,
            self.upper_bounds,
            self.a,
            self.b,
            self.g_matrix,
            self.h_vector,
            active_ineq,
        )

    @property
    def frontier(self) -> Frontier:
        """Get the efficient frontier constructed from the turning points.

        This property creates a Frontier object from the list of turning points,
        which can be used to analyze the risk-return characteristics of the
        efficient portfolios. The frontier holds the turning points themselves, so
        it knows their ``lambda`` (see :meth:`cvxcla.types.Frontier.at_lambda`), and
        the asset ``names``.

        Returns:
            A Frontier object representing the efficient frontier.

        """
        return Frontier(
            covariance=self.covariance,
            mean=self.mean,
            frontier=list(self.turning_points),
            names=cast("tuple[str, ...] | None", self.names),
        )


class _InternalCLA(CLA):
    """A CLA traced as one step of another computation, exempt from the optimality check.

    Its caller uses only part of the trace and verifies that part itself: the face
    minimiser keeps the endpoint as a starting vertex, the outer trace that follows it is
    checked; the bounded LASSO extrapolates from relaxed traces and certifies the result;
    the leveraged lift is checked through the asset-level CLA it maps back to.
    """

    def _check_optimal(self) -> None:
        """Skip the check: the caller verifies what it uses of this trace."""


@dataclass(frozen=True)
class _LeveragedCLA(_InternalCLA):
    """The CLA over the long/short legs of a leverage-constrained problem.

    Built only by :meth:`CLA._trace_leveraged`; its covariance is a
    :class:`cvxcla._leverage.SignedLift` and its last inequality row is the
    gross-exposure cap. It differs from the plain CLA in four places, all
    stemming from the lifted covariance being singular along "raise both legs of
    one asset":

    * the leave-a-bound event of a leg whose partner is off its lower bound is
      masked, so both legs of an asset are never free together (see
      :func:`cvxcla._leverage.mask_leg_events`);
    * a maximum-return vertex with overlapping legs is netted before the trace
      starts (the LP can return one when the cap is tight with a zero multiplier);
    * the up-front conditioning test is taken on the asset covariance, since the
      lifted form is singular as a whole but never on a free block that is traced.
    * the cap row's events win ties (see :attr:`tie_priority`).

    Attributes:
        lift: The signed leg structure.
    """

    lift: LeverageLift | None = None
    cap_row: int | None = None

    @property
    def tie_priority(self) -> int | None:
        """The event-matrix row of the gross-exposure cap, whose events win ties.

        Ties are otherwise broken by the lowest coordinate, and the cap is the last row.
        Putting it first is what makes the masked walk finite at every tie: a masked leg's
        multiplier slope is twice the cap's, so once the cap's own condition holds, every
        masked leg's does too, and each state at which a lower coordinate is chosen is a
        KKT point of a convex subproblem. ``None`` when the cap was resolved into bounds.
        """
        return None if self.cap_row is None else self.dimension + self.cap_row

    @property
    def _legs(self) -> LeverageLift:
        """The leg structure (always set by :meth:`CLA._trace_leveraged`)."""
        return cast(LeverageLift, self.lift)

    @cached_property
    def _free_blocks_well_conditioned(self) -> bool:
        """Whether the asset covariance clears the singularity floor.

        A traced free block holds at most one leg per asset, so it is a signed
        principal block of the asset covariance and interlacing applies to that.
        """
        return well_conditioned(cast(SignedLift, self.covariance).base)

    def event_matrix(self, state: TurningPoint, segment: Segment) -> NDArray[np.float64]:
        """Return the event matrix with the competing leg events masked."""
        events = super().event_matrix(state, segment)
        legs = self.dimension
        events[:legs] = mask_leg_events(events[:legs], self._legs.partner, segment.at_lower)
        return events

    def _settle_face_end(
        self, weights: NDArray[np.float64], active_ineq: NDArray[np.bool_]
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """Net overlapping legs out of the face trace's end, and drop the rows that release.

        The face trace is a plain CLA on the lifted covariance, which is flat along
        "raise both legs of one asset": its end can hold both legs of an asset above zero,
        and both would then be free, which makes the lifted free block singular. Netting
        keeps the asset weights, so the variance and the return (the face) are unchanged,
        and only lowers the gross exposure: it is the same face minimiser without the
        overlap. A row it moves off its bound, the gross cap in particular, is no longer
        active.
        """
        netted = self._legs.net(weights)  # unchanged when no legs overlap
        slack = np.abs(self.g_matrix @ netted - self.h_vector)
        return netted, active_ineq & (slack <= self.tol)

    def _first_turning_point(self) -> TurningPoint:
        """Return the maximum-return vertex with overlapping legs netted out."""
        first = super()._first_turning_point()
        netted = self._legs.net(first.weights)
        if np.array_equal(netted, first.weights):
            return first
        return classify_vertex(
            netted, self.lower_bounds, self.upper_bounds, self.a, self.g_matrix, self.h_vector, self.tol
        )
