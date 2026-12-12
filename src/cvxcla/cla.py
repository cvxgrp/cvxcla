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
from ._events import roundoff_events_at_zero, segment_events
from ._kkt import Segment, critical_segment
from ._labels import as_names
from ._leverage import LeverageLift, SignedLift, mask_leg_events, tighten_at_minimum_gross
from ._linalg import DenseOperator
from ._projection import project_feasible
from .errors import InfeasibleProblemError
from .first import classify_vertex, first_turning_point, reject_degenerate_vertex, vertex_partition
from .operators import DenseCovariance, QuadraticForm
from .pathtracer import InequalityConstrained, trace
from .types import Frontier, TurningPoint

# Multiplier intercepts within this many ulps per dimension of the terms that form them are zero.
_GAMMA_NOISE_ULPS = 100


def _independent_equalities(
    a: NDArray[np.float64], b: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Drop the rows of ``A w = b`` that are linear combinations of earlier rows.

    A redundant row leaves the feasible set unchanged but makes every Schur
    complement of the reduced KKT system singular. Rows are taken in order and kept
    while they raise the rank; each dropped row must then agree with the kept ones on
    the right-hand side, or the system is inconsistent.

    Args:
        a: Equality-constraint matrix (``m x n``).
        b: Equality-constraint right-hand side (length ``m``).

    Returns:
        The independent rows ``(a, b)``; the input itself when none is redundant.

    Raises:
        InfeasibleProblemError: If a dependent row contradicts the rows it depends on.
    """
    kept: list[int] = []
    for i in range(a.shape[0]):
        if int(np.linalg.matrix_rank(a[[*kept, i]])) > len(kept):
            kept.append(i)
    if len(kept) == a.shape[0]:
        return a, b
    dropped = [i for i in range(a.shape[0]) if i not in kept]
    coef = np.linalg.lstsq(a[kept].T, a[dropped].T, rcond=None)[0]
    scale = 1.0 + float(np.max(np.abs(b), initial=0.0))
    if np.max(np.abs(coef.T @ b[kept] - b[dropped])) > 1e-9 * scale:  # pragma: no mutate
        msg = "The equality constraints are inconsistent: a dependent row of A w = b contradicts the others"
        raise InfeasibleProblemError(msg)
    return a[kept], b[kept]


def _owned(value: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return a read-only float copy of ``value``, owned by the problem.

    The frontier is traced in the constructor, so an input changed afterwards would
    leave the stored turning points out of step with the arrays the object exposes
    (``frontier`` evaluates returns and variances from them). Copying decouples the
    object from the caller's arrays, and the read-only flag keeps its own copy fixed.

    Args:
        value: An array-like input (``mean``, a bound, a constraint, a dense covariance).

    Returns:
        A new, non-writeable ``float64`` array with the same shape and values.
    """
    owned = np.array(value, dtype=np.float64, copy=True)
    owned.setflags(write=False)
    return owned


def _own_inputs(cla: "CLA") -> None:
    """Replace every array input of ``cla`` by a read-only copy (see :func:`_owned`).

    A ``QuadraticForm`` backend is passed through unchanged: it may hold structured
    or large data, and keeping it fixed is the backend's responsibility.

    Args:
        cla: The problem being constructed.

    Raises:
        TypeError: If the covariance is an operator (it has ``solve_free``) that does
            not subclass ``QuadraticForm``, such as one built with ``cvx-linalg``.
    """
    for name in ("mean", "lower_bounds", "upper_bounds", "a", "b"):
        object.__setattr__(cla, name, _owned(getattr(cla, name)))  # frozen dataclass
    for name in ("g", "h", "q"):
        if getattr(cla, name) is not None:
            object.__setattr__(cla, name, _owned(getattr(cla, name)))
    if not isinstance(cla.covariance, QuadraticForm):
        if hasattr(cla.covariance, "solve_free"):
            msg = (
                f"covariance is an operator ({type(cla.covariance).__name__}) but not a "
                "cvxcla.QuadraticForm: cvxcla no longer depends on cvx-linalg, so a backend "
                "must subclass cvxcla.QuadraticForm (see cvxcla.operators for the bundled ones)"
            )
            raise TypeError(msg)
        object.__setattr__(cla, "covariance", _owned(cla.covariance))


def _check_finite_inputs(cla: "CLA") -> None:
    """Refuse non-finite data before anything is traced.

    ``mean``, ``a``, ``b``, ``g``, ``h`` and ``q`` must be finite, and the bounds must not be
    NaN; an infinite bound is allowed (an unbounded box, which the linear program of
    the first vertex handles). A dense covariance is checked when it is wrapped (see
    :func:`cvxcla.operators.dense_covariance`); a user-supplied backend is responsible
    for its own data. Without this check a NaN in ``mean`` traced a meaningless
    frontier without complaint and an infinite covariance entry failed deep inside
    the first solve.

    Args:
        cla: The problem being constructed.

    Raises:
        ValueError: Naming the first offending input.
    """
    inputs = [
        ("mean", cla.mean),
        ("a", cla.a),
        ("b", cla.b),
        ("g", cla.g_matrix),
        ("h", cla.h_vector),
        ("q", cla.q_vector),
    ]
    for name, value in inputs:
        if not np.all(np.isfinite(np.asarray(value, dtype=np.float64))):
            msg = f"{name} must be finite (no NaN or infinite entries)"
            raise ValueError(msg)
    for name, value in [("lower_bounds", cla.lower_bounds), ("upper_bounds", cla.upper_bounds)]:
        if np.any(np.isnan(np.asarray(value, dtype=np.float64))):
            msg = f"{name} must not contain NaN (infinite bounds are allowed)"
            raise ValueError(msg)


def _covariance_shape(covariance: NDArray[np.float64] | QuadraticForm) -> tuple[int, ...]:
    """Return the shape of a dense covariance, or ``(n, n)`` for a ``QuadraticForm`` backend."""
    if isinstance(covariance, QuadraticForm):
        return (covariance.n, covariance.n)
    return np.shape(covariance)


def _check_shapes(cla: "CLA") -> None:
    """Refuse mis-shaped inputs, naming the argument at fault.

    ``n`` is the length of ``mean``. Without this check a mis-shaped input surfaced as
    a NumPy broadcasting or ``LinAlgError`` deep inside the first solve. ``a`` may be a
    single row given as a vector, and ``b`` a scalar.

    Args:
        cla: The problem being constructed.

    Raises:
        ValueError: If ``mean`` is not a non-empty vector, the covariance is not
            ``n x n``, a bound does not have ``n`` entries, ``a`` does not have ``n``
            columns, ``b`` does not match the rows of ``a``, ``g`` does not have ``n``
            columns, ``h`` does not match the rows of ``g``, or ``q`` does not have
            ``n`` entries.
    """
    _check_mean_and_covariance(cla)
    _check_bounds_shape(cla)
    _check_rows(cla)


def _check_mean_and_covariance(cla: "CLA") -> None:
    """Refuse a ``mean`` that is not a non-empty vector, or a covariance that is not ``n x n``."""
    if cla.mean.ndim != 1 or cla.mean.shape[0] == 0:
        msg = f"mean must be a non-empty vector of length n, got shape {cla.mean.shape}"
        raise ValueError(msg)
    n = cla.dimension
    shape = _covariance_shape(cla.covariance)
    if shape != (n, n):
        msg = f"mean and covariance disagree: mean has {n} entries, so covariance must be {n} x {n}, got shape {shape}"
        raise ValueError(msg)


def _check_bounds_shape(cla: "CLA") -> None:
    """Refuse a bound that does not have one entry per asset."""
    n = cla.dimension
    for name in ("lower_bounds", "upper_bounds"):
        bound = getattr(cla, name)
        if bound.shape != (n,):
            msg = f"{name} must have one entry per asset ({n}), got shape {bound.shape}"
            raise ValueError(msg)


def _check_rows(cla: "CLA") -> None:
    """Refuse ``a``, ``b``, ``g``, ``h`` or ``q`` of the wrong shape."""
    n = cla.dimension
    a = np.atleast_2d(cla.a)
    if a.ndim != 2 or a.shape[1] != n:
        msg = f"a must have {n} columns, got shape {cla.a.shape}"
        raise ValueError(msg)
    if np.atleast_1d(cla.b).shape != (a.shape[0],):
        msg = f"b must have one entry per row of a ({a.shape[0]}), got shape {cla.b.shape}"
        raise ValueError(msg)
    if cla.g_matrix.shape[1] != n:
        msg = f"g must have {n} columns, got shape {cla.g_matrix.shape}"
        raise ValueError(msg)
    if cla.h_vector.shape[0] != cla.g_matrix.shape[0]:
        msg = f"h must have {cla.g_matrix.shape[0]} entries, got {cla.h_vector.shape[0]}"
        raise ValueError(msg)
    if cla.q_vector.shape != (n,):
        msg = f"q must have {n} entries, got shape {cla.q_vector.shape}"
        raise ValueError(msg)


def _check_options(cla: "CLA") -> None:
    """Refuse an invalid ``tol``, ``stop`` or ``leverage``, or ``stop`` with ``leverage``.

    Args:
        cla: The problem being constructed.

    Raises:
        ValueError: If ``tol`` is not a positive finite number, ``stop`` is not an
            asset index, ``leverage`` is not a positive finite number, or ``stop`` is
            combined with ``leverage``.
    """
    n = cla.dimension
    if not (np.isfinite(cla.tol) and cla.tol > 0):
        msg = f"tol must be a positive finite number, got {cla.tol}"
        raise ValueError(msg)
    if cla.stop is not None and not 0 <= cla.stop < n:
        msg = f"stop must be an asset index in [0, {n}), got {cla.stop}"
        raise ValueError(msg)
    if cla.leverage is None:
        return
    if not (np.isfinite(cla.leverage) and cla.leverage > 0):
        msg = f"leverage must be a positive finite number, got {cla.leverage}"
        raise ValueError(msg)
    if cla.stop is not None:
        msg = "stop is not supported together with leverage"
        raise ValueError(msg)


class _FaceShift(QuadraticForm):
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
        (see :func:`_own_inputs`). Redundant equality rows (a row in the span of the
        others, such as a repeated budget) are then dropped, keeping the earliest independent rows;
        ``a`` and ``b`` then hold the reduced system.

        Raises:
            ValueError: If an input has the wrong shape (see :func:`_check_shapes`),
                ``names`` does not hold one distinct name per asset, ``tol`` or
                ``leverage`` is not a positive finite number, ``stop`` is not an asset
                index or is combined with ``leverage``, or an input is not finite (see
                :func:`_check_finite_inputs`).
            TypeError: If ``names`` is a single string rather than a sequence of them.
            InfeasibleProblemError: If the constraints admit no portfolio, including
                an equality system whose dependent rows contradict the others.
            DegenerateProblemError: If the problem is feasible but outside the
                supported domain (see :mod:`cvxcla.errors`).
            NumericalError: If the trace breaks down numerically.

        """
        _own_inputs(self)
        _check_shapes(self)
        object.__setattr__(self, "names", as_names(self.names, self.dimension))
        _check_finite_inputs(self)
        _check_options(self)
        a, b = _independent_equalities(np.atleast_2d(np.asarray(self.a, dtype=np.float64)), np.atleast_1d(self.b))
        a.setflags(write=False)
        b.setflags(write=False)
        object.__setattr__(self, "a", a)  # frozen dataclass: normalise once, before tracing
        object.__setattr__(self, "b", b)
        if self.leverage is None:
            trace(self)
        else:
            self._trace_leveraged(self.leverage)
        self._restore_mean_units()

    @cached_property
    def _mean_shift(self) -> tuple[float, float, NDArray[np.float64]]:
        """Return ``(c, d, r)``: the trace runs on ``(mean - c) / d`` (see :attr:`_traced_mean`).

        When ``1`` lies in the row space of ``A`` (``A^T r = 1``, e.g. a budget row
        ``1'w = b``), ``1'w`` is the same for every feasible portfolio, so subtracting
        ``c`` from every return changes the objective by a constant only, and dividing
        ``mean`` by ``d`` relabels ``lambda`` as ``lambda d``. Centring on the midpoint
        of ``mean`` and scaling to unit half-range makes the event and held-bound
        tolerances, which are absolute in ``mean``, see the spread of the returns rather
        than their level: returns ``0.5 +- 1e-10`` trace like ``+-1`` (issue #967).
        Without such a row, or with all returns equal, it is the identity ``(0, 1, 0)``.
        """
        identity = 0.0, 1.0, np.zeros(self.a.shape[0])
        ones = np.ones(self.dimension)
        r = np.asarray(np.linalg.lstsq(self.a.T, ones, rcond=None)[0], dtype=np.float64)
        if not np.allclose(self.a.T @ r, ones, rtol=0.0, atol=1e-12):  # pragma: no mutate
            return identity
        hi, lo = float(np.max(self.mean)), float(np.min(self.mean))
        if hi == lo:
            return identity
        return (hi + lo) / 2, (hi - lo) / 2, r

    @cached_property
    def _traced_mean(self) -> NDArray[np.float64]:
        """The returns the trace runs on: ``(mean - c) / d`` (see :attr:`_mean_shift`)."""
        c, d, _ = self._mean_shift
        if c == 0.0 and d == 1.0:
            return self.mean
        return (self.mean - c) / d

    def _restore_mean_units(self) -> None:
        """Map the turning points traced on :attr:`_traced_mean` back to ``mean``.

        With ``lambda' (mean - c) / d = lambda (mean - c 1)`` the original problem has
        ``lambda = lambda' / d``, ``eta = eta'`` and ``nu = nu' + lambda c r``; at
        ``lambda = inf`` the recorded slopes become ``d nu' + c r`` and ``d eta'``.
        The weights are unchanged.
        """
        c, d, r = self._mean_shift
        if c == 0.0 and d == 1.0:
            return
        restored = []
        for tp in self.turning_points:
            if tp.lamb == np.inf:
                restored.append(replace(tp, nu=d * tp.nu + c * r, eta=d * tp.eta))
            else:
                lamb = tp.lamb / d
                restored.append(replace(tp, lamb=lamb, nu=tp.nu + lamb * c * r))
        self.turning_points[:] = restored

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
        lam_scale, mu_scale = self._scales
        root = float(np.sqrt(np.finfo(np.float64).eps))
        floor = root * max(lam_scale * mu_scale, float(np.max(np.abs(segment.gamma), initial=0.0)))
        tied = np.abs(segment.delta) <= root * mu_scale
        wrong = (segment.at_lower & (segment.gamma < -floor)) | (segment.at_upper & (segment.gamma > floor))
        return bool(np.any(tied & wrong))

    def _face_minimiser(self, first: TurningPoint) -> TurningPoint:
        """The limit of the path at ``lambda = inf`` when the maximum return is attained on a face.

        For large ``lambda`` the program ``min w^T Sigma w / 2 - (q + lambda mean)^T w`` is
        solved, to leading order, by any maximum-return point, and to the next order by the one
        that minimises ``w^T Sigma w / 2 - q^T w`` over the face ``mean^T w = mean^T first``. That
        point is the ``lambda = 0`` end of a CLA on the face, traced under a generic tilt so its
        own start is a unique vertex. On the face ``mean^T w`` is constant, so a covariance
        that is singular there is first shifted by ``c mean mean^T`` (see :class:`_FaceShift`),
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
            covariance = _FaceShift(covariance, mean, lam_scale / mu_scale)
        face = CLA(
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
        free = (end.weights > self.lower_bounds + self.tol) & (end.weights < self.upper_bounds - self.tol)
        # Where the point sits on a vertex, complete the basis from the face trace's free set.
        rows = np.vstack([self.a, self.g_matrix[end.active_ineq]])
        freed, _ = vertex_partition(rows, free, end.free & ~free, np.zeros(rows.shape[0], dtype=bool), -mean)
        free = free | freed
        reject_degenerate_vertex(self.a, self.g_matrix, free, end.active_ineq)
        return TurningPoint(free=free, weights=end.weights, active_ineq=end.active_ineq)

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
    def _scales(self) -> tuple[float, float]:
        """Return ``(lambda_scale, mu_scale)``, the natural units of the problem.

        ``mu_scale`` is ``max |mu|`` and the covariance scale is ``max |Sigma v| / n``
        over two probes ``v``: the equal-weight portfolio and a fixed pseudo-random
        sign vector. Products are available for any backend. The second probe guards
        against a covariance that cancels along ``1``: splitting coefficients into
        long and short legs (``S^T G S`` with ``S = [I, -I]``) gives ``Sigma 1 = 0``
        up to round-off, and a round-off scale would set every weight-slope floor
        astronomically high and suppress the move-to-bound events. For a covariance
        with mostly positive correlations ``|Sigma 1|`` dominates and the scale is
        unchanged. Their ratio is the scale of ``lambda``, at which risk and return
        balance. Both are positively homogeneous: rescaling ``mu`` by ``c`` and
        ``Sigma`` by ``s`` rescales them by ``c`` and ``s / c``, which is what makes
        the event tests invariant under a change of units. A zero scale (``mu = 0``
        or ``Sigma = 0``) falls back to ``1``.
        """
        n = self.dimension
        mu_scale = float(np.max(np.abs(self._traced_mean))) if n else 0.0
        probes = np.column_stack([np.ones(n), np.random.default_rng(0).choice([-1.0, 1.0], size=n)])
        cov_scale = float(np.max(np.abs(self.covariance_operator.matvec(probes)))) / n if n else 0.0
        mu_scale = mu_scale if mu_scale > 0 else 1.0
        cov_scale = cov_scale if cov_scale > 0 else 1.0
        return cov_scale / mu_scale, mu_scale

    @property
    def lambda_scale(self) -> float:
        """The natural scale of ``lambda`` (covariance scale over return scale).

        The path tracer takes its event-ordering window relative to this scale near
        ``lambda = 0`` (see :func:`cvxcla.pathtracer.select_next_event`).
        """
        return self._scales[0]

    def event_matrix(self, state: TurningPoint, segment: Segment) -> NDArray[np.float64]:  # noqa: ARG002
        """Return the ``(n + p, 4)`` event matrix for ``segment`` (see :func:`cvxcla._events.segment_events`).

        The first ``n`` rows are box events and the trailing ``p`` rows are
        inequality-row events; ``step`` decodes a row index ``>= n`` as a row
        event. ``state`` is part of the uniform ``ParametricProblem`` signature;
        the CLA does not need it because ``segment`` already bundles the masks.
        """
        lam_scale, mu_scale = self._scales
        events = segment_events(
            segment, self.lower_bounds, self.upper_bounds, self.g_matrix, self.h_vector, lam_scale, mu_scale
        )
        return roundoff_events_at_zero(events, segment.gamma, self._gamma_noise(segment))

    def _gamma_noise(self, segment: Segment) -> NDArray[np.float64]:
        """The round-off level of each multiplier intercept ``gamma``.

        ``gamma = Sigma r_alpha + C^T nu_alpha - q`` is a sum of terms that can cancel:
        when the fit at ``lambda = 0`` makes every gradient vanish (a LASSO with more
        predictors than observations interpolates, issue #957) the intercepts are pure
        round-off of terms of size ``|q|``, and their roots scatter around zero on
        either side. Measured against those terms with the inner-product bound
        ``n eps``, such an intercept is zero. A genuinely small one is not: an
        ill-conditioned covariance has intercepts as small as its variances, but they
        are not the residue of a cancellation (issue #954).
        """
        rows = np.vstack([self.a, self.g_matrix[segment.active_ineq]])
        nu = np.concatenate([segment.nu_alpha, segment.eta_alpha[segment.active_ineq]])
        sigma_w = np.asarray(self.covariance_operator.matvec(segment.r_alpha), dtype=np.float64)
        terms = np.abs(sigma_w) + np.abs(rows.T @ nu) + np.abs(self.q_vector)
        noise: NDArray[np.float64] = _GAMMA_NOISE_ULPS * self.dimension * float(np.finfo(np.float64).eps) * terms
        return noise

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
            rows = np.vstack([self.a, self.g_matrix[segment.active_ineq]])
            check_held_bounds(
                segment,
                lam,
                event,
                rows,
                self.lower_bounds,
                self.upper_bounds,
                self.tol,
                mu_scale,
                max(lam_scale * mu_scale, float(np.max(np.abs(self.q_vector), initial=0.0))),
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
        if guard and not self._free_blocks_well_conditioned:
            guard_degeneracy(self.covariance_operator, lamb, free, np.vstack([self.a, self.g_matrix[active_ineq]]))
        weights = project_feasible(
            weights,
            self.lower_bounds,
            self.upper_bounds,
            self.a,
            self.b,
            self.g_matrix,
            self.h_vector,
            active_ineq,
        )
        self._append(TurningPoint(lamb=lamb, weights=weights, free=free, active_ineq=active_ineq, nu=nu, eta=eta))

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


@dataclass(frozen=True)
class _LeveragedCLA(CLA):
    """The CLA over the long/short legs of a leverage-constrained problem.

    Built only by :meth:`CLA._trace_leveraged`; its covariance is a
    :class:`cvxcla._leverage.SignedLift` and its last inequality row is the
    gross-exposure cap. It differs from the plain CLA in three places, all
    stemming from the lifted covariance being singular along "raise both legs of
    one asset":

    * the leave-a-bound event of a leg whose partner is off its lower bound is
      masked, so both legs of an asset are never free together (see
      :func:`cvxcla._leverage.mask_leg_events`);
    * a maximum-return vertex with overlapping legs is netted before the trace
      starts (the LP can return one when the cap is tight with a zero multiplier);
    * the up-front conditioning test is taken on the asset covariance, since the
      lifted form is singular as a whole but never on a free block that is traced.

    Attributes:
        lift: The signed leg structure.
    """

    lift: LeverageLift | None = None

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

    def _first_turning_point(self) -> TurningPoint:
        """Return the maximum-return vertex with overlapping legs netted out."""
        first = super()._first_turning_point()
        netted = self._legs.net(first.weights)
        if np.array_equal(netted, first.weights):
            return first
        return classify_vertex(
            netted, self.lower_bounds, self.upper_bounds, self.a, self.g_matrix, self.h_vector, self.tol
        )
