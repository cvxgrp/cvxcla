"""A dense linear-program front end to HiGHS, in the shape of ``scipy.optimize.linprog``.

Solves ``min c^T x`` subject to ``A_ub x <= b_ub``, ``A_eq x = b_eq`` and
``l <= x <= u`` with the dual simplex of HiGHS (through ``highspy``), and returns
the fields of :class:`scipy.optimize.OptimizeResult` the package reads: ``x``,
``fun``, ``status``, ``success``, ``message`` and the marginals of the bounds and
rows. The status codes and the signs of the marginals follow ``linprog``: a
marginal is the derivative of the optimal value with respect to the bound or the
right-hand side.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass, field

import highspy
import numpy as np
from numpy.typing import ArrayLike, NDArray

_STATUS = {
    highspy.HighsModelStatus.kOptimal: 0,
    highspy.HighsModelStatus.kTimeLimit: 1,
    highspy.HighsModelStatus.kIterationLimit: 1,
    highspy.HighsModelStatus.kInfeasible: 2,
    highspy.HighsModelStatus.kUnbounded: 3,
    highspy.HighsModelStatus.kUnboundedOrInfeasible: 3,
}

_MESSAGE = {
    0: "Optimization terminated successfully.",
    1: "Iteration or time limit reached.",
    2: "The problem is infeasible.",
    3: "The problem is unbounded.",
}

Bound = tuple[float | None, float | None]

FEASIBILITY_TOLERANCE = 1e-7
"""HiGHS's default primal and dual feasibility tolerance, set on every solve unless overridden."""

# One solver per thread, cleared before every solve: building a Highs object costs about a
# quarter of a small solve, and a shared one is not safe across threads.
_SOLVERS = threading.local()


def _solver() -> highspy.Highs:
    """This thread's HiGHS instance, with no model, solution or basis; built on first use."""
    h: highspy.Highs | None = getattr(_SOLVERS, "highs", None)
    if h is None:
        h = highspy.Highs()  # type: ignore[no-untyped-call]  # highspy leaves __init__ unannotated
        h.setOptionValue("output_flag", False)
        _SOLVERS.highs = h
    else:
        h.clearModel()  # drops the model and all solver data (solution, basis); keeps the options
    return h


@dataclass(frozen=True)
class Marginals:
    """Marginals of one group of constraints (``res.lower.marginals`` and so on)."""

    marginals: NDArray[np.float64]


@dataclass(frozen=True)
class LPResult:
    """The solution of :func:`linprog`, with the fields of ``scipy``'s result that we use."""

    x: NDArray[np.float64]
    fun: float
    status: int
    message: str
    lower: Marginals = field(repr=False)
    upper: Marginals = field(repr=False)
    ineqlin: Marginals = field(repr=False)
    eqlin: Marginals = field(repr=False)

    @property
    def success(self) -> bool:
        """Whether HiGHS found an optimum."""
        return self.status == 0


def _bounds(bounds: Bound | Sequence[Bound], n: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Expand ``bounds`` (one pair for every variable, or a pair each) to two arrays; ``None`` is unbounded."""
    pairs = np.array(bounds, dtype=object).reshape(-1, 2)
    pairs = np.broadcast_to(pairs, (n, 2))
    lower = np.array([-np.inf if v is None else float(v) for v in pairs[:, 0]], dtype=np.float64)
    upper = np.array([np.inf if v is None else float(v) for v in pairs[:, 1]], dtype=np.float64)
    return lower, upper


def _rows(matrix: ArrayLike | None, n: int) -> NDArray[np.float64]:
    """Return a constraint block as a dense ``(k, n)`` array, ``(0, n)`` when absent."""
    return np.zeros((0, n)) if matrix is None else np.asarray(matrix, dtype=np.float64).reshape(-1, n)


def linprog(
    c: ArrayLike,
    A_ub: ArrayLike | None = None,  # noqa: N803 - the names of scipy.optimize.linprog
    b_ub: ArrayLike | None = None,
    A_eq: ArrayLike | None = None,  # noqa: N803
    b_eq: ArrayLike | None = None,
    bounds: Bound | Sequence[Bound] = (0.0, None),
    feasibility_tolerance: float = FEASIBILITY_TOLERANCE,
) -> LPResult:
    """Minimise ``c^T x`` over ``A_ub x <= b_ub``, ``A_eq x = b_eq`` and ``bounds`` with HiGHS.

    Args:
        c: Cost vector (length ``n``).
        A_ub: Inequality rows (``k x n``), or ``None``.
        b_ub: Inequality right-hand side (length ``k``), or ``None``.
        A_eq: Equality rows (``m x n``), or ``None``.
        b_eq: Equality right-hand side (length ``m``), or ``None``.
        bounds: One ``(lower, upper)`` pair for every variable, or one pair each;
            ``None`` is unbounded. Defaults to ``x >= 0``, as in ``linprog``.
        feasibility_tolerance: HiGHS's primal and dual feasibility tolerance, absolute in
            the units of the program; HiGHS accepts values down to ``1e-10``.

    Returns:
        The solution, in the form of ``scipy.optimize.linprog``'s result.
    """
    cost = np.asarray(c, dtype=np.float64).ravel()
    n = cost.shape[0]
    a_ub, a_eq = _rows(A_ub, n), _rows(A_eq, n)
    rhs_ub = np.asarray(b_ub if b_ub is not None else np.zeros(0), dtype=np.float64).ravel()
    rhs_eq = np.asarray(b_eq if b_eq is not None else np.zeros(0), dtype=np.float64).ravel()
    matrix = np.vstack([a_ub, a_eq])
    lower, upper = _bounds(bounds, n)

    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = n, matrix.shape[0]
    lp.col_cost_ = cost
    lp.col_lower_, lp.col_upper_ = lower, upper
    lp.row_lower_ = np.concatenate([np.full(a_ub.shape[0], -np.inf), rhs_eq])
    lp.row_upper_ = np.concatenate([rhs_ub, rhs_eq])
    cols, rows = np.nonzero(matrix.T)  # column-wise, rows ascending within a column
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = np.concatenate([[0], np.cumsum(np.bincount(cols, minlength=n))]).astype(np.int32)
    lp.a_matrix_.index_ = rows.astype(np.int32)
    lp.a_matrix_.value_ = matrix[rows, cols]

    h = _solver()
    h.setOptionValue("primal_feasibility_tolerance", feasibility_tolerance)
    h.setOptionValue("dual_feasibility_tolerance", feasibility_tolerance)
    h.passModel(lp)
    h.run()
    model_status = h.getModelStatus()
    status = _STATUS.get(model_status, 4)
    solution = h.getSolution()
    x = np.asarray(solution.col_value, dtype=np.float64) if status == 0 else np.full(n, np.nan)
    col_dual = np.asarray(solution.col_dual, dtype=np.float64) if status == 0 else np.zeros(n)
    row_dual = np.asarray(solution.row_dual, dtype=np.float64) if status == 0 else np.zeros(matrix.shape[0])
    # A reduced cost is the marginal of the bound the variable sits on: >= 0 at a lower bound.
    at_lower = col_dual > 0
    return LPResult(
        x=x,
        fun=float(h.getInfo().objective_function_value) if status == 0 else np.nan,
        status=status,
        message=f"{_MESSAGE.get(status, 'HiGHS stopped.')} (HiGHS: {h.modelStatusToString(model_status)})",
        lower=Marginals(np.where(at_lower, col_dual, 0.0)),
        upper=Marginals(np.where(at_lower, 0.0, col_dual)),
        ineqlin=Marginals(row_dual[: a_ub.shape[0]]),
        eqlin=Marginals(row_dual[a_ub.shape[0] :]),
    )
