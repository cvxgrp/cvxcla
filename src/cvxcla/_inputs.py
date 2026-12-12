"""Input ownership and validation for :class:`cvxcla.cla.CLA`.

The constructor copies its array inputs into read-only arrays it owns, refuses
mis-shaped, non-finite or invalid inputs with a message naming the argument at fault,
and drops redundant equality rows, all before anything is traced. The checks read the
problem through :class:`ProblemInputs`, so this module never imports the solver.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from .errors import InfeasibleProblemError
from .operators import QuadraticForm


class ProblemInputs(Protocol):
    """The inputs of a portfolio problem, as :class:`cvxcla.cla.CLA` holds them."""

    @property
    def mean(self) -> NDArray[np.float64]:
        """Expected returns."""
        ...  # pragma: no cover

    @property
    def covariance(self) -> NDArray[np.float64] | QuadraticForm:
        """Dense covariance or a ``QuadraticForm`` backend."""
        ...  # pragma: no cover

    @property
    def lower_bounds(self) -> NDArray[np.float64]:
        """Lower bounds on the weights."""
        ...  # pragma: no cover

    @property
    def upper_bounds(self) -> NDArray[np.float64]:
        """Upper bounds on the weights."""
        ...  # pragma: no cover

    @property
    def a(self) -> NDArray[np.float64]:
        """Equality matrix ``A`` of ``A w = b``."""
        ...  # pragma: no cover

    @property
    def b(self) -> NDArray[np.float64]:
        """Equality right-hand side ``b``."""
        ...  # pragma: no cover

    @property
    def g(self) -> NDArray[np.float64] | None:
        """Inequality matrix ``G`` of ``G w <= h``, if any."""
        ...  # pragma: no cover

    @property
    def h(self) -> NDArray[np.float64] | None:
        """Inequality right-hand side ``h``, if any."""
        ...  # pragma: no cover

    @property
    def q(self) -> NDArray[np.float64] | None:
        """Linear term ``q``, if any."""
        ...  # pragma: no cover

    @property
    def tol(self) -> float:
        """Tolerance."""
        ...  # pragma: no cover

    @property
    def stop(self) -> int | None:
        """Asset whose leaving its bound ends the trace, if any."""
        ...  # pragma: no cover

    @property
    def leverage(self) -> float | None:
        """Gross-exposure cap, if any."""
        ...  # pragma: no cover

    @property
    def names(self) -> Sequence[str] | None:
        """Asset names, if any."""
        ...  # pragma: no cover

    @property
    def dimension(self) -> int:
        """Number of assets ``n``."""
        ...  # pragma: no cover

    @property
    def g_matrix(self) -> NDArray[np.float64]:
        """``G`` as a ``(p, n)`` array."""
        ...  # pragma: no cover

    @property
    def h_vector(self) -> NDArray[np.float64]:
        """``h`` as a ``(p,)`` array."""
        ...  # pragma: no cover

    @property
    def q_vector(self) -> NDArray[np.float64]:
        """``q`` as a length-``n`` array."""
        ...  # pragma: no cover


def independent_equalities(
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


def own_inputs(cla: ProblemInputs) -> None:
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


def check_finite_inputs(cla: ProblemInputs) -> None:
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


def check_shapes(cla: ProblemInputs) -> None:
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


def _check_mean_and_covariance(cla: ProblemInputs) -> None:
    """Refuse a ``mean`` that is not a non-empty vector, or a covariance that is not ``n x n``."""
    if cla.mean.ndim != 1 or cla.mean.shape[0] == 0:
        msg = f"mean must be a non-empty vector of length n, got shape {cla.mean.shape}"
        raise ValueError(msg)
    n = cla.dimension
    shape = _covariance_shape(cla.covariance)
    if shape != (n, n):
        msg = f"mean and covariance disagree: mean has {n} entries, so covariance must be {n} x {n}, got shape {shape}"
        raise ValueError(msg)


def _check_bounds_shape(cla: ProblemInputs) -> None:
    """Refuse a bound that does not have one entry per asset."""
    n = cla.dimension
    for name in ("lower_bounds", "upper_bounds"):
        bound = getattr(cla, name)
        if bound.shape != (n,):
            msg = f"{name} must have one entry per asset ({n}), got shape {bound.shape}"
            raise ValueError(msg)


def _check_rows(cla: ProblemInputs) -> None:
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


def check_options(cla: ProblemInputs) -> None:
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
