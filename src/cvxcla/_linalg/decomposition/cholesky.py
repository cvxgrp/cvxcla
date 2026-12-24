"""Cholesky decomposition utilities for covariance matrices."""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import cast

import numpy as np
from numpy.linalg import cholesky as _cholesky

from ..core.types import Matrix, Vector

try:  # SciPy's triangular solves keep a factored solve at O(n^2) per right-hand side.
    # LAPACK's potrf/potrs are called directly: they are what scipy.linalg.cho_factor and
    # cho_solve run, with the same arguments, so the bits agree, but without the wrappers'
    # batching, dispatch and input checks, which cost more than a small solve itself.
    from scipy.linalg.lapack import get_lapack_funcs  # type: ignore[import-untyped]

    _dpotrf, _dpotrs = get_lapack_funcs(("potrf", "potrs"), dtype=np.float64)

    _HAVE_SCIPY = True
except ImportError:  # pragma: no cover - depends on the environment; the fallback is tested by patching the flag
    _HAVE_SCIPY = False


def cholesky_solve(cov: Matrix, rhs: Vector | Matrix) -> Vector | Matrix:
    """Solve ``cov @ x = rhs`` using the Cholesky decomposition.

    The Cholesky factorisation is attempted first for numerical stability;
    when *cov* is not positive-definite the solve falls back to LU
    decomposition. With SciPy installed (the ``scipy`` extra) the factor is
    applied by two triangular solves, so the whole solve costs one
    factorisation. Without it, NumPy has no triangular solve, and a successful
    Cholesky is followed by a single LU solve.

    Args:
        cov: A positive definite covariance matrix of shape (n, n).
        rhs: Right-hand side vector of length n or matrix of shape (n, k).

    Returns:
        The solution x to ``cov @ x = rhs`` with the same shape as *rhs*.

    Raises:
        np.linalg.LinAlgError: When both the Cholesky and LU-based solves fail.

    Example:
        >>> import numpy as np
        >>> from cvxcla._linalg.decomposition.cholesky import cholesky_solve
        >>> cholesky_solve(np.eye(2), np.array([1.0, 2.0])).tolist()
        [1.0, 2.0]
        >>> cholesky_solve(np.array([[4.0, 0.0], [0.0, 9.0]]), np.array([8.0, 27.0])).tolist()
        [2.0, 3.0]
    """
    return _factored_solver(cov)(rhs)


def _factored_solver(cov: Matrix) -> Callable[[Vector | Matrix], Vector | Matrix]:
    """Factorise *cov* once and return a function solving ``cov @ x = rhs``.

    The returned solver follows :func:`cholesky_solve` -- Cholesky when *cov* is
    positive-definite, LU otherwise -- but pays for the factorisation a single
    time, so repeated solves against a fixed matrix cost ``O(n**2)`` each with
    SciPy installed. Without SciPy each call is still an LU solve. A matrix that
    is not positive-definite falls back to LU at call time, so a singular *cov*
    raises :class:`numpy.linalg.LinAlgError` from the solver, not from here.

    Args:
        cov: A covariance matrix of shape (n, n).

    Returns:
        A function mapping a right-hand side of shape (n,) or (n, k) to the
        solution of the same shape.
    """
    if _HAVE_SCIPY and cov.shape[0]:  # older SciPy's cho_solve rejects a 0 x 0 factor
        cov = np.asarray(cov, dtype=np.float64)
        if not np.isfinite(cov).all():
            # scipy.linalg.cho_factor's own check, kept so a non-finite matrix still fails loudly.
            msg = "array must not contain infs or NaNs"
            raise ValueError(msg)
        factor, info = _dpotrf(cov, lower=False, clean=False)
        if info == 0:
            # The rhs is not scanned, so NaNs in it propagate.
            return lambda rhs: cast("Vector | Matrix", _dpotrs(factor, rhs, lower=False)[0])
    else:
        with contextlib.suppress(np.linalg.LinAlgError):
            _cholesky(cov)  # raises LinAlgError unless cov is positive-definite
    return lambda rhs: np.asarray(np.linalg.solve(cov, rhs), dtype=np.float64)
