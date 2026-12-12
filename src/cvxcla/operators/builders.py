"""Builders that assemble vendored cvx-linalg symmetric operators from CLA / LASSO inputs.

These replace the former operator *classes*. The numerics -- matrix-vector and
block products, free-block solves (Cholesky, Woodbury, maintained inverse), and
the reciprocal-condition check -- now live in :mod:`cvxcla._linalg`. Here we only
build the right operator from the domain inputs: a covariance matrix, a
returns / data matrix, or a factor model. The backward-compatible names
``DenseCovariance`` / ``IncrementalDenseCovariance`` / ``GramCovariance`` /
``FactorCovariance`` are kept as aliases of these builders.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .._linalg import DenseOperator, FactorOperator, GramOperator, IncrementalDenseOperator


def _symmetric_matrix(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return *matrix* as a float array after checking it is square and symmetric.

    Raises:
        ValueError: If *matrix* is not square, not finite, or not symmetric to tolerance.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        msg = f"Covariance must be a square matrix, got shape {matrix.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(matrix)):
        msg = "Covariance must be finite (no NaN or infinite entries)"
        raise ValueError(msg)
    if not np.allclose(matrix, matrix.T):
        msg = "Covariance must be symmetric"
        raise ValueError(msg)
    return matrix


def dense_covariance(matrix: NDArray[np.float64]) -> DenseOperator:
    """Build a :class:`~cvxcla._linalg.DenseOperator` from an explicit symmetric covariance.

    Args:
        matrix: A symmetric ``(n, n)`` covariance matrix.

    Returns:
        A dense symmetric operator wrapping *matrix*.

    Examples:
        >>> import numpy as np
        >>> from cvxcla import DenseCovariance
        >>> sigma = np.array([[4.0, 1.0], [1.0, 9.0]])
        >>> op = DenseCovariance(sigma)
        >>> op.n
        2
        >>> op.matvec(np.array([1.0, 0.0]))
        array([4., 1.])

        A non-square or non-symmetric input is rejected rather than silently
        symmetrised, so a transposed or half-filled matrix fails at construction
        instead of producing a wrong frontier:

        >>> DenseCovariance(np.array([[1.0, 2.0], [0.0, 1.0]]))
        Traceback (most recent call last):
            ...
        ValueError: Covariance must be symmetric
    """
    return DenseOperator(_symmetric_matrix(matrix))


def incremental_dense_covariance(matrix: NDArray[np.float64]) -> IncrementalDenseOperator:
    """Build an :class:`~cvxcla._linalg.IncrementalDenseOperator` (maintained free-block inverse).

    A drop-in alternative to :func:`dense_covariance` for a loop that changes its
    free set one index at a time; see the operator's own caveats on numerics.

    Args:
        matrix: A symmetric ``(n, n)`` covariance matrix.

    Returns:
        A dense symmetric operator that maintains the free-block inverse.

    Examples:
        >>> import numpy as np
        >>> from cvxcla import CLA, DenseCovariance, IncrementalDenseCovariance
        >>> sigma = np.array([[4.0, 1.0], [1.0, 9.0]])
        >>> x = np.array([1.0, 2.0])
        >>> incremental = IncrementalDenseCovariance(sigma)
        >>> bool(np.allclose(incremental.matvec(x), DenseCovariance(sigma).matvec(x)))
        True

        It is a drop-in swap: the two agree on the same problem, and only the
        cost profile of the free-block solves differs.

        >>> cla = CLA.problem(np.array([0.1, 0.2]), incremental).long_only().budget().trace()
        >>> len(cla) > 0
        True
    """
    return IncrementalDenseOperator(_symmetric_matrix(matrix))


def gram_covariance(returns: NDArray[np.float64], ridge: float = 0.0) -> GramOperator:
    """Build a :class:`~cvxcla._linalg.GramOperator` for the sample covariance of *returns*.

    The sample covariance ``X_c.T X_c / (T - 1)`` (``X_c`` the column-centered
    ``(T, n)`` data) is realised by absorbing the scale into the factor:
    ``M = sqrt(1 / (T - 1)) * X_c``, so the operator represents
    ``M.T M + ridge * I`` and never forms the ``n x n`` covariance.

    Args:
        returns: The ``(T, n)`` matrix of observations (``T >= 2``).
        ridge: A non-negative diagonal loading added to the covariance.

    Returns:
        A matrix-free Gram operator for the (ridged) sample covariance.

    Raises:
        ValueError: If *returns* is not a ``(T, n)`` matrix with ``T >= 2``.

    Examples:
        >>> import numpy as np
        >>> from cvxcla import GramCovariance
        >>> returns = np.array([[1.0, 2.0], [3.0, 5.0], [5.0, 4.0]])
        >>> op = GramCovariance(returns)

        The operator represents exactly the sample covariance ``np.cov`` would
        form -- without ever building the ``(n, n)`` matrix:

        >>> sample = np.cov(returns, rowvar=False)
        >>> bool(np.allclose(op.matvec(np.array([1.0, 2.0])), sample @ np.array([1.0, 2.0])))
        True
        >>> bool(np.allclose(op.diag, sample.diagonal()))
        True

        ``ridge`` adds a diagonal loading, which is how a short sample (fewer
        observations than assets) is made positive definite:

        >>> float(np.round(GramCovariance(returns, ridge=0.5).diag[0] - op.diag[0], 12))
        0.5

        A single observation cannot define a covariance and is refused:

        >>> GramCovariance(np.array([[1.0, 2.0]]))
        Traceback (most recent call last):
            ...
        ValueError: returns must be a (T, n) matrix with T >= 2 observations, got shape (1, 2)
    """
    returns = np.asarray(returns, dtype=np.float64)
    if returns.ndim != 2 or returns.shape[0] < 2:
        msg = f"returns must be a (T, n) matrix with T >= 2 observations, got shape {returns.shape}"
        raise ValueError(msg)
    t = returns.shape[0]
    centered = returns - returns.mean(axis=0, keepdims=True)
    factor = centered / np.sqrt(t - 1.0)
    return GramOperator(factor, ridge=ridge)


def factor_covariance(
    d: NDArray[np.float64],
    u: NDArray[np.float64],
    delta: NDArray[np.float64],
) -> FactorOperator:
    """Build a :class:`~cvxcla._linalg.FactorOperator` for ``Sigma = diag(d) + U Delta U.T``.

    ``Delta`` is folded into the loadings before the operator is built: with
    ``Delta = V Lambda V.T`` the operator stores ``U' = U V_+ Lambda_+^{1/2}`` (the
    directions of positive variance) and an identity inner matrix, which is the same
    ``Sigma``. The Woodbury solve then never inverts ``Delta``, so a singular factor
    covariance -- a factor with zero variance, or more factors than the covariance
    spans -- is admissible, and an ill-conditioned one costs no accuracy. ``d > 0``
    is required (and checked by the operator): it makes every principal block of
    ``Sigma`` positive definite, which is what lets the Woodbury capacitance matrix
    ``I + U_F'.T D_F^{-1} U_F'`` be factorised by Cholesky and ``rcond_free`` be
    bounded from ``min(d_F)``.

    Args:
        d: Positive idiosyncratic variances of shape ``(n,)``.
        u: Factor loadings of shape ``(n, k)``.
        delta: Factor covariance, either ``(k,)`` non-negative variances (a diagonal
            ``Delta``) or a symmetric positive-semidefinite ``(k, k)`` matrix.

    Returns:
        A diagonal-plus-low-rank operator with Woodbury free-block solves, whose
        rank ``k`` is the number of positive-variance factor directions (at least 1).

    Raises:
        ValueError: If *delta* is neither a ``(k,)`` vector nor a ``(k, k)``
            matrix, is not symmetric, or has a negative eigenvalue. A signed
            low-rank term can still give a positive-definite ``Sigma``, but then
            the capacitance matrix is indefinite and positive definiteness of
            ``Sigma`` would need a separate check; pass such a covariance as a
            dense matrix.

    Examples:
        >>> import numpy as np
        >>> from cvxcla import FactorCovariance
        >>> d = np.array([0.5, 0.5, 0.5])
        >>> u = np.array([[1.0], [1.0], [-1.0]])
        >>> delta = np.array([2.0])
        >>> op = FactorCovariance(d=d, u=u, delta=delta)
        >>> op.n, op.k
        (3, 1)

        The operator matches its dense materialisation while storing only
        ``d`` and ``u`` -- the point of the diagonal-plus-low-rank form:

        >>> dense = np.diag(d) + u @ np.diag(delta) @ u.T
        >>> x = np.array([1.0, 0.0, 0.0])
        >>> bool(np.allclose(op.matvec(x), dense @ x))
        True

        ``delta`` may equally be a full ``(k, k)`` factor covariance:

        >>> bool(np.allclose(FactorCovariance(d=d, u=u, delta=np.diag(delta)).matvec(x), dense @ x))
        True

        A singular factor covariance is folded away: two perfectly correlated
        factors are one factor.

        >>> two = np.column_stack([u, 2 * u])
        >>> op2 = FactorCovariance(d=d, u=two, delta=np.ones((2, 2)))
        >>> op2.k
        1
        >>> bool(np.allclose(op2.matvec(x), (np.diag(d) + two @ np.ones((2, 2)) @ two.T) @ x))
        True

        Anything else is refused, as is a factor covariance with a negative
        eigenvalue:

        >>> FactorCovariance(d=d, u=u, delta=np.zeros((1, 1, 1)))
        Traceback (most recent call last):
            ...
        ValueError: delta must be a (k,) vector or (k, k) matrix, got ndim 3
        >>> FactorCovariance(d=d, u=u, delta=np.array([-1.0]))
        Traceback (most recent call last):
            ...
        ValueError: delta must be positive semidefinite (smallest eigenvalue -1); pass such a Sigma densely
    """
    d = np.asarray(d, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    delta = np.asarray(delta, dtype=np.float64)
    if delta.ndim == 1:
        inner = np.diag(delta)
    elif delta.ndim == 2:
        inner = delta
    else:
        msg = f"delta must be a (k,) vector or (k, k) matrix, got ndim {delta.ndim}"
        raise ValueError(msg)
    if not np.allclose(inner, inner.T):
        msg = "delta must be symmetric"
        raise ValueError(msg)
    variances, directions = np.linalg.eigh(inner) if inner.size else (np.ones(0), inner)
    # Eigenvalues within round-off of zero are zero; below that, Delta is indefinite.
    floor = max(inner.shape[0], 1) * np.finfo(np.float64).eps * float(np.max(np.abs(variances), initial=0.0))
    smallest = float(variances[0]) if variances.size else 0.0
    if smallest < -floor:
        msg = f"delta must be positive semidefinite (smallest eigenvalue {smallest:.3g}); pass such a Sigma densely"
        raise ValueError(msg)
    keep = variances > floor
    folded = (u @ directions[:, keep]) * np.sqrt(variances[keep])
    if folded.shape[1] == 0:  # Delta = 0: Sigma = diag(d), kept as one zero factor
        folded = np.zeros((u.shape[0], 1))
    return FactorOperator(d, folded, np.eye(folded.shape[1]))


# Backward-compatible names: the operator *classes* are gone, but the familiar
# constructor-style names remain as builders returning vendored cvx-linalg operators.
DenseCovariance = dense_covariance
IncrementalDenseCovariance = incremental_dense_covariance
GramCovariance = gram_covariance
FactorCovariance = factor_covariance
