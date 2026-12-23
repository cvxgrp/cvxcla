"""Tests for the Cholesky decomposition utility."""

from __future__ import annotations

import importlib

import numpy as np
import pytest

from cvxcla._linalg.decomposition.cholesky import cholesky_solve


def rand_cov(n: int, seed: int | None = None) -> np.ndarray:
    """A random positive semi-definite ``n x n`` matrix ``A^T A`` (``cvx.linalg.rand_cov``, not vendored)."""
    a = np.random.default_rng(seed).standard_normal((n, n))
    return a.T @ a


def test_cholesky_solve_identity() -> None:
    """Test that cholesky_solve correctly solves an identity system."""
    rhs = np.array([1.0, 2.0])
    result = cholesky_solve(np.eye(2), rhs)
    assert np.allclose(result, rhs)


def test_cholesky_solve_pd_matrix() -> None:
    """Test that cholesky_solve gives the correct solution for a positive-definite matrix."""
    matrix = np.array([[4.0, 0.0], [0.0, 9.0]])
    rhs = np.array([8.0, 27.0])
    result = cholesky_solve(matrix, rhs)
    assert np.allclose(result, np.array([2.0, 3.0]))


def test_cholesky_solve_random() -> None:
    """Test that cholesky_solve satisfies matrix @ x = rhs for a random PD matrix."""
    a = rand_cov(5)
    rhs = np.random.default_rng(0).standard_normal(5)
    x = cholesky_solve(a, rhs)
    assert np.allclose(a @ x, rhs)


def test_cholesky_solve_singular_raises() -> None:
    """Test that cholesky_solve raises LinAlgError for a singular matrix."""
    matrix = np.array([[1.0, 1.0], [1.0, 1.0]])
    rhs = np.array([1.0, 2.0])
    with pytest.raises(np.linalg.LinAlgError):
        cholesky_solve(matrix, rhs)


def test_cholesky_solve_matrix_rhs() -> None:
    """Test that cholesky_solve supports matrix right-hand sides."""
    a = rand_cov(4, seed=1)
    rhs = np.random.default_rng(1).standard_normal((4, 3))
    x = cholesky_solve(a, rhs)
    assert x.shape == (4, 3)
    np.testing.assert_allclose(a @ x, rhs, atol=1e-10)


def test_cholesky_solve_non_pd_falls_back_to_lu() -> None:
    """Test that cholesky_solve falls back to LU for an indefinite matrix."""
    matrix = np.array([[1.0, 0.0], [0.0, -1.0]])
    rhs = np.array([2.0, -3.0])
    np.testing.assert_allclose(cholesky_solve(matrix, rhs), np.array([2.0, 3.0]))


# The tests below patch ``_HAVE_SCIPY`` on purpose: SciPy is optional but installed for the
# tests, so its absence is simulated to run the NumPy-only path.
@pytest.mark.parametrize("have_scipy", [True, False])
def test_cholesky_solve_both_paths(monkeypatch: pytest.MonkeyPatch, have_scipy: bool) -> None:
    """The SciPy triangular path and the NumPy-only path solve the same PD system."""
    module = importlib.import_module("cvxcla._linalg.decomposition.cholesky")

    monkeypatch.setattr(module, "_HAVE_SCIPY", have_scipy)
    rng = np.random.default_rng(3)
    a = rng.standard_normal((6, 6))
    matrix = a @ a.T + 6 * np.eye(6)
    rhs = rng.standard_normal((6, 2))
    np.testing.assert_allclose(matrix @ module.cholesky_solve(matrix, rhs), rhs, atol=1e-10)


@pytest.mark.parametrize("have_scipy", [True, False])
def test_cholesky_solve_both_paths_fall_back_to_lu(monkeypatch: pytest.MonkeyPatch, have_scipy: bool) -> None:
    """Either path falls back to LU for an indefinite matrix."""
    module = importlib.import_module("cvxcla._linalg.decomposition.cholesky")

    monkeypatch.setattr(module, "_HAVE_SCIPY", have_scipy)
    matrix = np.array([[1.0, 0.0], [0.0, -1.0]])
    np.testing.assert_allclose(module.cholesky_solve(matrix, np.array([2.0, -3.0])), np.array([2.0, 3.0]))


@pytest.mark.parametrize("have_scipy", [True, False])
def test_cholesky_solve_propagates_nan_rhs(monkeypatch: pytest.MonkeyPatch, have_scipy: bool) -> None:
    """A NaN in the right-hand side yields NaNs rather than an error on either path."""
    module = importlib.import_module("cvxcla._linalg.decomposition.cholesky")

    monkeypatch.setattr(module, "_HAVE_SCIPY", have_scipy)
    matrix = np.array([[4.0, 2.0], [2.0, 5.0]])
    assert np.all(np.isnan(module.cholesky_solve(matrix, np.array([np.nan, 1.0]))))


def test_cholesky_solve_rejects_a_non_finite_matrix() -> None:
    """A NaN or inf in the matrix fails loudly on the SciPy path, as scipy.linalg.cho_factor did."""
    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError, match="infs or NaNs"):
            cholesky_solve(np.array([[4.0, bad], [bad, 5.0]]), np.ones(2))


def test_cholesky_solve_matches_cho_factor() -> None:
    """The direct LAPACK calls agree with scipy.linalg.cho_factor / cho_solve to rounding.

    Not bit for bit: cho_solve's internal path can change between SciPy releases
    (1.18 differs from 1.17 by ~1e-14 relative on this system), so equality is
    checked to a tolerance far below any real discrepancy.
    """
    from scipy.linalg import cho_factor, cho_solve

    rng = np.random.default_rng(7)
    a = rng.standard_normal((9, 9))
    matrix = a @ a.T + np.eye(9)
    rhs = rng.standard_normal((9, 3))
    np.testing.assert_allclose(cholesky_solve(matrix, rhs), cho_solve(cho_factor(matrix), rhs), rtol=1e-12, atol=0)
    np.testing.assert_allclose(
        cholesky_solve(matrix, rhs[:, 0]), cho_solve(cho_factor(matrix), rhs[:, 0]), rtol=1e-12, atol=0
    )


@pytest.mark.parametrize("have_scipy", [True, False])
@pytest.mark.parametrize("rhs_shape", [(0,), (0, 2)])
def test_cholesky_solve_empty_system(
    monkeypatch: pytest.MonkeyPatch, have_scipy: bool, rhs_shape: tuple[int, ...]
) -> None:
    """A 0 x 0 system returns an empty solution on either path (older SciPy's cho_solve rejects it)."""
    module = importlib.import_module("cvxcla._linalg.decomposition.cholesky")

    monkeypatch.setattr(module, "_HAVE_SCIPY", have_scipy)
    assert module.cholesky_solve(np.zeros((0, 0)), np.zeros(rhs_shape)).shape == rhs_shape
