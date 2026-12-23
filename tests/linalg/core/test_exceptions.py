"""Tests for the exception types of cvxcla._linalg (vendored from cvx-linalg 1.1.4)."""

from __future__ import annotations

from cvxcla._linalg.core.exceptions import (
    DimensionMismatchError,
    NonSquareMatrixError,
    NotAMatrixError,
)


def test_exception_hierarchy() -> None:
    """Test that linalg exceptions subclass the matching builtin."""
    assert issubclass(NonSquareMatrixError, ValueError)
    assert issubclass(DimensionMismatchError, ValueError)
    assert issubclass(NotAMatrixError, TypeError)


def test_not_a_matrix_error_function_name() -> None:
    """Test that NotAMatrixError includes the rejecting function's name."""
    assert "qr()" in str(NotAMatrixError(3, func="qr"))
    assert "eigvals()" in str(NotAMatrixError(3))


def test_non_square_matrix_error_attributes() -> None:
    """Test that NonSquareMatrixError stores the offending dimensions."""
    exc = NonSquareMatrixError(3, 2)
    assert exc.rows == 3
    assert exc.cols == 2
    assert "3" in str(exc)
    assert "2" in str(exc)


def test_dimension_mismatch_error_attributes() -> None:
    """Test that DimensionMismatchError stores the offending sizes."""
    exc = DimensionMismatchError(5, 3)
    assert exc.vector_size == 5
    assert exc.matrix_size == 3
    assert "5" in str(exc)
    assert "3" in str(exc)


# ---------------------------------------------------------------------------
# exact messages and attributes
# ---------------------------------------------------------------------------


def test_not_a_matrix_error_attributes_and_message() -> None:
    """NotAMatrixError carries the exact message and its attributes."""
    err = NotAMatrixError(3, func="qr")
    assert str(err) == "qr() expected a 2-D matrix, got 3-D input."
    assert err.ndim == 3
    assert err.func == "qr"


def test_non_square_matrix_error_message() -> None:
    """NonSquareMatrixError reports rows and columns in order."""
    assert str(NonSquareMatrixError(2, 3)) == "Matrix must be square, got shape (2, 3)."


def test_dimension_mismatch_error_message() -> None:
    """DimensionMismatchError reports vector length then matrix dimension."""
    assert str(DimensionMismatchError(3, 4)) == "Vector length 3 does not match matrix dimension 4."
