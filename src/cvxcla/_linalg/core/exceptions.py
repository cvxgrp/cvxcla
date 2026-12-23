"""Domain-specific exceptions for the vendored linear algebra."""

from __future__ import annotations


class NotAMatrixError(TypeError):
    """Raised when a 2-D matrix is required but the input has a different number of dimensions.

    Args:
        ndim: Actual number of dimensions of the offending array.
        func: Name of the function that rejected the input.

    Examples:
        >>> raise NotAMatrixError(3)
        Traceback (most recent call last):
            ...
        cvxcla._linalg.core.exceptions.NotAMatrixError: eigvals() expected a 2-D matrix, got 3-D input.
        >>> raise NotAMatrixError(3, func="qr")
        Traceback (most recent call last):
            ...
        cvxcla._linalg.core.exceptions.NotAMatrixError: qr() expected a 2-D matrix, got 3-D input.
    """

    def __init__(self, ndim: int, func: str = "eigvals") -> None:
        """Initialize with the actual number of dimensions and the rejecting function."""
        super().__init__(f"{func}() expected a 2-D matrix, got {ndim}-D input.")
        self.ndim = ndim
        self.func = func


class NonSquareMatrixError(ValueError):
    """Raised when a square matrix is required but the input is not square.

    Args:
        rows: Number of rows in the offending matrix.
        cols: Number of columns in the offending matrix.

    Examples:
        >>> raise NonSquareMatrixError(3, 2)
        Traceback (most recent call last):
            ...
        cvxcla._linalg.core.exceptions.NonSquareMatrixError: Matrix must be square, got shape (3, 2).
    """

    def __init__(self, rows: int, cols: int) -> None:
        """Initialize with the offending matrix shape."""
        super().__init__(f"Matrix must be square, got shape ({rows}, {cols}).")
        self.rows = rows
        self.cols = cols


class DimensionMismatchError(ValueError):
    """Raised when vector and matrix dimensions are incompatible.

    Args:
        vector_size: Length of the offending vector.
        matrix_size: Expected dimension inferred from the matrix.

    Examples:
        >>> raise DimensionMismatchError(3, 2)
        Traceback (most recent call last):
            ...
        cvxcla._linalg.core.exceptions.DimensionMismatchError: Vector length 3 does not match matrix dimension 2.
    """

    def __init__(self, vector_size: int, matrix_size: int) -> None:
        """Initialize with the offending vector and matrix sizes."""
        super().__init__(f"Vector length {vector_size} does not match matrix dimension {matrix_size}.")
        self.vector_size = vector_size
        self.matrix_size = matrix_size
