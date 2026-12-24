"""Type aliases for the NumPy arrays used across the linalg subpackage."""

import numpy as np
import numpy.typing as npt

type Matrix = npt.NDArray[np.float64]
"""A 2-D float64 NumPy array."""

type Vector = npt.NDArray[np.float64]
"""A 1-D float64 NumPy array."""
