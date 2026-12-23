"""The linear algebra behind the covariance operators, vendored from cvx-linalg 1.1.4.

These modules are copied from ``cvx-linalg`` release 1.1.4
(https://github.com/Jebel-Quant/linalg, tag ``v1.1.4``, MIT license, archived on
Zenodo), keeping its layout so that the relative imports between them still hold:
``core/types.py``, ``core/exceptions.py``, ``decomposition/cholesky.py``, the
operators ``base.py``, ``dense.py``, ``factor.py`` and ``gram.py``, and the KKT
helpers ``bordered.py`` and ``projection.py``. The ``__init__`` files are new, and the
docstring examples import from, and their tracebacks name, this package instead of
``cvx.linalg``. Names that ``cvxcla`` does not use were removed; the code that remains
is unchanged.

``cvxcla`` uses the operator protocol :class:`SymmetricOperator`, its four backends,
the bordered KKT solve and the affine projection; nothing else of ``cvx-linalg`` is
copied. The copy is a one-time fork: it is maintained here and no longer tracks the
upstream package.
"""

from .core.exceptions import DimensionMismatchError, NonSquareMatrixError, NotAMatrixError
from .core.types import Matrix, Vector
from .kkt.bordered import bordered_solve
from .kkt.projection import AffineProjection
from .operators import DenseOperator, FactorOperator, GramOperator, IncrementalDenseOperator, SymmetricOperator

__all__ = [
    "AffineProjection",
    "DenseOperator",
    "DimensionMismatchError",
    "FactorOperator",
    "GramOperator",
    "IncrementalDenseOperator",
    "Matrix",
    "NonSquareMatrixError",
    "NotAMatrixError",
    "SymmetricOperator",
    "Vector",
    "bordered_solve",
]
