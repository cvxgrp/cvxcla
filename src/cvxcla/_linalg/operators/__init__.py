"""The symmetric-operator protocol and its four backends (vendored from cvx-linalg 1.1.4)."""

from .base import SymmetricOperator
from .dense import DenseOperator, IncrementalDenseOperator
from .factor import FactorOperator
from .gram import GramOperator

__all__ = ["DenseOperator", "FactorOperator", "GramOperator", "IncrementalDenseOperator", "SymmetricOperator"]
