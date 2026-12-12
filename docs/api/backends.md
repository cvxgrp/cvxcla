# Covariance backends

`CLA` reaches the covariance only through the `QuadraticForm` protocol, so a
structured covariance never has to be formed as a dense matrix. A plain `numpy`
array is wrapped in `DenseCovariance` automatically. See
[Factor backend](../factor.md) and [Custom backends](../custom-backend.md).

The public names are short aliases of the objects documented below:

| Import from `cvxcla` | Documented as | What it is |
| --- | --- | --- |
| `QuadraticForm` | `SymmetricOperator` | The abstract class every backend implements |
| `CovarianceOperator` | `SymmetricOperator` | The same class, named for the portfolio setting |
| `DenseCovariance` | `dense_covariance` | A dense covariance matrix |
| `IncrementalDenseCovariance` | `incremental_dense_covariance` | A dense matrix that keeps the free-block inverse up to date as the free set changes |
| `FactorCovariance` | `factor_covariance` | A diagonal-plus-low-rank factor model |
| `GramCovariance` | `gram_covariance` | The sample covariance of a returns matrix, never formed as `n x n` |

## The protocol

::: cvxcla._linalg.operators.base.SymmetricOperator

## Bundled backends

::: cvxcla.operators.builders.dense_covariance

::: cvxcla.operators.builders.incremental_dense_covariance

::: cvxcla.operators.builders.factor_covariance

::: cvxcla.operators.builders.gram_covariance
