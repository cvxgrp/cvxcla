# API reference

Every public name of `cvxcla`, grouped by what it is for. Everything listed here
is importable from the top-level package (`from cvxcla import CLA`), except the
result types, which you get from a solved problem rather than build yourself.

| Page | Contents |
| --- | --- |
| [Efficient frontier](cla.md) | `CLA`, the solver, and `ProblemBuilder`, its fluent builder |
| [Results](results.md) | `Frontier`, `TurningPoint` and `FrontierPoint`, what a solved `CLA` returns |
| [LASSO path](lasso.md) | `Lasso`, `LassoBuilder` and the `Breakpoint` of a path |
| [Optimality certificate](certificate.md) | `certify` and `KKTResiduals` |
| [Covariance backends](backends.md) | `QuadraticForm` and the bundled backends |
| [Errors](errors.md) | The exceptions `cvxcla` raises |
| [Path tracer](pathtracer.md) | `ParametricProblem` and `trace`, the generic loop behind `CLA` and `Lasso` |
