# LASSO path

`Lasso` traces the whole LASSO regularisation path, optionally under linear
constraints, with the same path tracer as `CLA`. `Lasso.problem(x, y)` starts a
`LassoBuilder`.

::: cvxcla.Lasso
    options:
      filters: ["!^_", "!^(begin|segment|event_matrix|step|finish|ends_trace|event_dimension|lambda_scale)$"]

::: cvxcla.LassoBuilder

::: cvxcla.lasso.Breakpoint
