# Efficient frontier

`CLA` traces the whole efficient frontier of a mean-variance problem with box
bounds, linear equality and inequality rows, and an optional cap on gross
exposure. `CLA.problem(mean, covariance)` starts a `ProblemBuilder`, a fluent
alternative to the constructor.

::: cvxcla.CLA
    options:
      filters: ["!^_", "!^(begin|segment|event_matrix|step|finish|ends_trace|event_dimension|lambda_scale)$"]

::: cvxcla.ProblemBuilder
