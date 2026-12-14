# Errors

Every exception `cvxcla` raises on purpose derives from `CLAError`. Inputs of the
wrong shape or type raise the built-in `ValueError` or `TypeError`, naming the
argument.

::: cvxcla.CLAError

::: cvxcla.InfeasibleProblemError

::: cvxcla.DegenerateProblemError

::: cvxcla.NumericalError

::: cvxcla.CycleError

::: cvxcla.FeasibilityError

::: cvxcla.ProjectionError

::: cvxcla.OptimalityError
