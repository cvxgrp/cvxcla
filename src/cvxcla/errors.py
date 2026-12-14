"""Exceptions raised while tracing a frontier.

A trace can stop for three different reasons, and the remedy differs for each:

* :class:`InfeasibleProblemError` -- the constraints admit no portfolio at all
  (bounds that cross, a budget the box cannot reach, an inconsistent equality
  system, or a linear program that HiGHS proves infeasible). Fix the data.
* :class:`DegenerateProblemError` -- the problem is feasible but lies outside the
  domain the algorithm supports: a numerically singular free covariance block, or
  a maximum-return vertex whose free set cannot span its active constraints. A
  small ridge, a factor model, or a perturbation of the constraints usually helps.
* :class:`NumericalError` -- the trace broke down numerically: the event walk
  returned to a state it had already visited at the same ``lambda``
  (:class:`CycleError`), the iteration cap was hit, the feasibility projection did
  not converge (:class:`ProjectionError`), a turning point failed its constraint
  validation (:class:`FeasibilityError`), or the finished frontier failed its KKT
  check (:class:`OptimalityError`).

Every class derives from :class:`CLAError`, and also from the builtin exception the
package raised before these classes existed (``ValueError`` for the first two,
``RuntimeError`` for numerical failures, both for :class:`FeasibilityError`), so
code that catches the builtins keeps working. Malformed input (wrong shapes, a
non-symmetric covariance, a builder used out of order) still raises a plain
``ValueError``: those are programming errors, not properties of the problem.
"""

from __future__ import annotations

__all__ = [
    "CLAError",
    "CycleError",
    "DegenerateProblemError",
    "FeasibilityError",
    "InfeasibleProblemError",
    "NumericalError",
    "OptimalityError",
    "ProjectionError",
]


class CLAError(Exception):
    """Base class for every error the tracer raises about the problem or its numerics."""


class InfeasibleProblemError(CLAError, ValueError):
    """The constraints admit no portfolio."""


class DegenerateProblemError(CLAError, ValueError):
    """The problem is feasible but outside the domain the algorithm supports."""


class NumericalError(CLAError, RuntimeError):
    """The trace broke down numerically."""


class CycleError(NumericalError):
    """The event walk returned to a state it had already visited at the same ``lambda``.

    In exact arithmetic the walk never returns to a state; in floating point it can, when
    round-off orders events that are tied, or nearly so, inconsistently, or loses an event.
    The trace stops at the first repeat rather than looping until the iteration cap. The
    remedy is the one for any degenerate problem: a small ridge on the covariance, or a
    tiny perturbation of the returns or of the constraints.
    """


class FeasibilityError(NumericalError, ValueError):
    """A turning point violated a constraint beyond tolerance after projection.

    Also a ``ValueError``, which is what this check raised before the hierarchy.
    """


class ProjectionError(NumericalError):
    """The feasibility projection of a turning point did not converge.

    The candidate lay outside its box by more than round-off, or the box and the
    active constraints barely intersect, so clipping and re-projecting onto
    ``{w : C w = d}`` did not reach a feasible point. This signals a numerical
    failure, not an infeasible problem; the remedy is usually a better-conditioned
    covariance (a small ridge, or a factor model).
    """


class OptimalityError(NumericalError):
    """The traced frontier is not optimal: it failed the KKT check every trace ends with.

    Each trace is checked at the midpoint of every segment (see
    :func:`cvxcla.certificate.check_optimal`). A frontier that fails was led off its path by
    round-off, typically on a near-singular covariance or near-duplicate assets, and is
    refused rather than returned. The remedy is the one for any degenerate problem: a small
    ridge on the covariance, or a tiny perturbation of the returns or of the constraints.
    """
