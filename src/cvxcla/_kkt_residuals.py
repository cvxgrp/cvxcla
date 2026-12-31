"""The results of the KKT check in :mod:`cvxcla._optimality`.

:class:`PointResiduals` holds the residuals at one point and :class:`KKTResiduals` the
largest over a trace. This module imports nothing from the package.
"""

from __future__ import annotations

from dataclasses import dataclass

PASS_THRESHOLD = 1e-8  # pragma: no mutate
"""The default largest residual below which :meth:`KKTResiduals.holds` passes."""


@dataclass(frozen=True)
class PointResiduals:
    """The KKT residuals at one point ``(lambda, w)``.

    Attributes:
        primal: Largest violation of a bound, equality or inequality (absolute).
        stationarity: Largest entry of the Lagrangian gradient on the free coordinates.
        dual: Largest sign violation of a bound or inequality multiplier.
        complementarity: Largest product of a multiplier and its slack.
        vertex: Whether the free coordinates leave the multipliers undetermined; there a
            linear program picks the sign-feasible multipliers, if any exist.

    The last three residuals are relative to ``max(1, |Sigma w|, |q|, lambda |mu|)``
    (maximum norms).
    """

    primal: float
    stationarity: float
    dual: float
    complementarity: float
    vertex: bool

    @property
    def worst(self) -> float:
        """The largest of the four residuals."""
        return max(self.primal, self.stationarity, self.dual, self.complementarity)


@dataclass(frozen=True)
class KKTResiduals:
    """The largest residual of each KKT condition over the points tested on one trace.

    Attributes:
        points: Number of points tested.
        vertices: Number of those whose free coordinates leave the multipliers
            undetermined (see :class:`PointResiduals`).
        primal: Largest primal infeasibility (absolute).
        stationarity: Largest stationarity residual (relative).
        dual: Largest dual infeasibility (relative).
        complementarity: Largest complementarity residual (relative).
    """

    points: int = 0
    vertices: int = 0
    primal: float = 0.0
    stationarity: float = 0.0
    dual: float = 0.0
    complementarity: float = 0.0

    @property
    def worst(self) -> float:
        """The largest of the four residuals."""
        return max(self.primal, self.stationarity, self.dual, self.complementarity)

    def holds(self, threshold: float = PASS_THRESHOLD) -> bool:
        """Whether every residual is below ``threshold`` and at least one point was tested."""
        return self.points > 0 and self.worst < threshold

    def including(self, point: PointResiduals) -> KKTResiduals:
        """Return these residuals with one more point folded in."""
        return KKTResiduals(
            points=self.points + 1,
            vertices=self.vertices + int(point.vertex),
            primal=max(self.primal, point.primal),
            stationarity=max(self.stationarity, point.stationarity),
            dual=max(self.dual, point.dual),
            complementarity=max(self.complementarity, point.complementarity),
        )
