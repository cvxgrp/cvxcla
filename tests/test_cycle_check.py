"""The cycle check: a state seen twice at one lambda stops the trace with CycleError."""

from __future__ import annotations

import numpy as np
import pytest

from cvxcla import CycleError, NumericalError
from cvxcla.pathtracer import _Visits


def _visits(tol: float = 1e-8) -> _Visits:
    """A record keyed by the state itself, started at the first vertex (lambda = inf)."""
    return _Visits(lambda state: state, tol, np.inf, "start")


def test_a_repeat_at_one_lambda_is_a_cycle() -> None:
    """The same state reached twice at the same lambda raises at once."""
    visits = _visits()
    visits.record(0.5, "a")
    visits.record(0.5, "b")
    with pytest.raises(CycleError, match=r"already visited at lambda=0\.5"):
        visits.record(0.5, "a")


def test_the_same_state_further_down_the_path_is_not() -> None:
    """A state seen again after lambda has moved on is a new record, not a cycle."""
    visits = _visits()
    visits.record(0.5, "a")
    visits.record(0.25, "a")


def test_near_zero_the_window_stays_relative() -> None:
    """Near lambda = 0, distinct lambdas are distinct, even ones the tie window would merge.

    The path reaches them by real steps, and a face it revisits there is no cycle.
    """
    visits = _visits()
    visits.record(1e-11, "a")
    visits.record(5e-12, "a")
    visits.record(0.0, "a")
    with pytest.raises(CycleError):
        visits.record(0.0, "a")


def test_within_round_off_of_lambda_is_the_same_lambda() -> None:
    """A step that moves lambda by round-off only is still at the same lambda."""
    visits = _visits()
    visits.record(0.5, "a")
    with pytest.raises(CycleError):
        visits.record(0.5 * (1 - 1e-13), "a")


def test_the_first_vertex_counts_and_nothing_is_kept_without_keys() -> None:
    """The start state is in the record; with no key the record is inert."""
    with pytest.raises(CycleError):
        _Visits(lambda state: state, 1e-8, 0.5, "start").record(0.5, "start")
    inert = _Visits(None, 1e-8, 0.5, "start")
    inert.record(0.5, "start")
    inert.record(0.5, "start")
    assert issubclass(CycleError, NumericalError)
