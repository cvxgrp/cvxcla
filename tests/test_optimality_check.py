"""Every trace ends with a KKT check, and a frontier that fails it is refused.

Round-off can lead the walk off its path without any per-step check noticing: the turning
points stay feasible, but the segments between them are not optimal. A sweep over 1800
degenerate problems found such frontiers, which the CLA returned silently. They have since
been fixed (#1052; sector-cap seed 34 is now in ``tests/test_held_start.py``), and most of
them hinged on round-off that another BLAS does not share, so the mechanism is tested on a
correct frontier moved off its path by hand. The check certifies the midpoint of every
segment (:func:`cvxcla.certificate.check_optimal`) and raises
:class:`cvxcla.OptimalityError` above :data:`cvxcla.certificate.OPTIMALITY_THRESHOLD`.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from cvxcla import CLA, NumericalError, OptimalityError
from cvxcla.certificate import PASS_THRESHOLD, certify, check_optimal, trace_points
from cvxcla.cla import _InternalCLA


def test_optimality_error_is_a_numerical_error() -> None:
    """It joins the hierarchy, so code catching NumericalError or RuntimeError keeps working."""
    assert issubclass(OptimalityError, NumericalError)
    assert issubclass(OptimalityError, RuntimeError)


def _well_posed() -> dict[str, Any]:
    """A plain long-only problem with a well-conditioned covariance."""
    rng = np.random.default_rng(3)
    n = 15
    loadings = rng.standard_normal((n, 3))
    return {
        "mean": rng.standard_normal(n) * 0.1,
        "covariance": loadings @ loadings.T + np.diag(rng.uniform(0.5, 1.5, n)),
        "lower_bounds": np.zeros(n),
        "upper_bounds": np.full(n, 0.25),
        "a": np.ones((1, n)),
        "b": np.ones(1),
    }


def test_the_check_tests_one_midpoint_per_segment() -> None:
    """The check passes a correct frontier on a third of the certificate's interior points."""
    cla = CLA(**_well_posed())
    segments = sum(
        1
        for hi, lo in zip(cla.turning_points, cla.turning_points[1:], strict=False)
        if np.isfinite(hi.lamb) and hi.lamb > lo.lamb
    )
    assert check_optimal(cla).points == segments + 2  # plus the start at 1 and 4 times the first lambda
    assert len(trace_points(cla)) == 3 * segments + 3  # certify keeps all three interior points, and 2 times too
    assert check_optimal(cla).holds(PASS_THRESHOLD)
    assert certify(cla).holds(PASS_THRESHOLD)


def test_a_turning_point_moved_off_the_path_is_refused() -> None:
    """A correct frontier with one turning point replaced by another feasible portfolio fails the check."""
    cla = _InternalCLA(**_well_posed())
    tps = cla.turning_points
    assert len(tps) > 4
    k = len(tps) // 2
    off = 0.5 * (tps[k].weights + tps[0].weights)  # feasible (a convex combination), but not optimal at tps[k].lamb
    tps[k] = replace(tps[k], weights=off)
    with pytest.raises(OptimalityError, match="not optimal"):
        CLA._check_optimal(cla)
