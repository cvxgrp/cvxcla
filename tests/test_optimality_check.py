"""Every trace ends with a KKT check, and a frontier that fails it is refused.

Round-off can lead the walk off its path without any per-step check noticing: the turning
points stay feasible, but the segments between them are not optimal. The problem below is
one of the smallest such cases a sweep over 1800 degenerate problems found; without the check
the CLA returned its frontier silently. Most wrong frontiers in that sweep hinge on round-off
and trace correctly under another BLAS, so the mechanism is also tested on a correct frontier
moved off its path by hand. The check certifies the midpoint of every
segment (:func:`cvxcla.certificate.check_optimal`) and raises
:class:`cvxcla.OptimalityError` above :data:`cvxcla.certificate.OPTIMALITY_THRESHOLD`.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from cvxcla import CLA, NumericalError, OptimalityError
from cvxcla.certificate import OPTIMALITY_THRESHOLD, PASS_THRESHOLD, certify, check_optimal, trace_points
from cvxcla.cla import _InternalCLA


def _coinciding_caps(seed: int = 34) -> dict[str, Any]:
    """Sector caps at (a fraction of) the sum of the sector's upper bounds, with tied returns."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(8, 30))
    k = int(rng.integers(2, 4))
    loadings = rng.standard_normal((n, 2))
    covariance = loadings @ loadings.T + np.diag(rng.uniform(0.1, 1, n))
    mean = np.round(rng.standard_normal(n), int(rng.integers(0, 2)))
    upper = np.full(n, rng.uniform(1.5, 3.0) / n)
    sectors = np.array_split(rng.permutation(n), k)
    g, h = np.zeros((k, n)), np.zeros(k)
    for j, sector in enumerate(sectors):
        g[j, sector] = 1.0
        h[j] = upper[sector].sum() * rng.choice([1.0, 0.5, 0.75])
    return {
        "mean": mean,
        "covariance": covariance,
        "lower_bounds": np.zeros(n),
        "upper_bounds": upper,
        "a": np.ones((1, n)),
        "b": np.ones(1),
        "g": g,
        "h": h,
    }


def test_a_frontier_off_its_path_is_refused() -> None:
    """The trace raises instead of returning a frontier that is not optimal."""
    with pytest.raises(OptimalityError, match="not optimal"):
        CLA(**_coinciding_caps())


def test_the_refused_frontier_really_is_wrong() -> None:
    """Without the check the same trace completes, and the full certificate fails it by far."""
    unchecked = _InternalCLA(**_coinciding_caps())
    assert certify(unchecked).worst > 1e-2
    assert not check_optimal(unchecked).holds(OPTIMALITY_THRESHOLD)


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
    assert check_optimal(cla).points == segments + 2  # plus the vertex at 2 and 4 times the first lambda
    assert len(trace_points(cla)) == 3 * segments + 2  # certify keeps all three interior points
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
