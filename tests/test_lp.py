"""The HiGHS front end ``cvxcla._lp.linprog`` agrees with ``scipy.optimize.linprog``."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import linprog as scipy_linprog

from cvxcla._lp import linprog

BOUNDS = {
    "box": lambda n: [(0.0, 1.0)] * n,
    "signed box": lambda n: [(-1.0, 1.0)] * n,
    "one pair": lambda n: (0.0, None),
    "free": lambda n: [(None, None)] * n,
    "fixed": lambda n: [(0.0, 1.0)] * (n - 1) + [(0.1, 0.1)],
}


@pytest.mark.parametrize("kind", BOUNDS)
@pytest.mark.parametrize("seed", range(20))
def test_agrees_with_scipy(kind, seed):
    """Status, optimal value and every marginal match scipy's HiGHS interface."""
    rng = np.random.default_rng(seed)
    n, k, m = 8, 2, 1
    c = rng.standard_normal(n)
    a_ub, b_ub = rng.standard_normal((k, n)), rng.random(k)
    a_eq = np.vstack([np.ones(n), rng.standard_normal((m, n))])
    b_eq = a_eq @ np.full(n, 1.0 / n)
    bounds = BOUNDS[kind](n)
    ours = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds)
    ref = scipy_linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
    assert ours.status == ref.status
    assert ours.success == ref.success
    if ref.success:
        np.testing.assert_allclose(ours.fun, ref.fun, atol=1e-9)
        for part in ("lower", "upper", "ineqlin", "eqlin"):
            np.testing.assert_allclose(
                getattr(ours, part).marginals, getattr(ref, part).marginals, atol=1e-9, err_msg=part
            )


def test_infeasible():
    """Contradictory rows report status 2."""
    res = linprog(np.ones(2), A_eq=np.ones((1, 2)), b_eq=np.array([3.0]), bounds=(0.0, 1.0))
    assert res.status == 2
    assert not res.success
    assert "infeasible" in res.message
    assert np.isnan(res.fun)
    assert np.isnan(res.x).all()


def test_unbounded():
    """A cost that falls without limit reports status 3."""
    res = linprog(-np.ones(2), bounds=(0.0, None))
    assert res.status == 3
    assert "unbounded" in res.message


def test_default_bounds_are_nonnegative():
    """Without ``bounds`` the variables are nonnegative, as in scipy."""
    res = linprog(np.array([1.0, 2.0]), A_eq=np.ones((1, 2)), b_eq=np.ones(1))
    np.testing.assert_allclose(res.x, [1.0, 0.0])
    assert res.ineqlin.marginals.shape == (0,)


def _margin_lp(seed: int) -> dict:
    """A small max-margin LP in the shape the certificate solves."""
    rng = np.random.default_rng(seed)
    q, k = 3, 12
    return {
        "c": np.r_[np.zeros(q), -1.0],
        "A_ub": np.hstack([rng.standard_normal((k, q)), np.ones((k, 1))]),
        "b_ub": rng.standard_normal(k),
        "bounds": [(None, None)] * q + [(None, 1.0)],
    }


def test_the_reused_solver_keeps_nothing_between_solves():
    """A solve after another problem gives the same bits as the first: no model or basis leaks."""
    first = linprog(**_margin_lp(0))
    linprog(**_margin_lp(1))
    linprog(c=[1.0, 1.0], A_eq=[[1.0, 1.0]], b_eq=[1.0])
    again = linprog(**_margin_lp(0))
    assert again.status == first.status == 0
    assert np.array_equal(again.x, first.x)
    assert np.array_equal(again.ineqlin.marginals, first.ineqlin.marginals)


def test_every_thread_has_its_own_solver():
    """The solver is per thread, so concurrent solves never share one."""
    import threading

    from cvxcla import _lp

    mine = _lp._solver()
    theirs = []
    thread = threading.Thread(target=lambda: theirs.append(_lp._solver()))
    thread.start()
    thread.join()
    assert theirs[0] is not mine
    assert _lp._solver() is mine


def test_a_tighter_feasibility_tolerance_is_honoured():
    """At 1e-10, HiGHS's tightest tolerance, the solution violates no row by more than that."""
    rng = np.random.default_rng(5)
    a = np.hstack([rng.standard_normal((15, 2)), np.ones((15, 1))])
    b = 1e-6 * rng.standard_normal(15)  # data far below the default tolerance of 1e-7
    problem = {"c": [0.0, 0.0, -1.0], "A_ub": a, "b_ub": b, "bounds": [(None, None)] * 2 + [(None, 1.0)]}
    tight = linprog(**problem, feasibility_tolerance=1e-10)
    assert tight.status == 0
    assert np.max(a @ tight.x - b) <= 1e-10
    # The solver is reused across solves: the next one is back at HiGHS's default.
    assert linprog(**problem).status == 0
    from cvxcla import _lp

    for option in ("primal_feasibility_tolerance", "dual_feasibility_tolerance"):
        assert _lp._solver().getOptionValue(option)[1] == _lp.FEASIBILITY_TOLERANCE
