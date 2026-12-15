"""Per-step cost of the turning-point loop, with a bit-for-bit check against a reference run.

Traces a fixed set of factor-model markets (``K = 10`` factors, budget plus box) and
reports the median trace time and the time per turning point. With ``--save`` the
turning points (weights and lambda) of every problem are stored; with ``--check`` they
are compared, bit for bit, against a stored run. A change meant to speed up the loop
without changing its arithmetic must pass ``--check`` against a run of ``main``::

    git stash; uv run python benchmarks/per_step.py --save ref.npz; git stash pop
    uv run python benchmarks/per_step.py --check ref.npz

The problems are those of issue #1065: long-only ``n = 20 ... 320``, sector caps
(``G w <= h`` on four sectors) and 130/30 (shorts to ``-0.3``, gross exposure ``1.6``).
"""

from __future__ import annotations

import argparse
import statistics
import time
from collections.abc import Callable

import numpy as np

from cvxcla import CLA

K = 10  # factors


def _market(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Expected returns and a dense factor-model covariance ``B F B^T + D``."""
    rng = np.random.default_rng(seed)
    loadings = rng.standard_normal((n, K))
    factor_var = np.diag(rng.uniform(0.01, 0.04, K))
    specific = rng.uniform(0.01, 0.09, n)
    sigma = loadings @ factor_var @ loadings.T + np.diag(specific)
    mean = rng.uniform(0.02, 0.15, n)
    return mean, sigma


def long_only(n: int) -> Callable[[], CLA]:
    """Fully invested, ``0 <= w <= 1``."""
    mean, sigma = _market(n, n)
    return lambda: CLA(
        mean=mean, covariance=sigma, lower_bounds=np.zeros(n), upper_bounds=np.ones(n), a=np.ones((1, n)), b=np.ones(1)
    )


def sector_caps(n: int) -> Callable[[], CLA]:
    """Long-only with each of four sectors capped at 30% of the book."""
    mean, sigma = _market(n, n + 1)
    sectors = np.arange(n) % 4
    g = np.stack([(sectors == s).astype(float) for s in range(4)])
    h = np.full(4, 0.3)
    return lambda: CLA(
        mean=mean,
        covariance=sigma,
        lower_bounds=np.zeros(n),
        upper_bounds=np.full(n, 0.2),
        a=np.ones((1, n)),
        b=np.ones(1),
        g=g,
        h=h,
    )


def long_short(n: int) -> Callable[[], CLA]:
    """130/30: ``-0.3 <= w <= 1``, fully invested, gross exposure at most ``1.6``."""
    mean, sigma = _market(n, n + 2)
    return lambda: CLA(
        mean=mean,
        covariance=sigma,
        lower_bounds=np.full(n, -0.3),
        upper_bounds=np.ones(n),
        a=np.ones((1, n)),
        b=np.ones(1),
        leverage=1.6,
    )


PROBLEMS: dict[str, Callable[[], CLA]] = {
    **{f"long-only n={n}": long_only(n) for n in (20, 40, 80, 160, 320)},
    **{f"sector caps n={n}": sector_caps(n) for n in (40, 160)},
    **{f"130/30 n={n}": long_short(n) for n in (40, 160)},
}


def _points(cla: CLA) -> tuple[np.ndarray, np.ndarray]:
    """The turning points as a ``(k, n)`` weight matrix and a length-``k`` lambda vector."""
    return np.array([tp.weights for tp in cla.turning_points]), np.array([tp.lamb for tp in cla.turning_points])


def main() -> None:
    """Time every problem; save or check its turning points."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeat", type=int, default=30, help="traces per problem (median is reported)")
    parser.add_argument("--save", help="store the turning points in this .npz file")
    parser.add_argument("--check", help="compare the turning points with this .npz file, bit for bit")
    args = parser.parse_args()

    reference = dict(np.load(args.check)) if args.check else {}
    stored: dict[str, np.ndarray] = {}
    mismatches = 0
    print(f"{'problem':<20} {'points':>6} {'trace':>10} {'per step':>10}  check")
    for name, build in PROBLEMS.items():
        cla = build()
        times = []
        for _ in range(args.repeat):
            start = time.perf_counter()
            build()
            times.append(time.perf_counter() - start)
        weights, lambdas = _points(cla)
        stored[f"{name}/w"], stored[f"{name}/lam"] = weights, lambdas
        verdict = ""
        if reference:
            ref_w, ref_lam = reference[f"{name}/w"], reference[f"{name}/lam"]
            same = ref_w.shape == weights.shape and np.array_equal(ref_w, weights) and np.array_equal(ref_lam, lambdas)
            verdict = "identical" if same else "DIFFERS"
            mismatches += not same
        trace = statistics.median(times)
        print(f"{name:<20} {len(lambdas):>6} {trace * 1e3:>8.2f}ms {trace / len(lambdas) * 1e6:>8.0f}µs  {verdict}")
    if args.save:
        np.savez(args.save, **stored)
    if mismatches:
        print(f"{mismatches} problem(s) differ from the reference")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
