"""The units of a portfolio problem, and the round-off level of its multipliers.

The CLA's event and held-bound tests are absolute in the returns and the covariance.
These functions give them the problem's own units: :func:`mean_shift` centres and
scales the returns where the constraints allow it, :func:`problem_scales` measures
the returns and the covariance, and :func:`gamma_noise` bounds the round-off in the
multiplier intercepts.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from ._kkt import Segment
from .operators import QuadraticForm
from .types import TurningPoint

# Multiplier intercepts within this many ulps per dimension of the terms that form them are zero.
_GAMMA_NOISE_ULPS = 100
_EPS = float(np.finfo(np.float64).eps)

MeanShift = tuple[float, float, NDArray[np.float64]]


def mean_shift(a: NDArray[np.float64], mean: NDArray[np.float64]) -> MeanShift:
    """Return ``(c, d, r)``: the trace runs on ``(mean - c) / d``.

    When ``1`` lies in the row space of ``A`` (``A^T r = 1``, e.g. a budget row
    ``1'w = b``), ``1'w`` is the same for every feasible portfolio, so subtracting
    ``c`` from every return changes the objective by a constant only, and dividing
    ``mean`` by ``d`` relabels ``lambda`` as ``lambda d``. Centring on the midpoint
    of ``mean`` and scaling to unit half-range makes the event and held-bound
    tolerances, which are absolute in ``mean``, see the spread of the returns rather
    than their level: returns ``0.5 +- 1e-10`` trace like ``+-1`` (issue #967).
    Without such a row, or with all returns equal, it is the identity ``(0, 1, 0)``.

    Args:
        a: The equality rows ``A``.
        mean: The expected returns.

    Returns:
        The shift ``c``, the scale ``d`` and the row combination ``r``.
    """
    identity = 0.0, 1.0, np.zeros(a.shape[0])
    ones = np.ones(mean.shape[0])
    r = np.asarray(np.linalg.lstsq(a.T, ones, rcond=None)[0], dtype=np.float64)
    if not np.allclose(a.T @ r, ones, rtol=0.0, atol=1e-12):  # pragma: no mutate
        return identity
    hi, lo = float(np.max(mean)), float(np.min(mean))
    if hi == lo:
        return identity
    return (hi + lo) / 2, (hi - lo) / 2, r


def shifted_mean(mean: NDArray[np.float64], shift: MeanShift) -> NDArray[np.float64]:
    """Return the returns the trace runs on, ``(mean - c) / d``; ``mean`` itself for the identity shift."""
    c, d, _ = shift
    return mean if c == 0.0 and d == 1.0 else (mean - c) / d


def restore_mean_units(turning_points: list[TurningPoint], shift: MeanShift) -> list[TurningPoint]:
    """Map turning points traced on ``(mean - c) / d`` back to ``mean``.

    With ``lambda' (mean - c) / d = lambda (mean - c 1)`` the original problem has
    ``lambda = lambda' / d``, ``eta = eta'`` and ``nu = nu' + lambda c r``; at
    ``lambda = inf`` the recorded slopes become ``d nu' + c r`` and ``d eta'``.
    The weights are unchanged, and for the identity shift so is everything else.

    Args:
        turning_points: The traced turning points.
        shift: The ``(c, d, r)`` of :func:`mean_shift`.

    Returns:
        The turning points in the units of ``mean``.
    """
    c, d, r = shift
    if c == 0.0 and d == 1.0:
        return turning_points
    restored = []
    for tp in turning_points:
        if tp.lamb == np.inf:
            restored.append(replace(tp, nu=d * tp.nu + c * r, eta=d * tp.eta))
        else:
            lamb = tp.lamb / d
            restored.append(replace(tp, lamb=lamb, nu=tp.nu + lamb * c * r))
    return restored


def problem_scales(mean: NDArray[np.float64], covariance: QuadraticForm) -> tuple[float, float]:
    """Return ``(lambda_scale, mu_scale)``, the natural units of the problem.

    ``mu_scale`` is ``max |mu|`` and the covariance scale is ``max |Sigma v| / n``
    over two probes ``v``: the equal-weight portfolio and a fixed pseudo-random
    sign vector. Products are available for any backend. The second probe guards
    against a covariance that cancels along ``1``: splitting coefficients into
    long and short legs (``S^T G S`` with ``S = [I, -I]``) gives ``Sigma 1 = 0``
    up to round-off, and a round-off scale would set every weight-slope floor
    astronomically high and suppress the move-to-bound events. For a covariance
    with mostly positive correlations ``|Sigma 1|`` dominates and the scale is
    unchanged. Their ratio is the scale of ``lambda``, at which risk and return
    balance. Both are positively homogeneous: rescaling ``mu`` by ``c`` and
    ``Sigma`` by ``s`` rescales them by ``c`` and ``s / c``, which is what makes
    the event tests invariant under a change of units. A zero scale (``mu = 0``
    or ``Sigma = 0``) falls back to ``1``.

    Args:
        mean: The returns the trace runs on.
        covariance: The covariance backend.

    Returns:
        The scale of ``lambda`` and the scale of the returns.
    """
    n = mean.shape[0]
    mu_scale = float(np.max(np.abs(mean))) if n else 0.0
    probes = np.column_stack([np.ones(n), np.random.default_rng(0).choice([-1.0, 1.0], size=n)])
    cov_scale = float(np.max(np.abs(covariance.matvec(probes)))) / n if n else 0.0
    mu_scale = mu_scale if mu_scale > 0 else 1.0
    cov_scale = cov_scale if cov_scale > 0 else 1.0
    return cov_scale / mu_scale, mu_scale


def gamma_noise(segment: Segment, q: NDArray[np.float64]) -> NDArray[np.float64]:
    """The round-off level of each multiplier intercept ``gamma``.

    ``gamma = Sigma r_alpha + C^T nu_alpha - q`` is a sum of terms that can cancel:
    when the fit at ``lambda = 0`` makes every gradient vanish (a LASSO with more
    predictors than observations interpolates, issue #957) the intercepts are pure
    round-off of terms of size ``|q|``, and their roots scatter around zero on
    either side. Measured against those terms with the inner-product bound
    ``n eps``, such an intercept is zero. A genuinely small one is not: an
    ill-conditioned covariance has intercepts as small as its variances, but they
    are not the residue of a cancellation (issue #954).

    Args:
        segment: The critical-line segment; its ``rows`` are ``[A ; G_S]`` and its
            ``sigma_alpha`` is ``Sigma r_alpha``.
        q: The linear term.

    Returns:
        The round-off level of each intercept.
    """
    nu = np.concatenate([segment.nu_alpha, segment.eta_alpha[segment.active_ineq]])
    terms = np.abs(segment.sigma_alpha) + np.abs(segment.rows.T @ nu) + np.abs(q)
    noise: NDArray[np.float64] = _GAMMA_NOISE_ULPS * q.shape[0] * _EPS * terms
    return noise
