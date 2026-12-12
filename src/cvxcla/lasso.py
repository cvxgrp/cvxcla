"""LASSO / LARS regularisation path as a parametric active-set problem.

This module shows that the Critical Line Algorithm's machinery is not specific to
portfolios: the *same* ``cvxcla.pathtracer.trace`` loop, the *same*
``QuadraticForm`` operator, and the *same* Bland event selection trace the LASSO
homotopy. Only the problem-specific glue (the segment solve and what an event
means) differs.

The two are closer than analogues. Under ``Sigma = X^T X`` and ``mu = X^T y`` the
constrained LASSO path ``beta(lam)`` solves the gross-exposure-capped Markowitz
program ``min 1/2 w^T Sigma w - mu^T w`` s.t. ``||w||_1 <= c`` at
``c = ||beta(lam)||_1``, under the same linear constraints, and the two paths share
their breakpoints wherever ``c`` is strictly decreasing (Schmelzer and Hastie,
"The Critical Line Algorithm and the Constrained LASSO: One Curve, Two
Literatures", arXiv:2609.25704, Theorem 1). With homogeneous constraints, the
tilt sweep of ``CLA(leverage=c)`` is that path rescaled,
``w_c(lam) = lam * beta`` with ``||beta||_1 = c / lam`` (Corollary 2).

The LASSO solves, for a response ``y`` and design matrix ``X``,

    minimize  1/2 ||y - X beta||^2 + lam ||beta||_1

and its minimiser ``beta(lam)`` is continuous and piecewise linear in the penalty
``lam``. On a segment where the active set ``A`` (the support) and the signs
``s_A`` are fixed,

    beta_A(lam)      = (X_A^T X_A)^{-1} (X_A^T y - lam s_A) = alpha_A - lam * beta_slope_A
    correlation(lam) = X^T (y - X beta(lam))               = p + lam * q

with ``|correlation_j| <= lam`` off the support and ``correlation_j = lam s_j`` on
it. The role played by the covariance ``Sigma`` and mean ``mu`` in the CLA is
played here by the Gram matrix ``H = X^T X`` (wrapped in ``DenseCovariance``) and
the vector ``X^T y``.

**Constraints.** Like the CLA, the path tracer admits general linear inequality
constraints ``G beta <= h``. An active row enters the reduced KKT system exactly as
in the CLA (the bordered Schur complement of ``cla.py``), and the generalised
correlation that drives the enter/leave events carries the active-row multipliers,
``correlation(lam) = X^T y - H beta(lam) - G_S^T eta(lam)``. The constrained path is
still piecewise linear (a quadratic loss under a polyhedral penalty *and* polyhedral
constraints; cf. Rosset and Zhu). The homotopy needs ``h > 0`` so the path can start
from ``beta = 0`` with every row slack -- the same first vertex as the unconstrained
LASSO; a row with ``h = 0``, such as the ordering of a monotone fit, or with ``h < 0``,
which excludes ``beta = 0``, goes through the penalty form instead (see
:mod:`cvxcla._lasso_bounded`). Homogeneous equality
constraints ``A beta = 0`` are traced by a different route: one leverage-capped CLA,
rescaled (see :mod:`cvxcla._lasso_cla`).

Event families, mirroring the CLA's "move to / leave a bound":

* **leave** -- an active coefficient reaches zero: ``lam = alpha_j / beta_slope_j``.
* **enter** -- an inactive (generalised) correlation reaches ``+/-lam``.
* **activate** -- a slack inequality row's residual ``G_r beta - h_r`` reaches zero.
* **release** -- an active row's multiplier ``eta_r`` reaches zero.
"""

from __future__ import annotations

import itertools
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, cast

import numpy as np
from numpy.typing import NDArray

from ._builders import LassoBuilder
from ._labels import as_names, changes, labels, number, short_array, table
from ._lasso import LassoSegment, LassoState, scan_events, solve_segment
from ._lasso_bounded import bounded_path
from ._lasso_cla import equality_path
from ._lasso_validate import (
    validate_bounds,
    validate_constraints,
    validate_design_inputs,
    validate_equality,
    validate_operator_inputs,
)
from .operators import DenseCovariance, GramCovariance, QuadraticForm
from .pathtracer import InequalityConstrained, trace

if TYPE_CHECKING:
    import polars as pl


@dataclass(frozen=True)
class Breakpoint:
    """A vertex of the piecewise-linear LASSO path.

    Attributes:
        lam: The penalty value at this breakpoint.
        beta: The coefficient vector ``beta(lam)``.
        active: Boolean mask of the support (non-zero coefficients) on the
            segment leaving this breakpoint towards smaller ``lam``.
    """

    lam: float
    beta: NDArray[np.float64]
    active: NDArray[np.bool_]

    def __repr__(self) -> str:
        """Show the penalty, the support and the coefficients, eliding the middle of long vectors."""
        return (
            f"Breakpoint(lam={number(self.lam)}, active={short_array(np.flatnonzero(self.active))}, "
            f"beta={short_array(self.beta)})"
        )


@dataclass
class Lasso(InequalityConstrained):
    """The LASSO regularisation path, traced as a parametric active-set problem.

    Constructing a ``Lasso`` traces the entire path from ``lam_max`` (where
    ``beta = 0``) down to ``lam = 0`` (the least-squares fit on the final support,
    subject to any active constraints), storing the breakpoints in ``path``. The
    walk is driven by the same ``cvxcla.pathtracer.trace`` loop as the Critical Line
    Algorithm.

    Optional linear inequality constraints ``G beta <= h`` (with ``h > 0``) are
    traced through the same bordered solve as the CLA's ``G w <= h`` rows; rows with
    ``h = 0`` (homogeneous, e.g. a monotone fit) or ``h < 0`` (excluding ``beta = 0``)
    through the penalty form.
    Homogeneous equality constraints ``A beta = 0`` (sum-to-zero, contrasts), with
    or without signs on any of the coefficients, are traced instead through one
    leverage-capped CLA under ``Sigma = X^T X`` and ``mu = X^T y``, which traces the
    same curve (Schmelzer and Hastie, arXiv:2609.25704, Theorem 1 and Corollary 2);
    see :mod:`cvxcla._lasso_cla`. Per-coefficient bounds ``lower <= beta <= upper``
    (caps, and signs on some of the coefficients) and equality rows with a nonzero
    right-hand side ``A beta = b`` are traced through the CLA in the penalty form,
    whose tilt is the penalty itself, together with any rows ``G beta <= h``; see
    :mod:`cvxcla._lasso_bounded`. Each route takes combinations of its constraints.

    The quadratic form may be given either as a dense design ``(x, y)`` (the usual
    case, ``H = X^T X``) or, via :meth:`from_operator`, as a ``QuadraticForm``
    operator with the linear term ``X^T y``. The operator route lets a structured
    form, a diagonal-plus-low-rank factor model or a kernel, drive the path in
    ``O(nk)`` per step without forming the ``n x n`` Gram matrix, exactly as on the
    portfolio side.

    Attributes:
        x: Design matrix of shape ``(m, n)`` (``None`` in operator mode).
        y: Response vector of shape ``(m,)`` (``None`` in operator mode).
        g: Optional inequality matrix ``(p, n)`` of ``G beta <= h``; ``None`` means
            the plain LASSO.
        h: Optional inequality right-hand side ``(p,)``. A zero entry is a homogeneous
            row, such as the ordering of a monotone fit, and a negative one a row that
            excludes ``beta = 0``, such as a floor ``-beta_j <= -l_j``; both are traced
            through the penalty form (see :mod:`cvxcla._lasso_bounded`).
        nonneg: When ``True``, restrict to the non-negative LASSO ``beta >= 0``;
            the default ``False`` traces the ordinary signed path.
        gram: When ``True``, drive the path with the ``GramCovariance`` data-matrix
            backend (Woodbury solves in the ``m``-dimensional observation space),
            never materialising the ``n x n`` Gram ``X^T X`` — the win in the
            ``n >> m`` regime. The default ``False`` forms the dense Gram.
        tol: Tolerance for event selection and the validity window.
        path: The discovered breakpoints, populated on construction.
        quad_form: Optional ``QuadraticForm`` operator ``H`` (operator mode).
        linear: Optional linear term ``X^T y`` of shape ``(n,)`` (operator mode).
        a: Optional equality matrix ``(m, n)`` of ``A beta = b``. With ``b = 0`` and
            bounds that are only signs (``0`` or infinite) it is traced by the leverage
            CLA; with more features than observations that path ends where the fit first
            interpolates. With a finite bound or ``g``/``h`` it is relaxed and
            extrapolated (see :mod:`cvxcla._lasso_bounded`).
        b: Optional right-hand side ``(m,)`` of ``A beta = b``; ``None`` means
            ``b = 0``. A nonzero ``b`` needs a unique smallest-``l1`` point on
            ``A beta = b`` (true for generic ``A`` and ``b``) to start from.
        lower: Optional per-coefficient lower bounds ``(n,)``, each ``<= 0``
            (``-inf`` for none, ``0`` for ``beta_j >= 0``).
        upper: Optional per-coefficient upper bounds ``(n,)``, each ``>= 0``
            (``inf`` for none, ``0`` for ``beta_j <= 0``).
        names: Optional feature names, one distinct string per column of ``x``.
            They label the features in :meth:`summary` and :meth:`to_polars`;
            ``None`` (the default) labels them by index.
    """

    x: NDArray[np.float64] | None = None
    y: NDArray[np.float64] | None = None
    g: NDArray[np.float64] | None = None
    h: NDArray[np.float64] | None = None
    nonneg: bool = False  # pragma: no mutate
    gram: bool = False  # pragma: no mutate
    tol: float = 1e-9  # pragma: no mutate
    path: list[Breakpoint] = field(default_factory=list)
    quad_form: QuadraticForm | None = None  # pragma: no mutate
    linear: NDArray[np.float64] | None = None  # pragma: no mutate
    a: NDArray[np.float64] | None = None  # pragma: no mutate
    b: NDArray[np.float64] | None = None  # pragma: no mutate
    lower: NDArray[np.float64] | None = None  # pragma: no mutate
    upper: NDArray[np.float64] | None = None  # pragma: no mutate
    names: Sequence[str] | None = None

    def __post_init__(self) -> None:
        """Validate shapes and trace the full LASSO path.

        Raises:
            ValueError: If ``x`` is not 2d, ``y``'s length does not match ``x``, the
                constraint shapes are inconsistent, an ``h`` entry is in ``(0, tol]``,
                a bound excludes ``beta_j = 0`` (pass it as a row of ``G beta <= h``
                instead), ``names`` does not hold one distinct name per feature, or
                the CLA cannot trace the problem.
            TypeError: If ``names`` is a single string rather than a sequence of them.
        """
        if self.quad_form is not None or self.linear is not None:
            self.linear = validate_operator_inputs(self.quad_form, self.linear, self.x, self.y)
        else:
            validate_design_inputs(self.x, self.y)
        validate_constraints(self.g, self.h, self.dimension, self.tol)
        self.names = as_names(self.names, self.dimension)
        if self.a is not None:
            self.a = validate_equality(self.a, self.dimension)
        if self.via_cla:
            self.path.extend(Breakpoint(lam, beta, active) for lam, beta, active in self._cla_path())
            return
        trace(self)

    @property
    def via_cla(self) -> bool:
        """Whether the path is traced by a CLA rather than the homotopy.

        The homotopy starts from ``beta = 0`` with every constraint slack, so equality
        rows, their right-hand side, per-coefficient bounds, homogeneous rows
        ``g_r beta <= 0`` and rows that exclude ``beta = 0`` (``h_r < 0``) go through a
        CLA instead.
        """
        rows_not_slack = self.h is not None and bool(np.any(np.asarray(self.h) <= 0))
        return rows_not_slack or any(v is not None for v in (self.a, self.b, self.lower, self.upper))

    def _cla_path(self) -> list[tuple[float, NDArray[np.float64], NDArray[np.bool_]]]:
        """Route a problem with equality rows or bounds to the CLA that takes it.

        Homogeneous rows with signs only go to the leverage CLA, everything else,
        inequality rows ``G beta <= h`` included, to the penalty form, which relaxes a
        homogeneous ``A beta = 0`` there (the leverage CLA cannot rescale a finite
        bound or a row).
        """
        lower, upper, b = validate_bounds(self.lower, self.upper, self.b, self.a, self.nonneg, self.dimension)
        a = np.zeros((0, self.dimension)) if self.a is None else self.a
        signs_only = bool(np.isin(lower, [0.0, -np.inf]).all() and np.isin(upper, [0.0, np.inf]).all())
        if a.shape[0] and not b.any() and signs_only and self.g is None:
            return equality_path(self.quad, self.xty, a, lower, upper, self.tol)
        return bounded_path(self.quad, self.xty, a, b, lower, upper, self.tol, self.g, self.h)

    @classmethod
    def problem(cls, x: NDArray[np.float64], y: NDArray[np.float64]) -> LassoBuilder[Lasso]:
        """Start a fluent :class:`cvxcla._builders.LassoBuilder` for a LASSO path.

        The LASSO counterpart of :meth:`cvxcla.cla.CLA.problem`: chain
        ``.inequality(G, h)`` or ``.equality(A)`` and finish with ``.trace()``. The builder maps onto the
        constructor arguments and adds no modelling power.

        ``cls`` is handed to the builder as the class it should construct, which is
        what lets the builder live in a leaf module that never imports this one.

        Args:
            x: Design matrix of shape ``(m, n)``.
            y: Response vector of shape ``(m,)``.

        Returns:
            A :class:`cvxcla._builders.LassoBuilder` whose ``.trace()`` returns a
            traced ``Lasso``.
        """
        return LassoBuilder(x, y, solver=cls)

    @classmethod
    def from_operator(
        cls,
        quad: QuadraticForm,
        xty: NDArray[np.float64],
        *,
        g: NDArray[np.float64] | None = None,
        h: NDArray[np.float64] | None = None,
        a: NDArray[np.float64] | None = None,
        nonneg: bool = False,
        tol: float = 1e-9,
    ) -> Lasso:
        """Trace a LASSO path with the quadratic form supplied as an operator.

        The regression counterpart of :class:`cvxcla.cla.CLA` accepting a
        ``QuadraticForm`` covariance. Instead of a dense design ``X``, pass the Gram
        operator ``H`` (anything implementing :class:`QuadraticForm`, for example a
        :class:`cvxcla.operators.FactorCovariance` or a kernel) together with the
        linear term ``X^T y``. The homotopy reaches ``H`` only through ``matvec`` and
        ``solve_free``, so a diagonal-plus-low-rank factor model or a kernel traces
        the path in ``O(nk)`` per step without ever forming the ``n x n`` matrix,
        exactly as on the portfolio side. For the path to coincide with the
        design-matrix LASSO one needs ``H = X^T X`` and ``xty = X^T y``
        (Theorem 1); any positive-semidefinite operator whose free blocks are
        positive definite traces a well-defined path.

        Args:
            quad: The quadratic form ``H`` as a :class:`QuadraticForm` operator.
            xty: The linear term ``X^T y`` of shape ``(n,)``.
            g: Optional inequality matrix of ``G beta <= h``.
            h: Optional inequality right-hand side; a zero entry is a homogeneous row,
                a negative one excludes ``beta = 0``.
            a: Optional equality matrix of ``A beta = 0`` (not combined with ``g``).
            nonneg: Restrict the path to ``beta >= 0``.
            tol: Tolerance for event selection and the validity window.

        Returns:
            A traced :class:`Lasso` whose ``path`` holds the breakpoints.
        """
        return cls(
            quad_form=quad,
            linear=np.asarray(xty, dtype=np.float64),
            g=g,
            h=h,
            a=a,
            nonneg=nonneg,
            tol=tol,
        )

    @cached_property
    def quad(self) -> QuadraticForm:
        """The Gram matrix ``X^T X`` as a ``QuadraticForm`` backend (cached: ``X`` is fixed).

        With ``gram=True`` the data-matrix backend is used instead of forming the
        ``n x n`` Gram: it solves through the Woodbury identity in the
        ``m``-dimensional observation space and never materialises an ``n x n``
        matrix, the win in the high-dimensional ``p >> n`` regime (more features than
        observations). ``GramCovariance`` represents ``X_c^T X_c / (m-1)``, so scaling
        the data by ``sqrt(m-1)`` recovers ``X^T X`` exactly for a **centred** design
        (the standard LASSO convention; pass a column-centred ``x``).
        """
        if self.quad_form is not None:
            return self.quad_form
        # Not operator mode, so __post_init__ guarantees a design matrix.
        x = cast("NDArray[np.float64]", self.x)
        if self.gram:
            m = x.shape[0]
            return GramCovariance(x * np.sqrt(m - 1.0))
        return DenseCovariance(x.T @ x)

    @cached_property
    def xty(self) -> NDArray[np.float64]:
        """The linear data ``X^T y`` (the analogue of the CLA's expected returns; cached)."""
        if self.linear is not None:
            return self.linear
        # Not operator mode, so __post_init__ guarantees a design (x, y).
        x = cast("NDArray[np.float64]", self.x)
        y = cast("NDArray[np.float64]", self.y)
        return x.T @ y

    @property
    def dimension(self) -> int:
        """Number of features ``n`` (the problem dimension for the path tracer)."""
        if self.x is not None:
            return int(self.x.shape[1])
        return int(self.xty.shape[0])

    @property
    def lam_max(self) -> float:
        """The smallest penalty at which ``beta = 0`` is optimal: ``||X^T y||_inf``.

        With ``h > 0`` every inequality row is slack at ``beta = 0`` (zero
        multiplier), so the unconstrained threshold is unchanged. Equality rows
        ``A beta = 0``, homogeneous inequality rows and bounds do change it: the
        correlation that can enter is the part of ``X^T y`` outside the row space of
        ``A``, so the threshold is read off the traced path instead.
        """
        if self.via_cla:
            return self.path[0].lam
        return float(np.max(np.abs(self.xty)))

    def begin(self) -> tuple[float, LassoState]:
        """Record the all-zero solution at the start penalty and enter the first coordinate.

        For the plain or inequality-constrained LASSO the start is
        ``lam_max = ||X^T y||_inf`` and the most-correlated coordinate enters with its
        sign. Under the non-negative restriction ``beta >= 0`` the l1 penalty becomes
        the linear term ``lam * 1^T beta``, only positive correlations can enter, so
        the start is ``lam_max = max_j (X^T y)_j`` and the coordinate enters with sign
        ``+``. When no coordinate can enter (e.g. every correlation is non-positive
        under ``beta >= 0``), ``beta = 0`` is optimal for all ``lambda`` and the path
        is the single point.
        """
        n = self.dimension
        xty = self.xty
        rows_active = np.zeros(self.g_matrix.shape[0], dtype=bool)
        if self.nonneg:
            lam_max = float(np.max(xty)) if n else 0.0
            j0, s0 = int(np.argmax(xty)), 1.0
        else:
            lam_max = self.lam_max
            j0 = int(np.argmax(np.abs(xty)))
            s0 = float(np.sign(xty[j0]))

        self.path.append(Breakpoint(max(lam_max, 0.0), np.zeros(n), np.zeros(n, dtype=bool)))
        active = np.zeros(n, dtype=bool)
        signs = np.zeros(n)
        if lam_max > self.tol:
            active[j0] = True
            signs[j0] = s0
        return max(lam_max, 0.0), LassoState(active, signs, rows_active, max(lam_max, 0.0))

    def segment(self, state: LassoState) -> LassoSegment:
        """Solve the affine segment for the current support, signs, and active rows.

        Delegates to :func:`cvxcla._lasso.solve_segment`; see there for the
        bordered Schur solve that admits active inequality rows.
        """
        return solve_segment(self.quad, self.xty, self.g_matrix, self.h_vector, state)

    def event_matrix(self, state: LassoState, segment: LassoSegment) -> NDArray[np.float64]:
        """Return the ``(n + p, 4)`` matrix of candidate critical lambdas.

        Delegates to :func:`cvxcla._lasso.scan_events`; see there for the
        coordinate (leave/enter) and inequality-row (activate/release) events.
        """
        return scan_events(self.dimension, self.g_matrix, self.h_vector, self.tol, self.nonneg, state, segment)

    def step(self, state: LassoState, segment: LassoSegment, sec: int, direction: int, lam: float) -> LassoState:
        """Record the breakpoint at ``lam`` after flipping coordinate or row ``sec``.

        For a coordinate (``sec < n``): direction 0 removes it from the support, 1/2
        add it with sign ``+1``/``-1``. For an inequality row (``sec >= n``):
        direction 0 activates the row, 1 releases it. The path is continuous across
        the flip, so the recorded coefficients are the old segment at ``lam``.
        """
        n = self.dimension
        active = state.active.copy()
        signs = state.signs.copy()
        rows_active = state.rows_active.copy()
        if sec < n:
            if direction == 0:
                active[sec] = False
                signs[sec] = 0.0
            else:
                active[sec] = True
                signs[sec] = 1.0 if direction == 1 else -1.0
        else:
            rows_active[sec - n] = direction == 0

        beta = segment.alpha - lam * segment.beta_slope
        self.path.append(Breakpoint(lam, beta, active.copy()))
        return LassoState(active, signs, rows_active, lam)

    def finish(self, state: LassoState, segment: LassoSegment) -> None:
        """Record the ``lam = 0`` endpoint: the least-squares fit on the final support."""
        self.path.append(Breakpoint(0.0, segment.alpha.copy(), state.active.copy()))

    def __repr__(self) -> str:
        """Summarise the problem and its path in one line, without the data."""
        return f"Lasso(features={self.dimension}, breakpoints={len(self.path)}, lam_max={number(self.lam_max)})"

    @property
    def labels(self) -> tuple[str, ...]:
        """The feature names, or the indices ``"0"``, ``"1"``, ... when there are none."""
        return labels(cast("tuple[str, ...] | None", self.names), self.dimension)

    def summary(self) -> str:
        """Tabulate the path: one row per breakpoint, with the features that enter or leave.

        The columns are the penalty ``lambda``, the number of non-zero coefficients
        (``nonzero``), the ``l1`` norm of ``beta`` and the ``change`` in the support
        from the segment above the breakpoint to the one below it: ``+x`` when feature
        ``x`` enters, ``-x`` when it leaves. Features are named by :attr:`labels`.

        Returns:
            The table as text, ready to ``print``.

        Examples:
            >>> import numpy as np
            >>> from cvxcla import Lasso
            >>> x = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
            >>> y = np.array([2.0, 1.0, 3.0])
            >>> print(Lasso.problem(x, y).names(["age", "dose"]).trace().summary())
            LASSO path: 3 breakpoints, 2 features
            #  lambda  nonzero  l1  change
            0       5        0   0  +age
            1       3        1   1  +dose
            2       0        2   3
        """
        names = self.labels
        betas = np.array([bp.beta for bp in self.path]).reshape(len(self.path), self.dimension)
        cutoff = 1e-12 * max(1.0, float(np.abs(betas).max(initial=0.0)))
        # The support of each segment, read off its midpoint; beta = 0 above the first breakpoint.
        supports = [np.zeros(self.dimension, dtype=bool)]
        supports += [np.abs(lo + hi) > 2.0 * cutoff for lo, hi in itertools.pairwise(betas)]
        supports.append(supports[-1])
        rows = []
        for k, bp in enumerate(self.path):
            nonzero = int(np.count_nonzero(np.abs(bp.beta) > cutoff))
            moved = " ".join(changes(supports[k], supports[k + 1], names))
            rows.append([str(k), number(bp.lam), str(nonzero), number(float(np.abs(bp.beta).sum())), moved])
        title = f"LASSO path: {len(self.path)} breakpoints, {self.dimension} features"
        return title + "\n" + table(["#", "lambda", "nonzero", "l1", "change"], rows, left=1)

    def to_polars(self) -> pl.DataFrame:
        """Return the path as a ``polars`` DataFrame, one row per breakpoint.

        The first column is ``lambda``, followed by one column of coefficients per
        feature, named by :attr:`labels`.

        Returns:
            A ``polars.DataFrame``.

        Raises:
            ImportError: If ``polars`` is not installed (``pip install "cvxcla[polars]"``).
            ValueError: If a feature is named ``lambda``.
        """
        try:
            import polars as pl
        except ImportError as e:
            msg = 'to_polars requires polars. Install it with: pip install "cvxcla[polars]"'
            raise ImportError(msg) from e
        if "lambda" in self.labels:
            msg = "a feature named 'lambda' clashes with the path's own column"
            raise ValueError(msg)
        beta = np.array([bp.beta for bp in self.path]).reshape(len(self.path), self.dimension)
        columns = {"lambda": np.array([bp.lam for bp in self.path], dtype=float)}
        columns |= {name: beta[:, j] for j, name in enumerate(self.labels)}
        return pl.DataFrame(columns)

    def solution(self, lam: float) -> NDArray[np.float64]:
        """Evaluate the piecewise-linear path at penalty ``lam``.

        Args:
            lam: The penalty value at which to evaluate ``beta``.

        Returns:
            The coefficient vector ``beta(lam)``, by linear interpolation between
            the bracketing breakpoints (clamped to the path's endpoints).
        """
        ordered = sorted(self.path, key=lambda bp: bp.lam)
        if lam <= ordered[0].lam:
            return ordered[0].beta
        if lam >= ordered[-1].lam:
            return ordered[-1].beta
        # Strictly inside the range, so lo.lam <= lam < hi.lam and hi.lam > lo.lam.
        idx = bisect_right([bp.lam for bp in ordered], lam)
        lo, hi = ordered[idx - 1], ordered[idx]
        weight = (lam - lo.lam) / (hi.lam - lo.lam)
        return (1.0 - weight) * lo.beta + weight * hi.beta
