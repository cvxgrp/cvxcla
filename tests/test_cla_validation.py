"""Tests that the CLA refuses turning points that violate its constraints."""

import numpy as np
import pytest

from cvxcla import CLA
from cvxcla.types import TurningPoint


class TestCLAErrors:
    """Test error conditions in CLA."""

    def test_all_variables_blocked_raises_runtime_error(self):
        """Test that RuntimeError is raised when all variables are blocked."""
        mean = np.array([0.1, 0.15, 0.2])
        covariance = np.eye(3) * 0.04
        lower_bounds = np.zeros(3)
        upper_bounds = np.ones(3)
        a = np.ones((1, 3))
        b = np.ones(1)

        # A TurningPoint with all free=False triggers the error in the main loop
        bad_tp = TurningPoint(
            weights=np.array([1.0, 0.0, 0.0]),
            free=np.array([False, False, False]),
        )

        class StartsBlocked(CLA):
            def begin(self):
                self.turning_points.append(bad_tp)
                return np.inf, bad_tp

        with pytest.raises(RuntimeError, match=r"^All variables cannot be blocked$"):
            StartsBlocked(
                mean=mean,
                covariance=covariance,
                lower_bounds=lower_bounds,
                upper_bounds=upper_bounds,
                a=a,
                b=b,
            )

    def test_append_weights_below_lower_bounds(self):
        """Test that _append raises ValueError when weights are below lower bounds."""
        mean = np.array([0.1, 0.15, 0.2])
        covariance = np.eye(3) * 0.04
        lower_bounds = np.zeros(3)
        upper_bounds = np.ones(3)
        a = np.ones((1, 3))
        b = np.ones(1)

        cla = CLA(mean=mean, covariance=covariance, lower_bounds=lower_bounds, upper_bounds=upper_bounds, a=a, b=b)

        # -0.5 is below lower_bounds[0]=0 - tol
        tp = TurningPoint(weights=np.array([-0.5, 0.75, 0.75]), free=np.array([True, False, False]))
        with pytest.raises(ValueError, match=r"^Weights below lower bounds$"):
            cla._append(tp)

    def test_append_weights_above_upper_bounds(self):
        """Test that _append raises ValueError when weights are above upper bounds."""
        mean = np.array([0.1, 0.15, 0.2])
        covariance = np.diag([0.04, 0.04, 0.04])
        lower_bounds = np.zeros(3)
        upper_bounds = np.array([0.8, 0.8, 0.8])  # tight upper bounds
        a = np.ones((1, 3))
        b = np.ones(1)

        cla = CLA(mean=mean, covariance=covariance, lower_bounds=lower_bounds, upper_bounds=upper_bounds, a=a, b=b)

        # weight 1.0 > upper_bounds[2]=0.8 + tol
        tp = TurningPoint(weights=np.array([0.0, 0.0, 1.0]), free=np.array([True, False, False]))
        with pytest.raises(ValueError, match=r"^Weights above upper bounds$"):
            cla._append(tp)

    def test_append_violates_equality_constraint(self):
        """_append raises when weights violate the equality constraint A w = b."""
        mean = np.array([0.1, 0.15, 0.2])
        covariance = np.eye(3) * 0.04
        lower_bounds = np.zeros(3)
        upper_bounds = np.ones(3)
        a = np.ones((1, 3))
        b = np.ones(1)

        cla = CLA(mean=mean, covariance=covariance, lower_bounds=lower_bounds, upper_bounds=upper_bounds, a=a, b=b)

        class FakeTP:
            weights = np.array([0.2, 0.2, 0.2])  # A w = 0.6, not 1

        with pytest.raises(ValueError, match=r"^Weights violate the equality constraint A w = b$"):
            cla._append(FakeTP())


class TestAppendTolerance:
    """Tests for the tol argument of _append (https://github.com/cvxgrp/cvxcla/issues/651)."""

    @pytest.fixture
    def cla(self):
        """A solved 3-asset problem to call _append on."""
        return CLA(
            mean=np.array([0.1, 0.15, 0.2]),
            covariance=np.eye(3) * 0.04,
            lower_bounds=np.zeros(3),
            upper_bounds=np.ones(3),
            a=np.ones((1, 3)),
            b=np.ones(1),
        )

    def test_explicit_zero_tol_is_honored(self, cla):
        """tol=0 must validate exactly instead of falling back to self.tol."""
        # violates the lower bound by less than self.tol but more than 0
        tp = TurningPoint(weights=np.array([-1e-7, 0.5, 0.5 + 1e-7]), free=np.array([True, False, False]))
        with pytest.raises(ValueError, match="Weights below lower bounds"):
            cla._append(tp, tol=0)

    def test_default_tol_accepts_tiny_violation(self, cla):
        """The same point passes under the default tolerance."""
        tp = TurningPoint(weights=np.array([-1e-7, 0.5, 0.5 + 1e-7]), free=np.array([True, False, False]))
        before = len(cla)
        cla._append(tp)
        assert len(cla) == before + 1
