"""The package imports and certifies a frontier without scipy, which is only an optional extra."""

import subprocess
import sys
import textwrap

import numpy as np
import pytest
from scipy.linalg import null_space

from cvxcla.certificate import _null_space

_SCRIPT = textwrap.dedent(
    """
    import sys

    class _BlockScipy:
        def find_spec(self, name, path=None, target=None):
            if name == "scipy" or name.startswith("scipy."):
                raise ModuleNotFoundError(f"No module named {name!r}")
            return None

    sys.meta_path.insert(0, _BlockScipy())

    import numpy as np
    import cvxcla

    mean = np.array([0.1, 0.2, 0.15, 0.05])
    covariance = np.diag([0.04, 0.09, 0.06, 0.01])
    cla = cvxcla.CLA(
        mean=mean,
        covariance=covariance,
        lower_bounds=np.zeros(4),
        upper_bounds=np.full(4, 0.6),
        a=np.ones((1, 4)),
        b=np.ones(1),
    )
    assert cvxcla.certify(cla).holds()
    assert not any(m == "scipy" or m.startswith("scipy.") for m in sys.modules)
    """
)


def test_import_and_certify_without_scipy():
    """``import cvxcla`` and :func:`cvxcla.certify` work with every scipy import blocked."""
    result = subprocess.run([sys.executable, "-c", _SCRIPT], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("shape", [(3, 0), (0, 3), (5, 3), (3, 5), (4, 4)])
def test_null_space_matches_scipy(shape):
    """The SVD null space spans the same subspace as ``scipy.linalg.null_space``."""
    matrix = np.random.default_rng(0).standard_normal(shape)
    if shape == (4, 4):
        matrix[:, 3] = matrix[:, 0] + matrix[:, 1]  # rank-deficient
    ours, theirs = _null_space(matrix), null_space(matrix)
    assert ours.shape == theirs.shape
    np.testing.assert_allclose(ours @ ours.T, theirs @ theirs.T, atol=1e-12)
    np.testing.assert_allclose(matrix @ ours, 0.0, atol=1e-12)
