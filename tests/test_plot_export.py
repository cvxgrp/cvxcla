"""Test that a frontier figure can be exported to an image, which is what the ``plot`` extra installs kaleido for.

Building a figure needs only plotly. Exporting one also needs a kaleido that plotly supports
and a Chrome for it to drive, so an incompatible pair of versions shows up only here.
"""

import numpy as np
import pytest

from cvxcla.types import Frontier

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@pytest.mark.kaleido
def test_plot_exports_to_png() -> None:
    """The figure renders to a PNG; without Chrome the test is skipped, any other failure is an error."""
    pytest.importorskip("plotly")
    pytest.importorskip("kaleido")
    frontier = Frontier(
        mean=np.array([0.1, 0.2]),
        covariance=np.diag([0.04, 0.16]),
        frontier=[np.array([0.2, 0.8]), np.array([0.8, 0.2])],
    )
    try:
        image = frontier.plot(volatility=True).to_image(format="png", width=300, height=200)
    except RuntimeError as err:
        if "requires Google Chrome" not in str(err):
            raise
        pytest.skip("kaleido found no Chrome")
    assert image.startswith(PNG_SIGNATURE)
    width, height = (int.from_bytes(image[i : i + 4], "big") for i in (16, 20))
    assert width * 200 == height * 300 > 0
