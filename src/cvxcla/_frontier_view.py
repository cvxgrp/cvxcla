"""Presentation of a frontier: the summary table, a ``polars`` frame and a ``plotly`` figure.

:class:`cvxcla.types.Frontier` computes the numbers; these functions only lay them
out. ``polars`` and ``plotly`` are optional and imported when first needed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from ._labels import number, table

if TYPE_CHECKING:
    import plotly.graph_objects as go
    import polars as pl


def summary_table(
    n_assets: int,
    columns: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    held: NDArray[np.int_],
    changes: list[str],
) -> str:
    """Return the frontier summary as text (see :meth:`cvxcla.types.Frontier.summary`).

    Args:
        n_assets: The number of assets.
        columns: ``lambda``, ``return``, ``volatility`` and Sharpe ratio of each point.
        held: The number of assets held at each point.
        changes: What changes at each point, ``""`` where nothing is recorded.

    Returns:
        A title line followed by one row per point.
    """
    lambdas, returns, volatility, sharpe = columns
    rows = [
        [
            str(k),
            number(lambdas[k]),
            number(returns[k]),
            number(volatility[k]),
            number(sharpe[k]),
            str(held[k]),
            change,
        ]
        for k, change in enumerate(changes)
    ]
    header = ["#", "lambda", "return", "volatility", "sharpe", "held", "change"]
    title = f"Efficient frontier: {len(changes)} points, {n_assets} assets"
    return title + "\n" + table(header, rows, left=1)


def frontier_frame(
    columns: dict[str, NDArray[np.float64]], weights: NDArray[np.float64], labels: tuple[str, ...]
) -> pl.DataFrame:
    """Return the frontier's columns, then one column of weights per asset, as a ``polars`` frame.

    Args:
        columns: The frontier's own columns, by name.
        weights: The weights, one row per point.
        labels: The asset names.

    Returns:
        A ``polars.DataFrame``.

    Raises:
        ImportError: If ``polars`` is not installed (``pip install "cvxcla[polars]"``).
        ValueError: If an asset name clashes with one of the frontier's own columns.
    """
    try:
        import polars as pl
    except ImportError as e:
        msg = 'to_polars requires polars. Install it with: pip install "cvxcla[polars]"'
        raise ImportError(msg) from e
    clash = set(columns) & set(labels)
    if clash:
        msg = f"asset names {sorted(clash)} clash with the frontier's own columns"
        raise ValueError(msg)
    return pl.DataFrame(columns | {name: weights[:, j] for j, name in enumerate(labels)})


def frontier_figure(
    curve: tuple[NDArray[np.float64], NDArray[np.float64]],
    points: tuple[NDArray[np.float64], NDArray[np.float64]] | None,
    volatility: bool,
) -> go.Figure:
    """Draw the frontier curve and, optionally, its turning points.

    Args:
        curve: ``(x, return)`` along the frontier.
        points: ``(x, return)`` of the turning points, or ``None`` to leave them out.
        volatility: Whether ``x`` is volatility rather than variance, for the axis title.

    Returns:
        A plotly Figure.

    Raises:
        ImportError: If ``plotly`` is not installed.
    """
    try:
        import plotly.graph_objects as go
    except ImportError as e:
        msg = "Plotting requires plotly. Install it with: pip install cvxcla[plot]"
        raise ImportError(msg) from e
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=curve[0], y=curve[1], mode="lines", name="Efficient Frontier"))
    if points is not None:
        fig.add_trace(go.Scatter(x=points[0], y=points[1], mode="markers", name="Turning points"))
    fig.update_layout(
        xaxis_title="Expected volatility" if volatility else "Expected variance",
        yaxis_title="Expected Return",
    )
    return fig
