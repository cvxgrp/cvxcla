"""Labels and plain-text tables for reading a traced frontier or LASSO path.

Shared by :class:`cvxcla.types.Frontier`, :class:`cvxcla.cla.CLA` and
:class:`cvxcla.lasso.Lasso`: validating the optional ``names`` of the variables,
labelling a variable by name or index, describing what changes between two
consecutive turning points, and laying out the ``summary()`` tables.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


def as_names(names: Sequence[str] | None, n: int, argument: str = "names") -> tuple[str, ...] | None:
    """Validate optional variable names: one distinct string per variable.

    Args:
        names: The names, or ``None`` for none.
        n: The number of variables.
        argument: The argument's name, for the error message.

    Returns:
        The names as a tuple of strings, or ``None``.

    Raises:
        TypeError: If ``names`` is a single string rather than a sequence of them.
        ValueError: If there is not one name per variable or two names coincide.
    """
    if names is None:
        return None
    if isinstance(names, str):
        msg = f"{argument} must be a sequence of {n} strings, got a single string"
        raise TypeError(msg)
    labels = tuple(str(name) for name in names)
    if len(labels) != n:
        msg = f"{argument} must have one entry per variable ({n}), got {len(labels)}"
        raise ValueError(msg)
    if len(set(labels)) != n:
        duplicates = sorted({name for name in labels if labels.count(name) > 1})
        msg = f"{argument} must be distinct, got duplicates {duplicates}"
        raise ValueError(msg)
    return labels


def labels(names: tuple[str, ...] | None, n: int) -> tuple[str, ...]:
    """Return the names, or the indices ``"0"``, ``"1"``, ... when there are none."""
    return names if names is not None else tuple(str(i) for i in range(n))


def changes(before: NDArray[np.bool_], after: NDArray[np.bool_], names: Sequence[str], prefix: str = "") -> list[str]:
    """Describe a change of a mask: ``+x`` for an entry that turned on, ``-x`` for one that turned off."""
    on = [f"+{prefix}{names[int(i)]}" for i in np.flatnonzero(after & ~before)]
    off = [f"-{prefix}{names[int(i)]}" for i in np.flatnonzero(before & ~after)]
    return on + off


def number(value: float) -> str:
    """Format a number for a summary table: six significant digits, ``inf`` and ``nan`` as such."""
    return f"{value:.6g}"


def short_array(values: NDArray[np.generic]) -> str:
    """Format an array for a ``repr``, eliding the middle of a long one."""
    return np.array2string(np.asarray(values), precision=4, threshold=8, edgeitems=3, separator=", ")


def table(header: Sequence[str], rows: Sequence[Sequence[str]], left: int = 0) -> str:
    """Lay out a plain-text table, right-aligned except for the last ``left`` columns.

    Args:
        header: The column titles.
        rows: The rows, each with one string per column.
        left: How many trailing columns to align left (free text, such as a list of changes).

    Returns:
        The table, one line per row under a header line, without trailing spaces.
    """
    widths = [max([len(title)] + [len(row[j]) for row in rows]) for j, title in enumerate(header)]
    first_left = len(header) - left

    def line(cells: Sequence[str]) -> str:
        parts = [
            cell.ljust(w) if j >= first_left else cell.rjust(w)
            for j, (cell, w) in enumerate(zip(cells, widths, strict=False))
        ]
        return "  ".join(parts).rstrip()

    return "\n".join([line(header)] + [line(row) for row in rows])
