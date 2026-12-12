"""The API reference in docs/api documents every public name of cvxcla."""

from __future__ import annotations

import importlib
import re
from pathlib import Path

import cvxcla

API = Path(__file__).resolve().parents[1] / "docs" / "api"


def _targets() -> list[str]:
    """Return the dotted paths named by a ``::: cvxcla...`` directive on any reference page."""
    return [t for page in sorted(API.glob("*.md")) for t in re.findall(r"^::: (cvxcla[\w.]*)$", page.read_text(), re.M)]


def _resolve(target: str) -> object:
    """Import the object a directive names: the longest importable module, then attributes."""
    parts = target.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:cut]))
        except ModuleNotFoundError:
            continue
        for attribute in parts[cut:]:
            obj = getattr(obj, attribute)
        return obj
    msg = f"cannot import {target}"  # pragma: no cover - cvxcla itself always imports
    raise ImportError(msg)  # pragma: no cover


def test_every_public_name_is_rendered():
    """Each name in ``cvxcla.__all__`` is the very object some directive renders.

    Comparing objects, not names, matters: a directive on an alias such as
    ``cvxcla.DenseCovariance`` renders only the line ``DenseCovariance =
    dense_covariance``, so the directive has to name the function itself.
    """
    rendered = [_resolve(target) for target in _targets()]
    for name in cvxcla.__all__:
        assert any(getattr(cvxcla, name) is obj for obj in rendered), f"no directive in docs/api renders {name}"


def test_every_public_name_is_named():
    """Each public name appears on a reference page, so a reader finds it under its own name."""
    text = "\n".join(page.read_text() for page in API.glob("*.md"))
    for name in cvxcla.__all__:
        assert f"`{name}`" in text or f"cvxcla.{name}\n" in text, name


def test_no_directive_renders_an_alias():
    """No directive names a module-level alias, which would render as a bare assignment."""
    for target in _targets():
        obj = _resolve(target)
        assert getattr(obj, "__name__", target.rsplit(".", 1)[-1]) == target.rsplit(".", 1)[-1], target


def test_pages_are_in_the_nav():
    """Every reference page is reachable from the site navigation."""
    nav = (API.parents[1] / "mkdocs.yml").read_text()
    for page in API.glob("*.md"):
        assert f"api/{page.name}" in nav, page.name
