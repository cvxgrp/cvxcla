"""The experiments: each declares its dependencies inline, and the replication archive is clean.

Every script in ``experiments/`` carries PEP 723 metadata with exact pins, so
``uv run experiments/<script>.py`` reproduces it without a lock or requirements
file. Every script that imports cvxcla pins it, all at the same release; the
release flow moves those pins through the ``[tool.bumpversion]`` table of
``pyproject.toml``.
"""

from __future__ import annotations

import ast
import importlib.util
import re
import shutil
import subprocess  # nosec B404 - runs git with fixed arguments
import tomllib
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
SCRIPTS = sorted(EXPERIMENTS.glob("*.py"))


def _load_builder():
    """Import ``experiments/build_replication.py`` as a module."""
    spec = importlib.util.spec_from_file_location("build_replication", EXPERIMENTS / "build_replication.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build = _load_builder()


def _metadata(script: Path) -> dict:
    """Return the inline (PEP 723) metadata of ``script``."""
    match = re.search(r"^# /// script\n(.*?)^# ///$", script.read_text(), re.S | re.M)
    assert match, f"{script.name} has no PEP 723 metadata"
    # PEP 723: each line loses exactly one prefix, "# " or (on an empty line) "#".
    return tomllib.loads(
        "\n".join(line[2:] if line.startswith("# ") else line[1:] for line in match.group(1).splitlines())
    )


def _imports(script: Path) -> set[str]:
    """Return the top-level modules ``script`` imports."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(script.read_text())):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module.split(".")[0])
    return names


def _imports_cvxcla(script: Path, seen: frozenset[str] = frozenset()) -> bool:
    """Whether ``script`` imports cvxcla, itself or through a sibling script it imports."""
    imports = _imports(script)
    siblings = {name for name in imports if (EXPERIMENTS / f"{name}.py").is_file()} - seen - {script.stem}
    return "cvxcla" in imports or any(
        _imports_cvxcla(EXPERIMENTS / f"{name}.py", seen | {script.stem}) for name in siblings
    )


def _cvxcla_pin(script: Path) -> str | None:
    """Return the cvxcla version ``script`` pins, or None."""
    for dep in _metadata(script)["dependencies"]:
        name, _, version = dep.partition("==")
        if name == "cvxcla":
            return version
    return None


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_every_dependency_is_pinned(script):
    """Each script declares Python and pins every dependency exactly, so uv installs what was run."""
    metadata = _metadata(script)
    assert metadata["requires-python"]
    for dep in metadata["dependencies"]:
        assert re.fullmatch(r"[A-Za-z0-9._-]+==[0-9][A-Za-z0-9.]*", dep), f"{script.name}: {dep}"


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_cvxcla_comes_from_a_release(script):
    """A script that uses cvxcla, even through a sibling script, pins it, from PyPI, not this repository."""
    assert (_cvxcla_pin(script) is not None) == _imports_cvxcla(script), script.name
    assert "sources" not in _metadata(script).get("tool", {}).get("uv", {}), script.name


def test_one_cvxcla_version():
    """All scripts pin the same cvxcla, so one release bump moves them together."""
    pins = {script.name: _cvxcla_pin(script) for script in SCRIPTS if _cvxcla_pin(script)}
    assert len(set(pins.values())) == 1, pins


def test_the_release_moves_every_pin():
    """The bump-my-version config rewrites the cvxcla pin in every experiment."""
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["bumpversion"]
    entries = [f for f in config["files"] if f.get("glob") == "experiments/*.py"]
    assert entries == [
        {
            "glob": "experiments/*.py",
            "search": '"cvxcla=={current_version}",',
            "replace": '"cvxcla=={new_version}",',
            "ignore_missing_version": True,
        }
    ]
    assert not [f for f in config["files"] if f.get("filename", "").startswith("experiments/")]


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_pin_is_the_latest_release():
    """The pin is the newest release tag, when the checkout has tags."""
    tags = subprocess.run(  # nosec B603 B607
        ["git", "tag", "--list", "v*", "--sort=-v:refname"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.split()
    if not tags:
        pytest.skip("no release tags in this checkout")
    assert _cvxcla_pin(EXPERIMENTS / "make_figures.py") == tags[0].removeprefix("v")


def test_no_lock_or_requirements_files():
    """The PEP 723 headers are the only record of the dependencies."""
    assert not list(EXPERIMENTS.glob("*.lock"))
    assert not list(EXPERIMENTS.glob("requirements*.txt"))


def test_contents():
    """The archive takes the script, its data and the README, and nothing else."""
    assert set(build.CONTENTS) == {"README.md", "make_figures.py", "data/sp500_pct_returns.parquet"}
    assert all(path.is_file() for path in build.CONTENTS.values())


def test_archive_holds_exactly_its_contents(tmp_path):
    """The written archive has one entry per file, and is byte-identical when rebuilt."""
    first, second = tmp_path / "a.zip", tmp_path / "b.zip"
    names = build.write_archive(build.CONTENTS, first)
    build.write_archive(build.CONTENTS, second)
    assert names == sorted(build.CONTENTS)
    assert first.read_bytes() == second.read_bytes()
    with zipfile.ZipFile(first) as zf:
        assert zf.read("make_figures.py") == (EXPERIMENTS / "make_figures.py").read_bytes()


@pytest.mark.parametrize("name", ["__MACOSX/make_figures.py", "make_figures.py.lock", ".DS_Store", "requirements.txt"])
def test_forbidden_names(tmp_path, name):
    """Names that do not belong in a replication archive are refused."""
    with pytest.raises(ValueError, match="forbidden"):
        build.write_archive({name: EXPERIMENTS / "README.md"}, tmp_path / "x.zip")
