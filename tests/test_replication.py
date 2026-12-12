"""The replication material: requirements.txt matches the script, and the archive is clean."""

from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess  # nosec B404 - runs uv with fixed arguments
import tomllib
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments" / "cla"


def _load_builder():
    """Import ``experiments/cla/build_replication.py`` as a module."""
    spec = importlib.util.spec_from_file_location("build_replication", EXPERIMENTS / "build_replication.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build = _load_builder()


def _script_pins() -> dict[str, str]:
    """Return ``{package: version}`` from the inline (PEP 723) metadata of ``make_figures.py``."""
    text = (EXPERIMENTS / "make_figures.py").read_text()
    block = re.search(r"^# /// script\n(.*?)^# ///$", text, re.S | re.M).group(1)
    metadata = tomllib.loads("\n".join(line.removeprefix("# ").removeprefix("#") for line in block.splitlines()))
    return dict(dep.split("==") for dep in metadata["dependencies"])


def _requirements() -> dict[str, set[str]]:
    """Return ``{package: versions}`` from ``requirements.txt`` (a package may differ by platform)."""
    pins: dict[str, set[str]] = {}
    for line in (EXPERIMENTS / "requirements.txt").read_text().splitlines():
        if line and not line.startswith(("#", " ")):
            name, version = line.split(";")[0].strip().split("==")
            pins.setdefault(name.lower(), set()).add(version)
    return pins


def test_requirements_match_the_script():
    """Every package the script pins is in requirements.txt at the same version."""
    requirements = _requirements()
    for name, version in _script_pins().items():
        assert requirements.get(name.lower()) == {version}, name


@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv")
def test_requirements_match_the_lock():
    """requirements.txt is exactly the export of make_figures.py.lock.

    ``--frozen`` reads the lock as it is, without resolving anything, so this runs
    offline. A lock updated without re-exporting, or a hand-edited requirements.txt,
    fails here; ``uv run experiments/cla/build_replication.py`` regenerates both.
    """
    command = ["uv", "export", "--script", "experiments/cla/make_figures.py"]
    command += ["--format", "requirements-txt", "--no-hashes", "--frozen"]
    exported = subprocess.run(  # nosec B603
        command,
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert exported == (EXPERIMENTS / "requirements.txt").read_text()


def test_requirements_are_fully_pinned():
    """requirements.txt pins every package exactly, so pip installs what was tested."""
    for line in (EXPERIMENTS / "requirements.txt").read_text().splitlines():
        if line and not line.startswith(("#", " ")):
            assert "==" in line, line


def test_contents():
    """The archive takes the script, its data, requirements.txt and the README, and nothing else."""
    assert set(build.CONTENTS) == {"README.md", "make_figures.py", "requirements.txt", "data/sp500_pct_returns.parquet"}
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
        assert not [name for name in zf.namelist() if "__MACOSX" in name or name.endswith(".lock")]


@pytest.mark.parametrize("name", ["__MACOSX/make_figures.py", "make_figures.py.lock", ".DS_Store"])
def test_forbidden_names(tmp_path, name):
    """Names that do not belong in a replication archive are refused."""
    with pytest.raises(ValueError, match="forbidden"):
        build.write_archive({name: EXPERIMENTS / "README.md"}, tmp_path / "x.zip")
