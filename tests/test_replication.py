"""The replication material: requirements.txt matches the script, and the archive is clean."""

from __future__ import annotations

import importlib.util
import re
import shutil
import tomllib
import zipfile
from pathlib import Path

import pytest

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"


def _load_builder():
    """Import ``experiments/build_replication.py`` as a module."""
    spec = importlib.util.spec_from_file_location("build_replication", EXPERIMENTS / "build_replication.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build = _load_builder()


def _metadata() -> dict:
    """Return the inline (PEP 723) metadata of ``make_figures.py``."""
    text = (EXPERIMENTS / "make_figures.py").read_text()
    block = re.search(r"^# /// script\n(.*?)^# ///$", text, re.S | re.M).group(1)
    # PEP 723: each line loses exactly one prefix, "# " or (on an empty line) "#".
    return tomllib.loads("\n".join(line[2:] if line.startswith("# ") else line[1:] for line in block.splitlines()))


def _script_pins() -> dict[str, str]:
    """Return ``{package: version}`` for the dependencies the script pins (all but cvxcla)."""
    return dict(dep.split("==") for dep in _metadata()["dependencies"] if dep != "cvxcla")


def _requirements() -> dict[str, set[str]]:
    """Return ``{package: versions}`` from ``requirements.txt`` (a package may differ by platform)."""
    pins: dict[str, set[str]] = {}
    for line in (EXPERIMENTS / "requirements.txt").read_text().splitlines():
        if line and not line.startswith(("#", " ")) and line != build.LOCAL_CVXCLA:
            name, version = line.split(";")[0].strip().split("==")
            pins.setdefault(name.lower(), set()).add(version)
    return pins


def test_windows_export_is_normalised(monkeypatch):
    """On Windows, uv writes the local cvxcla as ``-e ..``; requirements.txt always holds ``-e ../``."""
    for line in build.WINDOWS_CVXCLA:
        monkeypatch.setattr(build, "_run", lambda *args, line=line: f"# head\n{line}\nnumpy==2.4.6\n")
        assert build.export_requirements() == "# head\n-e ../\nnumpy==2.4.6\n"


def test_cvxcla_comes_from_the_repository():
    """The script takes cvxcla from this repository, unpinned, not from a release."""
    metadata = _metadata()
    assert "cvxcla" in metadata["dependencies"]
    assert metadata["tool"]["uv"]["sources"]["cvxcla"] == {"path": "..", "editable": True}
    assert build.LOCAL_CVXCLA in (EXPERIMENTS / "requirements.txt").read_text().splitlines()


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
    fails here; ``uv run experiments/build_replication.py`` regenerates both.
    """
    assert build.export_requirements() == (EXPERIMENTS / "requirements.txt").read_text()


def test_requirements_are_fully_pinned():
    """requirements.txt pins every package but the repository's cvxcla exactly."""
    for line in (EXPERIMENTS / "requirements.txt").read_text().splitlines():
        if line and not line.startswith(("#", " ")) and line != build.LOCAL_CVXCLA:
            assert "==" in line, line


def test_files():
    """The archive copies the script, its data and the README; requirements and the wheel are generated."""
    assert set(build.FILES) == {"README.md", "make_figures.py", "data/sp500_pct_returns.parquet"}
    assert all(path.is_file() for path in build.FILES.values())


def test_archive_requirements_install_the_wheel():
    """In the archive, the repository's cvxcla is replaced by the wheel shipped beside it."""
    requirements = (EXPERIMENTS / "requirements.txt").read_text()
    shipped = build.archive_requirements(requirements, "cvxcla-9.9-py3-none-any.whl").decode()
    assert build.LOCAL_CVXCLA not in shipped.splitlines()
    assert "./cvxcla-9.9-py3-none-any.whl" in shipped.splitlines()
    assert len(shipped.splitlines()) == len(requirements.splitlines())
    with pytest.raises(ValueError, match="found it 0 times"):
        build.archive_requirements("numpy==2.4.6\n", "cvxcla.whl")


def test_archive_holds_exactly_its_contents(tmp_path):
    """The written archive has one entry per file or blob, and is byte-identical when rebuilt."""
    contents = dict(build.FILES) | {"requirements.txt": b"numpy==2.4.6\n"}
    first, second = tmp_path / "a.zip", tmp_path / "b.zip"
    names = build.write_archive(contents, first)
    build.write_archive(contents, second)
    assert names == sorted(contents)
    assert first.read_bytes() == second.read_bytes()
    with zipfile.ZipFile(first) as zf:
        assert zf.read("make_figures.py") == (EXPERIMENTS / "make_figures.py").read_bytes()
        assert zf.read("requirements.txt") == b"numpy==2.4.6\n"


@pytest.mark.parametrize("name", ["__MACOSX/make_figures.py", "make_figures.py.lock", ".DS_Store"])
def test_forbidden_names(tmp_path, name):
    """Names that do not belong in a replication archive are refused."""
    with pytest.raises(ValueError, match="forbidden"):
        build.write_archive({name: EXPERIMENTS / "README.md"}, tmp_path / "x.zip")
