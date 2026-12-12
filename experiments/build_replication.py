# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Build the replication archive for the cvxcla paper.

    uv run experiments/build_replication.py

Three steps, all reproducible:

1. Regenerate ``experiments/requirements.txt`` from the inline (PEP 723) metadata
   of ``make_figures.py``: ``uv lock --script`` resolves it into
   ``make_figures.py.lock``, and ``uv export`` writes that resolution as a plain
   requirements file, so a reader can ``pip install -r requirements.txt`` without
   uv. ``cvxcla`` is not pinned there: the script takes it from this repository,
   which the export writes as ``-e ../``.
2. Build a wheel of the repository's ``cvxcla``. The archive has no repository to
   point ``-e ../`` at, so it carries this wheel instead, and its
   ``requirements.txt`` installs it in place of ``-e ../``.
3. Write ``dist/cvxcla-replication.zip``: the script, its data, the README, that
   ``requirements.txt`` and the wheel, each at the archive root. Nothing else goes
   in: no lock files, no ``__MACOSX`` or ``.DS_Store``, no caches. Entries are
   sorted and stamped with a fixed date, so the same inputs give a byte-identical
   archive.

The archive is built from committed files only: the steps refuse to run while the
archived files, the package source in ``src/`` or ``pyproject.toml`` differ from
``HEAD``. The wheel's version then names that commit, so the archive always matches
one.
"""

from __future__ import annotations

import subprocess  # nosec B404 - runs git and uv with fixed arguments
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCRIPT = HERE / "make_figures.py"
REQUIREMENTS = HERE / "requirements.txt"
ARCHIVE = ROOT / "dist" / "cvxcla-replication.zip"

#: How ``uv export`` writes the repository's cvxcla in ``requirements.txt``.
LOCAL_CVXCLA = "-e ../"

#: How ``uv export`` may write it on Windows; normalised to :data:`LOCAL_CVXCLA`.
WINDOWS_CVXCLA = ("-e ..", "-e ..\\")

#: Archive name -> source file, for the files copied into the archive as they are.
#: ``requirements.txt`` and the cvxcla wheel are added by :func:`main`.
FILES: dict[str, Path] = {
    "README.md": HERE / "README.md",
    "make_figures.py": SCRIPT,
    "data/sp500_pct_returns.parquet": HERE / "data" / "sp500_pct_returns.parquet",
}

#: Paths besides :data:`FILES` that must be committed: the wheel is built from them.
PACKAGE = ("src", "pyproject.toml", "experiments/requirements.txt", "experiments/make_figures.py.lock")

#: Names that must never appear in the archive.
FORBIDDEN = ("__MACOSX", ".DS_Store", "__pycache__", ".lock", ".pyc", ".ipynb_checkpoints")

#: The fixed timestamp of every entry (the earliest a zip file can record).
EPOCH = (1980, 1, 1, 0, 0, 0)


def _run(*args: str) -> str:
    """Run a command from the repository root and return its standard output."""
    return subprocess.run(args, cwd=ROOT, check=True, capture_output=True, text=True).stdout  # noqa: S603  # nosec B603


def export_requirements() -> str:
    """Return the export of ``make_figures.py.lock`` as requirements, the same on every OS.

    On Windows ``uv export`` writes the repository's cvxcla as ``-e ..``; it is
    written as :data:`LOCAL_CVXCLA` here, so ``requirements.txt`` does not depend
    on where it was generated.
    """
    script = SCRIPT.relative_to(ROOT).as_posix()
    exported = _run("uv", "export", "--script", script, "--format", "requirements-txt", "--no-hashes", "--frozen")
    lines = exported.splitlines(keepends=True)
    return "".join(f"{LOCAL_CVXCLA}\n" if line.rstrip("\r\n") in WINDOWS_CVXCLA else line for line in lines)


def write_requirements() -> None:
    """Lock the script's dependencies and export the lock as ``requirements.txt``."""
    _run("uv", "lock", "--script", SCRIPT.relative_to(ROOT).as_posix())
    REQUIREMENTS.write_text(export_requirements())


def check_committed(files: list[Path], also: tuple[str, ...] = PACKAGE) -> None:
    """Refuse files that are untracked, and any of them or of ``also`` that differs from ``HEAD``.

    Args:
        files: Files that must be tracked and unchanged.
        also: Further paths (files or directories, relative to the repository) that
            must be unchanged.

    Raises:
        SystemExit: Naming what is not committed.
    """
    relative = [str(path.relative_to(ROOT)) for path in files]
    tracked = set(_run("git", "ls-files", "--", *relative).splitlines())
    changed = _run("git", "status", "--porcelain", "--", *relative, *also).splitlines()
    missing = [path for path in relative if path not in tracked]
    if missing or changed:
        details = "\n".join([*(f"  untracked: {path}" for path in missing), *(f"  {line}" for line in changed)])
        sys.exit(f"Commit these files before building the archive:\n{details}")


def build_wheel(out_dir: Path) -> Path:
    """Build a wheel of the repository's cvxcla into ``out_dir`` and return its path."""
    _run("uv", "build", "--wheel", "--out-dir", str(out_dir))
    (wheel,) = out_dir.glob("cvxcla-*.whl")
    return wheel


def archive_requirements(requirements: str, wheel: str) -> bytes:
    """Return ``requirements`` with the repository's cvxcla replaced by the wheel shipped beside it.

    Args:
        requirements: The text of ``experiments/requirements.txt``.
        wheel: The wheel's file name, at the archive root.

    Returns:
        The archive's ``requirements.txt``.

    Raises:
        ValueError: If ``requirements`` does not hold the line ``-e ../`` exactly once.
    """
    lines = requirements.splitlines(keepends=True)
    hits = [i for i, line in enumerate(lines) if line.rstrip("\n") == LOCAL_CVXCLA]
    if len(hits) != 1:
        msg = f"expected the line {LOCAL_CVXCLA!r} once in requirements.txt, found it {len(hits)} times"
        raise ValueError(msg)
    lines[hits[0]] = f"./{wheel}\n"
    return "".join(lines).encode()


def write_archive(contents: dict[str, Path | bytes], archive: Path) -> list[str]:
    """Write ``contents`` to a deterministic zip archive and check what went in.

    Args:
        contents: Archive name -> source file, or the entry's bytes.
        archive: Path of the zip file to write.

    Returns:
        The names of the archive's entries, sorted.

    Raises:
        ValueError: If a name is forbidden, or the archive holds anything but ``contents``.
    """
    bad = [name for name in contents if any(part in name for part in FORBIDDEN)]
    if bad:
        msg = f"forbidden names in the archive: {bad}"
        raise ValueError(msg)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(contents):
            info = zipfile.ZipInfo(name, date_time=EPOCH)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            source = contents[name]
            zf.writestr(info, source if isinstance(source, bytes) else source.read_bytes())
    with zipfile.ZipFile(archive) as zf:
        names = sorted(zf.namelist())
    if names != sorted(contents):
        msg = f"the archive holds {names}, expected {sorted(contents)}"
        raise ValueError(msg)
    return names


def main() -> None:
    """Regenerate ``requirements.txt``, build the wheel, then write the archive from committed files."""
    write_requirements()
    check_committed(list(FILES.values()))
    with tempfile.TemporaryDirectory() as tmp:
        wheel = build_wheel(Path(tmp))
        contents: dict[str, Path | bytes] = dict(FILES)
        contents["requirements.txt"] = archive_requirements(REQUIREMENTS.read_text(), wheel.name)
        contents[wheel.name] = wheel
        names = write_archive(contents, ARCHIVE)
    print(f"Wrote {ARCHIVE.relative_to(ROOT)}:")
    for name in names:
        print(f"  {name}")


if __name__ == "__main__":
    main()
