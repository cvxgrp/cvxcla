# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Build the replication archive for the cvxcla paper.

    uv run experiments/build_replication.py

Writes ``dist/cvxcla-replication.zip`` from an explicit list of files (the script,
its data and a README), each at the archive root. The script declares its
dependencies in its inline (PEP 723) metadata, ``cvxcla`` pinned to a release
among them, so ``uv run make_figures.py`` needs nothing else. Nothing else goes in:
no lock or requirements files, no ``__MACOSX`` or ``.DS_Store``, no caches. Entries
are sorted and stamped with a fixed date, so the same files give a byte-identical
archive.

The archive is built from committed files only: the step refuses to run while any
of them differs from ``HEAD``, so the archive always matches a commit.
"""

from __future__ import annotations

import subprocess  # nosec B404 - runs git with fixed arguments
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARCHIVE = ROOT / "dist" / "cvxcla-replication.zip"

#: Archive name -> source file. The only files that go into the archive.
CONTENTS: dict[str, Path] = {
    "README.md": HERE / "README.md",
    "make_figures.py": HERE / "make_figures.py",
    "data/sp500_pct_returns.parquet": HERE / "data" / "sp500_pct_returns.parquet",
}

#: Names that must never appear in the archive.
FORBIDDEN = ("__MACOSX", ".DS_Store", "__pycache__", ".lock", ".pyc", ".ipynb_checkpoints", "requirements")

#: The fixed timestamp of every entry (the earliest a zip file can record).
EPOCH = (1980, 1, 1, 0, 0, 0)


def _run(*args: str) -> str:
    """Run a command from the repository root and return its standard output."""
    return subprocess.run(args, cwd=ROOT, check=True, capture_output=True, text=True).stdout  # noqa: S603  # nosec B603


def check_committed(paths: list[Path]) -> None:
    """Refuse files that are untracked or differ from ``HEAD``.

    Raises:
        SystemExit: Naming the files that are not committed.
    """
    relative = [str(path.relative_to(ROOT)) for path in paths]
    tracked = set(_run("git", "ls-files", "--", *relative).splitlines())
    changed = _run("git", "status", "--porcelain", "--", *relative).splitlines()
    missing = [path for path in relative if path not in tracked]
    if missing or changed:
        details = "\n".join([*(f"  untracked: {path}" for path in missing), *(f"  {line}" for line in changed)])
        sys.exit(f"Commit these files before building the archive:\n{details}")


def write_archive(contents: dict[str, Path], archive: Path) -> list[str]:
    """Write ``contents`` to a deterministic zip archive and check what went in.

    Args:
        contents: Archive name -> source file.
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
            zf.writestr(info, contents[name].read_bytes())
    with zipfile.ZipFile(archive) as zf:
        names = sorted(zf.namelist())
    if names != sorted(contents):
        msg = f"the archive holds {names}, expected {sorted(contents)}"
        raise ValueError(msg)
    return names


def main() -> None:
    """Write the archive from committed files."""
    check_committed(list(CONTENTS.values()))
    names = write_archive(CONTENTS, ARCHIVE)
    print(f"Wrote {ARCHIVE.relative_to(ROOT)}:")
    for name in names:
        print(f"  {name}")


if __name__ == "__main__":
    main()
