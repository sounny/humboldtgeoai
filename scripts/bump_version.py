"""Change the project version in one step.

Usage:
    python scripts/bump_version.py 0.9.0
    python scripts/bump_version.py patch|minor|major
    python scripts/bump_version.py 0.9.0 --dry-run

Edits ``pyproject.toml`` (the only place a version is written by hand), then regenerates every
derived artifact and rewrites the stated version / tool count in the docs and web pages. Add the
CHANGELOG entry for the new version yourself.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from humboldt_geoai.geoai_version import read_pyproject_version

_SEMVER = re.compile(r"^\d+\.\d+\.\d+$")
_PYPROJECT_VERSION = re.compile(r'^(version\s*=\s*")[^"]+(")', re.MULTILINE)


def next_version(current: str, request: str) -> str:
    """Resolve ``request`` (an explicit X.Y.Z or patch/minor/major) against ``current``."""
    if _SEMVER.match(request):
        return request
    if request not in {"patch", "minor", "major"}:
        raise ValueError(f"Expected X.Y.Z or patch|minor|major, got {request!r}")
    if not _SEMVER.match(current):
        raise ValueError(f"Cannot bump non-semver version {current!r}; pass an explicit X.Y.Z")
    major, minor, patch = (int(part) for part in current.split("."))
    if request == "major":
        return f"{major + 1}.0.0"
    if request == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def set_pyproject_version(root: Path, new_version: str) -> None:
    path = root / "pyproject.toml"
    text = path.read_text(encoding="utf-8")
    updated, count = _PYPROJECT_VERSION.subn(lambda m: m.group(1) + new_version + m.group(2), text, count=1)
    if count != 1:
        raise RuntimeError("Could not find the version line in pyproject.toml")
    path.write_text(updated, encoding="utf-8")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Bump the project version and regenerate derived docs.")
    parser.add_argument("version", help="New version (X.Y.Z) or one of patch, minor, major.")
    parser.add_argument("--dry-run", action="store_true", help="Print the new version without writing anything.")
    args = parser.parse_args(argv)

    current = read_pyproject_version()
    if not current:
        print("Could not read the current version from pyproject.toml", file=sys.stderr)
        return 1
    try:
        new_version = next_version(current, args.version)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(f"{current} -> {new_version}")
    if args.dry_run:
        return 0

    set_pyproject_version(REPO_ROOT, new_version)
    from scripts import generate_tools_md

    sys.argv = ["generate_tools_md.py"]
    status = generate_tools_md.main()
    print("Done. Add a CHANGELOG.md entry, then reinstall (pip install -e .) to refresh package metadata.")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
