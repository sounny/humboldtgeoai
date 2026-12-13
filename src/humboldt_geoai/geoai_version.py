"""Single runtime source for the package version.

``pyproject.toml`` is the only place the version is written. At runtime:

1. In a source checkout (``pyproject.toml`` two levels above this package, at the repository root) the version is
   read from it, so an
   editable install never reports stale metadata after a version bump.
2. Otherwise the installed distribution metadata (``importlib.metadata``) is used.
3. If neither is available the sentinel ``UNKNOWN_VERSION`` is returned.
"""

from __future__ import annotations

import re
from importlib import metadata
from pathlib import Path
from typing import Optional

DISTRIBUTION_NAME = "humboldt-geoai"
UNKNOWN_VERSION = "0.0.0+unknown"

_PYPROJECT_PATH = Path(__file__).resolve().parents[2] / "pyproject.toml"
_VERSION_RE = re.compile(r'^version\s*=\s*"([^"]+)"', re.MULTILINE)


def read_pyproject_version(path: Optional[Path] = None) -> Optional[str]:
    """Return the ``[project] version`` string from ``pyproject.toml`` or None when unavailable."""
    target = path or _PYPROJECT_PATH
    try:
        text = target.read_text(encoding="utf-8")
    except OSError:
        return None
    match = _VERSION_RE.search(text)
    return match.group(1) if match else None


def get_version() -> str:
    """Return the package version (see module docstring for the lookup order)."""
    from_source = read_pyproject_version()
    if from_source:
        return from_source
    try:
        return metadata.version(DISTRIBUTION_NAME)
    except metadata.PackageNotFoundError:
        return UNKNOWN_VERSION


__version__ = get_version()
