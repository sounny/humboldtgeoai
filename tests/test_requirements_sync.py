"""requirements.txt only mirrors pyproject.toml, so the two must list the same packages."""

from __future__ import annotations

import re
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[1]


def _normalize(spec: str) -> str:
    return re.sub(r"\s+", "", spec.split(";")[0])


def test_requirements_txt_mirrors_core_plus_all_extra():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    expected = {_normalize(dep) for dep in project["dependencies"]}
    expected |= {_normalize(dep) for dep in project["optional-dependencies"]["all"]}
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    actual = {_normalize(line.split("#")[0]) for line in lines if line.split("#")[0].strip()}
    assert actual == expected
