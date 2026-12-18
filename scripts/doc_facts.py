"""Verify (and rewrite) the version and tool count that docs and web pages state.

Two numbers appear in many hand-written places: the package version and the number of registered
tools. Both have exactly one source:

* version: ``pyproject.toml`` (read through ``geoai_version``)
* tool count and category count: the live registry (``tool_registry.create_registry()``)

``find_drift`` reports every stale statement; ``apply_facts`` rewrites them in place. The category
bullets in README.md (``...): 11 tools (...)``) are per-category counts, not totals, and are skipped.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Pattern, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from humboldt_geoai.geoai_version import read_pyproject_version

TEXT_FILES: Tuple[str, ...] = (
    "README.md",
    "index.html",
    "reference.html",
    "workbench.html",
    "guide.html",
    "docs/WORKBENCH_GUIDE.md",
    "assets/workbench-agent.js",
    "assets/workbench-help.js",
    "pyproject.toml",
)

MANIFEST_FILE = "manifest.json"

_BOUNDARY = r"(?<![\w.\-/])"
_TOOL_COUNT_PATTERNS: Tuple[Pattern[str], ...] = (
    re.compile(
        _BOUNDARY + r"(?<!\): )(\d{2,3})(?=(?:\s|%20)+(?:Python\s+|GIS\s+)?[Tt]ools?\b)"
    ),
    re.compile(r"Local Python \((\d{2,3})\)"),
    re.compile(_BOUNDARY + r"(\d{2,3})(?=\s+open GIS/RS tools)"),
    # Hyphenated totals ("150-Tool Runner", "the 150-tool harness"): every such phrase in the
    # governed files names the registry size, never a per-category count.
    re.compile(_BOUNDARY + r"(\d{2,3})(?=-(?:Tool|tool)\b)"),
    # Hand-written prose totals on the landing page and workbench meta tags.
    re.compile(_BOUNDARY + r"(\d{2,3})(?=\s+geospatial and remote sensing tools\b)"),
    re.compile(_BOUNDARY + r"(\d{2,3})(?=\s+Python/MCP harness tools\b)"),
    re.compile(_BOUNDARY + r"(\d{2,3})(?=\s+JSON-schema methods\b)"),
    re.compile(_BOUNDARY + r"(\d{2,3})(?=\s+Humboldt Python tools\b)"),
    re.compile(r"(?<=of )(\d{2,3})(?=\s+Registered Geospatial Tools\b)"),
    re.compile(r"(?<=all )(\d{2,3})(?=\s+registered tools\b)"),
    # The workbench runner's "All N Toolboxes (COUNT)" filter option.
    re.compile(r"All \d{1,2} Toolboxes \((\d{2,3})\)"),
    # README prose and the shields.io tool-reference badge (URL-encoded, hyphen before the count).
    re.compile(_BOUNDARY + r"(\d{2,3})(?=\s+open-source GIS\b)"),
    re.compile(r"(?<=all )(\d{2,3})(?=\s+schemas\b)"),
    re.compile(r"Tool%20Reference-(\d{2,3})%20Tools"),
)
_CATEGORY_COUNT_PATTERN = re.compile(_BOUNDARY + r"(\d{1,2})(?=\s+(?:categories|toolboxes)\b)")
# Unprefixed 0.x.y literals, plus any X.Y.Z written as "vX.Y.Z" or "version X.Y.Z". Bare 1.x.y numbers are
# not matched on their own because CDN pins (leaflet 1.9.4) and SVG path data look the same.
_VERSION_PATTERNS: Tuple[Pattern[str], ...] = (
    re.compile(r"(?<![\w.\-/])v?(0\.\d+\.\d+)(?![\w.])"),
    re.compile(r"(?<![\w.\-/@])v(\d+\.\d+\.\d+)(?![\w.])"),
    re.compile(r"[Vv]ersion\W{1,3}(\d+\.\d+\.\d+)(?![\w.])"),
)


@dataclass(frozen=True)
class Facts:
    version: str
    tool_count: int
    category_count: int


@dataclass(frozen=True)
class Drift:
    path: str
    line: int
    kind: str
    found: str
    expected: str

    def render(self) -> str:
        return f"{self.path}:{self.line}: {self.kind} says {self.found!r}, expected {self.expected!r}"


def load_facts() -> Facts:
    """Read the version from pyproject.toml and the counts from the live registry."""
    from scripts import generate_tools_md
    from humboldt_geoai.tool_registry import create_registry

    version = read_pyproject_version()
    if not version:
        raise RuntimeError("Could not read the version from pyproject.toml")
    tool_count = len(create_registry().list_tool_names())
    return Facts(version, tool_count, len(generate_tools_md.CATEGORY_ORDER))


def _rules(facts: Facts) -> List[Tuple[str, Tuple[Pattern[str], ...], str]]:
    return [
        ("tool count", _TOOL_COUNT_PATTERNS, str(facts.tool_count)),
        ("category count", (_CATEGORY_COUNT_PATTERN,), str(facts.category_count)),
        ("version", _VERSION_PATTERNS, facts.version),
    ]


def _scan_text(rel_path: str, text: str, facts: Facts, skip_version: bool = False) -> List[Drift]:
    drifts: List[Drift] = []
    for kind, patterns, expected in _rules(facts):
        if skip_version and kind == "version":
            continue
        for pattern in patterns:
            for match in pattern.finditer(text):
                if match.group(1) != expected:
                    line = text.count("\n", 0, match.start(1)) + 1
                    drift = Drift(rel_path, line, kind, match.group(1), expected)
                    if drift not in drifts:
                        drifts.append(drift)
    return drifts


def _scan_manifest(root: Path, facts: Facts) -> List[Drift]:
    path = root / MANIFEST_FILE
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    found = str(data.get("version", ""))
    if found == facts.version:
        return []
    return [Drift(MANIFEST_FILE, 1, "version", found, facts.version)]


def find_drift(root: Optional[Path] = None, facts: Optional[Facts] = None) -> List[Drift]:
    """Return every place under ``root`` whose stated version or tool count is stale."""
    root = root or REPO_ROOT
    facts = facts or load_facts()
    drifts: List[Drift] = []
    for rel in TEXT_FILES:
        path = root / rel
        if not path.is_file():
            drifts.append(Drift(rel, 0, "missing file", "absent", "present"))
            continue
        text = path.read_text(encoding="utf-8")
        # pyproject.toml owns the version, so only its description is checked for counts.
        drifts.extend(_scan_text(rel, text, facts, skip_version=rel == "pyproject.toml"))
    drifts.extend(_scan_manifest(root, facts))
    return drifts


def _replace_group1(match: "re.Match[str]", replacement: str) -> str:
    start = match.start(1) - match.start(0)
    end = match.end(1) - match.start(0)
    return match.group(0)[:start] + replacement + match.group(0)[end:]


def _rewrite(text: str, facts: Facts, skip_version: bool) -> str:
    for kind, patterns, expected in _rules(facts):
        if skip_version and kind == "version":
            continue
        for pattern in patterns:
            text = pattern.sub(lambda m, e=expected: _replace_group1(m, e), text)
    return text


def apply_facts(root: Optional[Path] = None, facts: Optional[Facts] = None) -> List[str]:
    """Rewrite stale version and count statements in place; return the paths that changed."""
    root = root or REPO_ROOT
    facts = facts or load_facts()
    changed: List[str] = []
    for rel in TEXT_FILES:
        path = root / rel
        if not path.is_file():
            continue
        original = path.read_text(encoding="utf-8")
        updated = _rewrite(original, facts, skip_version=rel == "pyproject.toml")
        if updated != original:
            path.write_text(updated, encoding="utf-8")
            changed.append(rel)
    manifest = root / MANIFEST_FILE
    if manifest.is_file():
        raw = manifest.read_text(encoding="utf-8")
        data: Dict[str, object] = json.loads(raw)
        if data.get("version") != facts.version:
            updated_raw = re.sub(
                r'("version"\s*:\s*")[^"]*(")', lambda m: m.group(1) + facts.version + m.group(2), raw, count=1
            )
            manifest.write_text(updated_raw, encoding="utf-8")
            changed.append(MANIFEST_FILE)
    return changed
