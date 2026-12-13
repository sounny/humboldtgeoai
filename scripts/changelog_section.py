"""Print one version's section from CHANGELOG.md (used by the release workflow).

Usage:
    python scripts/changelog_section.py 0.9.0
    python scripts/changelog_section.py v0.9.0 --changelog path/to/CHANGELOG.md

Exits 1 when the section is missing or empty, so a tag without release notes fails the release.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
HEADING = re.compile(r"^## (?:\[(?P<name>[^\]]+)\])?")


def extract_section(text: str, version: str) -> Optional[str]:
    """Return the body under ``## [version]`` up to the next ``## [`` heading, or None if absent."""
    wanted = version.lstrip("v")
    body: List[str] = []
    inside = False
    for line in text.splitlines():
        match = HEADING.match(line)
        if match:
            if inside:
                break
            inside = match.group("name") == wanted  # None for headings without brackets
            continue
        if inside:
            if re.match(r"^\[[^\]]+\]: ", line):
                continue
            body.append(line)
    if not inside:
        return None
    return "\n".join(body).strip() + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("version", help="Version such as 0.9.0 or v0.9.0")
    parser.add_argument("--changelog", default=str(REPO_ROOT / "CHANGELOG.md"))
    args = parser.parse_args(argv)
    text = Path(args.changelog).read_text(encoding="utf-8")
    section = extract_section(text, args.version)
    if section is None or not section.strip():
        sys.stderr.write(f"No release notes for {args.version} in {args.changelog}\n")
        return 1
    sys.stdout.write(section)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
