"""Docs, changelog and release workflow stay consistent with the code."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from humboldt_geoai.geoai_version import read_pyproject_version
from humboldt_geoai.mcp_profiles import CORE_TOOLS, META_TOOLS
from scripts.changelog_section import extract_section

CHANGELOG = REPO_ROOT / "CHANGELOG.md"
PROSE_FILES = [
    REPO_ROOT / "README.md",
    REPO_ROOT / "AGENTS.md",
    REPO_ROOT / "CHANGELOG.md",
    REPO_ROOT / "CONTRIBUTING.md",
    REPO_ROOT / "SECURITY.md",
    *sorted((REPO_ROOT / "docs").glob("*.md")),
]
MARKDOWN_WITH_LINKS = [REPO_ROOT / "README.md", *sorted((REPO_ROOT / "docs").glob("*.md"))]


def _version_key(text: str) -> tuple:
    return tuple(int(part) for part in text.split("."))


def test_changelog_versions_are_backfilled_and_descending():
    names = re.findall(r"^## \[([^\]]+)\]", CHANGELOG.read_text(encoding="utf-8"), re.MULTILINE)
    assert names[0] == "Unreleased"
    versions = names[1:]
    for expected in ("0.9.0", "0.8.0", "0.7.0", "0.6.0", "0.5.0", "0.4.0"):
        assert expected in versions
    assert versions == sorted(versions, key=_version_key, reverse=True)


def test_current_version_has_release_notes():
    version = read_pyproject_version()
    section = extract_section(CHANGELOG.read_text(encoding="utf-8"), version)
    assert section and section.strip(), f"CHANGELOG.md has no section for {version}"


def test_extract_section_stops_at_next_heading_and_handles_prefix():
    text = (
        "# Changelog\n\n## [Unreleased]\n\n## [1.1.0] - 2030-01-01\n\n### Added\n- b\n\n"
        "## [1.0.0] - 2029-01-01\n\n- a\n\n## Before 1.0.0\n\n- old\n\n[1.0.0]: https://example.test\n"
    )
    assert extract_section(text, "v1.1.0") == "### Added\n- b\n"
    assert extract_section(text, "1.0.0") == "- a\n"
    assert extract_section(text, "2.0.0") is None
    assert extract_section(text, "Unreleased").strip() == ""


def test_changelog_section_script_fails_on_unknown_version():
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "changelog_section.py"), "99.0.0"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "No release notes" in result.stderr


@pytest.mark.parametrize("path", PROSE_FILES, ids=lambda p: p.name)
def test_no_em_dashes_in_prose(path):
    assert "\u2014" not in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("path", MARKDOWN_WITH_LINKS, ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_relative_markdown_links_resolve(path):
    text = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.DOTALL)
    broken = []
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if re.match(r"^[a-z][a-z0-9+.-]*:", target) or target.startswith("#"):
            continue
        file_part = target.split("#", 1)[0]
        if file_part and not (path.parent / file_part).exists():
            broken.append(target)
    assert not broken, f"{path.name} links to missing files: {broken}"


def test_docs_index_links_every_doc_page():
    index = (REPO_ROOT / "docs" / "index.md").read_text(encoding="utf-8")
    for page in ("architecture.md", "mcp.md", "writing-a-tool.md", "WORKBENCH_GUIDE.md"):
        assert page in index


def test_mcp_guide_core_tool_count_matches_the_code():
    guide = (REPO_ROOT / "docs" / "mcp.md").read_text(encoding="utf-8")
    assert f"you should see {len(CORE_TOOLS) + len(META_TOOLS)} tools" in guide
    assert f"{len(CORE_TOOLS)} flagship tools" in guide


def test_tutorial_plugin_runs_through_the_cli(tmp_path):
    tutorial = (REPO_ROOT / "docs" / "writing-a-tool.md").read_text(encoding="utf-8")
    code = re.search(r"```python\n(.*?)```", tutorial, re.DOTALL).group(1)
    assert len(code.strip().splitlines()) <= 15
    (tmp_path / "my_tools.py").write_text(code, encoding="utf-8")
    env = {
        **os.environ,
        "GEOAI_PLUGIN_MODULES": "my_tools",
        "PYTHONPATH": os.pathsep.join([str(tmp_path), str(REPO_ROOT / "src")]),
    }
    result = subprocess.run(
        [sys.executable, "-m", "humboldt_geoai.geoai_cli", "run-tool", "hectares_to_acres", "--arg", "hectares=2"],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(tmp_path),
    )
    assert result.returncode == 0, result.stderr
    assert '"acres": 4.9421' in result.stdout


def test_release_workflow_builds_from_tags_and_does_not_publish():
    workflow = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert re.search(r'tags:\s*\n\s*-\s*"v\*"', workflow)
    assert "scripts/changelog_section.py" in workflow
    assert "python -m build" in workflow
    assert "gh release create" in workflow
    assert "contents: write" in workflow
    assert "uses: ./.github/workflows/tests.yml" in workflow
    assert "pypa/gh-action-pypi-publish" not in workflow
    assert "twine upload" not in workflow
