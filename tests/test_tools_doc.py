"""Tests ensuring TOOLS.md matches tool_registry and every offline example runs."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import tool_registry  # noqa: E402
from scripts import generate_tools_md  # noqa: E402


def test_tools_md_covers_all_registered_tools():
    reg = tool_registry.create_registry()
    tools_md = (REPO_ROOT / "TOOLS.md").read_text(encoding="utf-8")
    for name in reg.list_tool_names():
        assert f"### {name}" in tools_md, f"Missing heading '### {name}' in TOOLS.md"
        assert name in generate_tools_md.EXAMPLES, f"Missing EXAMPLES entry for {name}"
        assert name in generate_tools_md.CATEGORIES, f"Missing CATEGORIES entry for {name}"


def test_generate_tools_md_check_passes():
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "generate_tools_md.py"), "--check"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr or res.stdout


@pytest.mark.parametrize(
    "tool_name",
    [
        name
        for name, ex in generate_tools_md.EXAMPLES.items()
        if name not in generate_tools_md.NEEDS_INTERNET and ("args" in ex or "args_file" in ex)
    ],
)
def test_offline_tool_examples_execute_cleanly(tool_name, monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    reg = tool_registry.create_registry()
    ex = generate_tools_md.EXAMPLES[tool_name]
    if "args_file" in ex:
        args = json.loads((REPO_ROOT / ex["args_file"]).read_text(encoding="utf-8"))
    else:
        args = dict(ex["args"])

    result = reg.invoke(tool_name, args)
    assert result is not None and len(result.strip()) > 0
    assert not result.startswith("Error running "), result
    if result.lstrip().startswith("{"):
        parsed = json.loads(result)
        if isinstance(parsed, dict):
            assert "error" not in parsed, f"{tool_name} returned error: {parsed}"
