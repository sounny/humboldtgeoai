"""One source of truth for the version (pyproject.toml) and the tool count (the live registry)."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from humboldt_geoai import geoai_version
from humboldt_geoai import mcp_server
from humboldt_geoai import tool_registry
from humboldt_geoai import workbench_server
from scripts import bump_version, doc_facts, generate_tools_md

FACTS = doc_facts.Facts(version="9.8.7", tool_count=138, category_count=14)


@pytest.fixture()
def doc_tree(tmp_path: Path) -> Path:
    """A scratch copy of just the files the drift check reads."""
    for rel in (*doc_facts.TEXT_FILES, doc_facts.MANIFEST_FILE):
        dest = tmp_path / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO_ROOT / rel, dest)
    return tmp_path


def _pyproject_version() -> str:
    text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for line in text.splitlines():
        if line.startswith("version"):
            return line.split('"')[1]
    raise AssertionError("no version in pyproject.toml")


def test_runtime_version_matches_pyproject():
    assert geoai_version.get_version() == _pyproject_version()
    assert mcp_server.SERVER_VERSION == _pyproject_version()


def test_version_falls_back_to_installed_metadata(monkeypatch, tmp_path):
    monkeypatch.setattr(geoai_version, "_PYPROJECT_PATH", tmp_path / "missing.toml")
    monkeypatch.setattr(geoai_version.metadata, "version", lambda name: "4.5.6")
    assert geoai_version.get_version() == "4.5.6"


def test_version_sentinel_when_nothing_is_available(monkeypatch, tmp_path):
    def _raise(name):
        raise geoai_version.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(geoai_version, "_PYPROJECT_PATH", tmp_path / "missing.toml")
    monkeypatch.setattr(geoai_version.metadata, "version", _raise)
    assert geoai_version.get_version() == geoai_version.UNKNOWN_VERSION


def test_mcp_initialize_reports_live_version_and_tool_count():
    server = mcp_server.HumboldtMCPServer()
    response = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert response is not None
    result = response["result"]
    assert result["serverInfo"]["version"] == _pyproject_version()
    count = len(server.registry.list_tool_names())
    assert f"provides {count} open geospatial tools" in result["instructions"]


def test_mcp_instructions_follow_registry_size():
    registry = tool_registry.ToolRegistry()
    registry.register_tool(
        name="only_tool",
        description="x",
        parameters={"type": "object", "properties": {}},
        handler=lambda **_: "ok",
    )
    server = mcp_server.HumboldtMCPServer(registry=registry)
    response = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert "provides 1 open geospatial tools" in response["result"]["instructions"]


def test_health_endpoint_reports_live_version_and_tool_count():
    from humboldt_geoai.layer_store import LayerStore

    registry = tool_registry.create_registry()
    status, payload = workbench_server._handle_get_request(registry, LayerStore(), "/api/health")
    assert status == 200
    assert payload["version"] == _pyproject_version()
    assert payload["tool_count"] == len(registry.list_tool_names())


def test_cli_version_flag(capsys):
    from humboldt_geoai import geoai_cli

    with pytest.raises(SystemExit) as exc:
        geoai_cli._build_parser().parse_args(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"geoai {_pyproject_version()}"


def test_repository_docs_are_in_sync():
    assert doc_facts.find_drift() == []


def test_stale_tool_count_is_reported(doc_tree):
    facts = doc_facts.load_facts()
    readme = doc_tree / "README.md"
    readme.write_text(
        readme.read_text(encoding="utf-8").replace(f"{facts.tool_count} tools", "120 tools"),
        encoding="utf-8",
    )
    drifts = doc_facts.find_drift(root=doc_tree, facts=facts)
    assert drifts
    assert {d.path for d in drifts} == {"README.md"}
    assert all(d.kind == "tool count" and d.found == "120" for d in drifts)


def test_stale_version_is_reported_in_manifest_and_pages(doc_tree):
    facts = doc_facts.load_facts()
    (doc_tree / "manifest.json").write_text(json.dumps({"version": "0.1.0"}), encoding="utf-8")
    index = doc_tree / "index.html"
    index.write_text(index.read_text(encoding="utf-8") + "\n<p>Humboldt v0.1.0</p>\n", encoding="utf-8")
    drifts = {(d.path, d.kind, d.found) for d in doc_facts.find_drift(root=doc_tree, facts=facts)}
    assert ("manifest.json", "version", "0.1.0") in drifts
    assert ("index.html", "version", "0.1.0") in drifts


def test_stale_category_count_and_missing_file_are_reported(doc_tree):
    facts = doc_facts.load_facts()
    guide = doc_tree / "guide.html"
    guide.write_text(guide.read_text(encoding="utf-8") + "\nacross 3 categories\n", encoding="utf-8")
    (doc_tree / "docs" / "WORKBENCH_GUIDE.md").unlink()
    kinds = {(d.path, d.kind) for d in doc_facts.find_drift(root=doc_tree, facts=facts)}
    assert ("guide.html", "category count") in kinds
    assert ("docs/WORKBENCH_GUIDE.md", "missing file") in kinds


def test_per_category_counts_are_not_flagged():
    text = "- **Vector Geoprocessing** (`vector_tools.py`): 11 tools (buffers)\nAll 138 tools."
    assert doc_facts._scan_text("README.md", text, FACTS) == []


def test_major_version_one_and_above_is_tracked():
    facts = doc_facts.Facts(version="1.1.0", tool_count=138, category_count=14)
    stale = 'Humboldt v1.0.0 and <meta name="x" content="version 1.0.0"> and 0.9.0'
    found = [(d.found, d.kind) for d in doc_facts._scan_text("index.html", stale, facts)]
    assert sorted(found) == [("0.9.0", "version"), ("1.0.0", "version")]
    assert doc_facts._scan_text("index.html", "Humboldt v1.1.0, version 1.1.0", facts) == []


def test_third_party_pins_are_not_mistaken_for_the_version():
    facts = doc_facts.Facts(version="1.1.0", tool_count=138, category_count=14)
    text = '<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script> 127.0.0.1 M1.08.58'
    assert doc_facts._scan_text("index.html", text, facts) == []


def test_apply_facts_repairs_drift(doc_tree):
    facts = doc_facts.load_facts()
    readme = doc_tree / "README.md"
    readme.write_text(
        readme.read_text(encoding="utf-8").replace(f"{facts.tool_count} tools", "120 tools"),
        encoding="utf-8",
    )
    (doc_tree / "manifest.json").write_text(json.dumps({"version": "0.1.0"}), encoding="utf-8")
    assert doc_facts.find_drift(root=doc_tree, facts=facts)
    changed = doc_facts.apply_facts(root=doc_tree, facts=facts)
    assert {"README.md", "manifest.json"} <= set(changed)
    assert doc_facts.find_drift(root=doc_tree, facts=facts) == []


def test_check_command_fails_on_drift_and_passes_when_fixed(doc_tree, monkeypatch, capsys):
    monkeypatch.setattr(doc_facts, "REPO_ROOT", doc_tree)
    monkeypatch.setattr(sys, "argv", ["generate_tools_md.py", "--check"])
    assert generate_tools_md.main() == 0

    facts = doc_facts.load_facts()
    readme = doc_tree / "README.md"
    readme.write_text(
        readme.read_text(encoding="utf-8").replace(f"{facts.tool_count} tools", "120 tools"),
        encoding="utf-8",
    )
    assert generate_tools_md.main() == 1
    err = capsys.readouterr().err
    assert "README.md" in err and "'120'" in err and f"'{facts.tool_count}'" in err

    doc_facts.apply_facts(root=doc_tree)
    assert generate_tools_md.main() == 0


def test_next_version_resolution():
    assert bump_version.next_version("0.8.0", "patch") == "0.8.1"
    assert bump_version.next_version("0.8.3", "minor") == "0.9.0"
    assert bump_version.next_version("0.8.3", "major") == "1.0.0"
    assert bump_version.next_version("0.8.3", "2.0.1") == "2.0.1"
    with pytest.raises(ValueError):
        bump_version.next_version("0.8.0", "banana")


def test_set_pyproject_version_edits_only_the_version_line(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "x"\nversion = "0.8.0"\ndescription = "v0.8.0 stays"\n', encoding="utf-8"
    )
    bump_version.set_pyproject_version(tmp_path, "0.9.0")
    text = (tmp_path / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "0.9.0"' in text
    assert 'description = "v0.8.0 stays"' in text


def test_bump_version_dry_run_writes_nothing(capsys):
    before = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert bump_version.main(["minor", "--dry-run"]) == 0
    assert (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8") == before
    assert "->" in capsys.readouterr().out
