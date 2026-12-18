"""Tests for the bridge ``GET /api/doctor`` endpoint behind the workbench setup panel.

The panel polls this endpoint after connecting: it must stay behind the bridge token, report the
Python version and the core/optional dependency split from doctor.py, and name the single pip
command that installs whatever is missing.
"""

from __future__ import annotations

import http.client
import json
import threading
from pathlib import Path

import pytest

from humboldt_geoai.layer_store import LayerStore
from humboldt_geoai.tool_registry import create_registry
from humboldt_geoai.workbench_server import _build_doctor_payload, create_workbench_server

TOKEN = "test-token-0123456789abcdef"
REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def bridge(tmp_path):
    store = LayerStore(workspace_dir=str(tmp_path / "ws"))
    server = create_workbench_server(host="127.0.0.1", port=0, layer_store=store, token=TOKEN)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _get(port, path, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("GET", path, headers=headers or {})
    resp = conn.getresponse()
    raw = resp.read()
    conn.close()
    try:
        data = json.loads(raw.decode("utf-8")) if raw else None
    except json.JSONDecodeError:
        data = None
    return resp.status, data


def test_doctor_endpoint_requires_the_bridge_token(bridge):
    status, data = _get(bridge, "/api/doctor")
    assert status == 401
    assert "token" in data["error"].lower()
    status, _ = _get(bridge, "/api/doctor", {"Authorization": "Bearer wrong-token"})
    assert status == 401


def test_doctor_endpoint_reports_a_ready_environment(bridge):
    status, data = _get(bridge, "/api/doctor", {"Authorization": f"Bearer {TOKEN}"})
    assert status == 200
    assert data["python"]["supported"] is True
    assert data["python"]["version"].startswith("3.")
    assert data["python"]["minimum"] == "3.10"
    assert data["tool_count"] == len(create_registry().list_tool_names())
    assert {entry["name"] for entry in data["core"]} == {"requests", "numpy", "shapely", "pyproj"}
    assert all(entry["installed"] for entry in data["core"])
    assert data["missing_core"] == []
    assert data["ready"] is True
    if not data["missing_optional"]:
        assert data["fix_command"] is None
    optional = {entry["name"]: entry for entry in data["optional"]}
    assert optional["rasterio"]["extra"] == "raster"
    assert optional["folium"]["extra"] == "web"


class _FakeRegistry:
    def list_tool_names(self):
        return ["tool_a", "tool_b"]


def test_doctor_payload_flags_missing_dependencies(monkeypatch):
    import humboldt_geoai.workbench_server as server_module

    probe_results = {
        "requests": {"name": "requests", "installed": True, "version": "2.32.0"},
        "pyproj": {"name": "pyproj", "installed": False, "version": None},
        "rasterio": {"name": "rasterio", "installed": False, "version": None},
    }

    def fake_probe(module_name, dist_name):
        if dist_name in probe_results:
            return dict(probe_results[dist_name])
        return {"name": dist_name, "installed": True, "version": "1.0"}

    monkeypatch.setattr(server_module, "_probe_dependency", fake_probe)
    status, payload = _build_doctor_payload(_FakeRegistry())
    assert status == 200
    assert payload["missing_core"] == ["pyproj"]
    assert payload["missing_optional"] == ["rasterio"]
    assert payload["ready"] is False
    assert payload["status"] == "missing_dependencies"
    assert payload["fix_command"] == "python -m pip install pyproj rasterio"
    assert payload["tool_count"] == 2
    core = {entry["name"]: entry for entry in payload["core"]}
    assert core["requests"]["version"] == "2.32.0"
    assert core["pyproj"]["installed"] is False and core["pyproj"]["version"] is None


def test_doctor_payload_all_installed_has_no_fix_command(monkeypatch):
    import humboldt_geoai.workbench_server as server_module

    monkeypatch.setattr(
        server_module,
        "_probe_dependency",
        lambda module_name, dist_name: {"name": dist_name, "installed": True, "version": "1.0"},
    )
    status, payload = _build_doctor_payload(_FakeRegistry())
    assert status == 200
    assert payload["status"] == "ok"
    assert payload["ready"] is True
    assert payload["missing_core"] == [] and payload["missing_optional"] == []
    assert payload["fix_command"] is None


def test_doctor_payload_flags_an_unsupported_python(monkeypatch):
    import sys

    import humboldt_geoai.workbench_server as server_module

    monkeypatch.setattr(
        server_module,
        "_probe_dependency",
        lambda module_name, dist_name: {"name": dist_name, "installed": True, "version": "1.0"},
    )
    monkeypatch.setattr(sys, "version_info", (3, 9, 2, "final", 0))
    status, payload = _build_doctor_payload(_FakeRegistry())
    assert status == 200
    assert payload["python"] == {"version": "3.9.2", "minimum": "3.10", "supported": False}
    assert payload["status"] == "unsupported_python"
    assert payload["ready"] is False


def test_workbench_setup_panel_is_wired_to_the_doctor_endpoint():
    wb = (REPO_ROOT / "workbench.html").read_text(encoding="utf-8")
    assert 'id="bridge-offline-hint"' in wb
    assert 'id="bridge-deps-panel"' in wb
    assert "/api/doctor" in wb
    assert "checkBridgeDoctor" in wb
    assert "python.org/downloads" in wb
    assert 'pip install "git+https://github.com/sounny/humboldtgeoai.git"' in wb
