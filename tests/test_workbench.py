"""Tests for the full-screen spatial workbench HTML and local geoai serve bridge."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

from humboldt_geoai.layer_store import LayerStore
from humboldt_geoai.workbench_server import create_workbench_server

BRIDGE_TOKEN = "unit-test-bridge-token-0123456789"

REPO_ROOT = Path(__file__).resolve().parent.parent


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    body = None
    headers = {"Origin": "https://humboldt.sounny.com", "Authorization": f"Bearer {BRIDGE_TOKEN}"}
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_workbench_server_endpoints_and_layer_chaining(tmp_path):
    store = LayerStore(workspace_dir=str(tmp_path))
    server = create_workbench_server(host="127.0.0.1", port=0, layer_store=store, token=BRIDGE_TOKEN)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        status, health = _http_json(f"{base_url}/api/health")
        assert status == 200
        assert health["status"] == "ok"
        assert health["tool_count"] == 161

        status, tools_payload = _http_json(f"{base_url}/api/tools")
        assert status == 200
        assert tools_payload["tool_count"] == 161
        assert len(tools_payload["tools"]) == 161

        st_route_get, route_get = _http_json(f"{base_url}/api/route?q=sinuosity+line&top_k=5")
        assert st_route_get == 200
        assert route_get["tools"]
        assert "properties" in route_get["tools"][0]["parameters"]

        st_route_post, route_post = _http_json(
            f"{base_url}/api/route",
            method="POST",
            payload={"q": "fema disaster declaration", "top_k": 5},
        )
        assert st_route_post == 200
        assert any(t["name"] == "query_fema_disaster_declarations" for t in route_post["tools"])
        assert "properties" in route_post["tools"][0]["parameters"]

        sample_point = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [7.7511, 48.5819]},
                    "properties": {"name": "Strasbourg Cathedral"},
                }
            ],
        }
        status, uploaded = _http_json(
            f"{base_url}/api/layers/upload",
            method="POST",
            payload={"name": "wb_test", "geojson": sample_point},
        )
        assert status == 200
        assert uploaded["layer_handle"] == "@wb_test"

        status, buffered = _http_json(
            f"{base_url}/api/invoke",
            method="POST",
            payload={
                "tool": "buffer_geometry",
                "args": {"geojson": "@wb_test", "distance_meters": 500},
                "save_as": "wb_buf",
            },
        )
        assert status == 200
        assert buffered["ok"] is True
        assert buffered["layer_handle"] == "@wb_buf"
        assert buffered["geojson"]["features"][0]["geometry"]["type"] == "Polygon"

        status, fetched = _http_json(f"{base_url}/api/layers/wb_buf")
        assert status == 200
        assert fetched["type"] == "FeatureCollection"
        assert fetched["features"][0]["geometry"]["type"] == "Polygon"

        status, missing_err = _http_json(
            f"{base_url}/api/invoke",
            method="POST",
            payload={"tool": "not_a_real_tool", "args": {}},
        )
        assert status == 404
        assert "Unknown tool" in missing_err["error"]

        status, cleared = _http_json(f"{base_url}/api/layers", method="DELETE")
        assert status == 200
        assert cleared["cleared"] >= 2
        assert cleared["layers"] == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_workbench_html_structure_and_navigation_links():
    wb = (REPO_ROOT / "workbench.html").read_text(encoding="utf-8")
    assert '<html lang="en"' in wb
    assert ":focus-visible" in wb
    assert 'src="assets/tools-catalog.js"' in wb
    assert "\u2014" not in wb
    assert "\u2013" not in wb
    for required_id in (
        'id="map"',
        'id="layers-panel"',
        'id="copilot-panel"',
        'id="bottom-drawer"',
        'id="layer-stack-list"',
        'id="agent-prompt"',
        'id="runner-tool-list"',
        'id="file-import-input"',
        'id="share-btn"',
        'id="share-dialog"',
        'id="share-url-input"',
        'id="quick-mission-banner"',
        'id="draw-next-bar"',
        'id="llm-fallback-demo-btn"',
        'id="local-fallback-demo-btn"',
    ):
        assert required_id in wb
    for fn_name in ('runBrowserMission', 'buildShareUrl', 'handleUrlLaunchParams', 'fallbackToBrowserDemo', 'runDrawNextAction'):
        assert fn_name in wb

    idx = (REPO_ROOT / "index.html").read_text(encoding="utf-8")
    assert 'href="workbench.html"' in idx
    assert 'id="hero-live-missions"' in idx

    ref = (REPO_ROOT / "reference.html").read_text(encoding="utf-8")
    assert 'href="workbench.html"' in ref
