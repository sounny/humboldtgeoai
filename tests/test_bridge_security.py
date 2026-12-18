"""Security regression tests for the local `geoai serve` bridge.

They replay the curl cases from the 2026-12-12 audit: a hostile web page must not be able to read or drive the bridge.
"""

from __future__ import annotations

import http.client
import json
import threading

import pytest

from humboldt_geoai.layer_store import LayerStore
from humboldt_geoai.workbench_server import create_workbench_server

TOKEN = "test-token-0123456789abcdef"
EVIL = "https://evil.example"
GOOD_ORIGIN = "https://humboldt.sounny.com"
INVOKE = json.dumps({"tool": "convert_dd_to_dms", "args": {"coordinates": "48.5,7.7"}})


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


def _request(port, method, path, headers=None, body=None, host=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    hdrs = dict(headers or {})
    if host is not None:
        hdrs["Host"] = host
    conn.putrequest(method, path, skip_host=host is not None, skip_accept_encoding=True)
    for key, value in hdrs.items():
        conn.putheader(key, value)
    if body is not None:
        conn.putheader("Content-Length", str(len(body.encode("utf-8"))))
    conn.endheaders(body.encode("utf-8") if body is not None else None)
    resp = conn.getresponse()
    raw = resp.read()
    out_headers = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    try:
        data = json.loads(raw.decode("utf-8")) if raw else None
    except json.JSONDecodeError:
        data = None
    return resp.status, out_headers, data


def _auth(extra=None):
    headers = {"Authorization": f"Bearer {TOKEN}"}
    headers.update(extra or {})
    return headers


def test_evil_origin_gets_403_and_no_cors_headers(bridge):
    status, headers, _ = _request(bridge, "GET", "/api/health", {"Origin": EVIL})
    assert status == 403
    assert "access-control-allow-origin" not in headers
    assert "access-control-allow-private-network" not in headers


def test_evil_origin_cannot_invoke_even_with_valid_token(bridge):
    status, headers, _ = _request(
        bridge, "POST", "/api/invoke", _auth({"Origin": EVIL, "Content-Type": "application/json"}), INVOKE
    )
    assert status == 403
    assert "access-control-allow-origin" not in headers


def test_evil_origin_preflight_is_rejected(bridge):
    status, headers, _ = _request(
        bridge,
        "OPTIONS",
        "/api/invoke",
        {"Origin": EVIL, "Access-Control-Request-Method": "POST", "Access-Control-Request-Private-Network": "true"},
    )
    assert status == 403
    assert "access-control-allow-origin" not in headers


def test_null_origin_is_rejected(bridge):
    status, headers, _ = _request(bridge, "GET", "/api/health", {"Origin": "null"})
    assert status == 403 and "access-control-allow-origin" not in headers


def test_text_plain_post_gets_415(bridge):
    status, _, _ = _request(bridge, "POST", "/api/invoke", _auth({"Content-Type": "text/plain"}), INVOKE)
    assert status == 415
    status, _, _ = _request(bridge, "POST", "/api/invoke", _auth(), INVOKE)
    assert status == 415
    status, _, _ = _request(bridge, "POST", "/api/invoke", _auth({"Content-Type": "application/x-www-form-urlencoded"}), "a=b")
    assert status == 415


def test_text_plain_post_from_allowed_origin_without_token_still_gets_415(bridge):
    status, _, _ = _request(bridge, "POST", "/api/invoke", {"Origin": GOOD_ORIGIN, "Content-Type": "text/plain"}, INVOKE)
    assert status == 415


@pytest.mark.parametrize("bad_host", ["attacker.example", "attacker.example:80", "127.0.0.1.evil.example:8765", "evil.test"])
def test_bad_host_header_gets_403(bridge, bad_host):
    status, _, _ = _request(bridge, "GET", "/api/health", _auth(), host=bad_host)
    assert status == 403


def test_host_with_wrong_port_gets_403(bridge):
    status, _, _ = _request(bridge, "GET", "/api/health", _auth(), host="127.0.0.1:1")
    assert status == 403


@pytest.mark.parametrize("host_fmt", ["127.0.0.1:{port}", "localhost:{port}"])
def test_loopback_hosts_are_accepted(bridge, host_fmt):
    status, _, _ = _request(bridge, "GET", "/api/health", _auth(), host=host_fmt.format(port=bridge))
    assert status == 200


def test_missing_or_wrong_token_gets_401(bridge):
    for headers in ({}, {"Authorization": "Bearer nope"}, {"Authorization": TOKEN}, {"Authorization": "Basic abc"}):
        status, _, _ = _request(bridge, "GET", "/api/layers", headers)
        assert status == 401, headers
    status, _, _ = _request(bridge, "POST", "/api/invoke", {"Content-Type": "application/json"}, INVOKE)
    assert status == 401
    status, _, _ = _request(bridge, "DELETE", "/api/layers")
    assert status == 401


def test_health_without_token_reveals_only_liveness_and_auth_flag(bridge):
    status, _, data = _request(bridge, "GET", "/api/health")
    assert status == 200
    assert data["status"] == "ok" and data["auth_required"] is True
    assert "layers" not in data and "cache_stats" not in data


def test_valid_token_and_json_content_type_works(bridge):
    status, headers, data = _request(
        bridge, "POST", "/api/invoke", _auth({"Content-Type": "application/json; charset=utf-8"}), INVOKE
    )
    assert status == 200 and data["ok"] is True
    assert "access-control-allow-origin" not in headers


def test_allowed_origin_gets_exact_echo_not_wildcard(bridge):
    status, headers, data = _request(bridge, "GET", "/api/health", _auth({"Origin": GOOD_ORIGIN}))
    assert status == 200 and data["auth_required"] is True
    assert headers["access-control-allow-origin"] == GOOD_ORIGIN
    assert headers["vary"].lower() == "origin"


def test_bridge_own_loopback_origins_are_allowed(bridge):
    for origin in (f"http://127.0.0.1:{bridge}", f"http://localhost:{bridge}"):
        status, headers, _ = _request(bridge, "GET", "/api/health", {"Origin": origin})
        assert status == 200
        assert headers["access-control-allow-origin"] == origin


@pytest.mark.parametrize(
    "origin",
    [
        "http://127.0.0.1:9999",
        "http://localhost",
        "http://localhost.evil.example",
        "http://127.0.0.1.evil.example",
        "https://humboldt.sounny.com.evil.example",
        "http://humboldt.sounny.com",
        "https://sounny.github.io",
    ],
)
def test_look_alike_and_unlisted_origins_are_rejected(bridge, origin):
    status, headers, _ = _request(bridge, "GET", "/api/health", {"Origin": origin})
    assert status == 403
    assert "access-control-allow-origin" not in headers


def test_preflight_from_allowed_origin_succeeds_with_private_network_header(bridge):
    status, headers, _ = _request(
        bridge,
        "OPTIONS",
        "/api/invoke",
        {
            "Origin": GOOD_ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type",
            "Access-Control-Request-Private-Network": "true",
        },
    )
    assert status == 204
    assert headers["access-control-allow-origin"] == GOOD_ORIGIN
    assert headers["access-control-allow-private-network"] == "true"
    assert "authorization" in headers["access-control-allow-headers"].lower()


def test_extra_allow_origin_flag(tmp_path):
    server = create_workbench_server(
        host="127.0.0.1",
        port=0,
        layer_store=LayerStore(workspace_dir=str(tmp_path)),
        token=TOKEN,
        allow_origins=["http://localhost:8000"],
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, headers, _ = _request(port, "GET", "/api/health", {"Origin": "http://localhost:8000"})
        assert status == 200 and headers["access-control-allow-origin"] == "http://localhost:8000"
        status, _, _ = _request(port, "GET", "/api/health", {"Origin": "http://localhost:8001"})
        assert status == 403
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_wildcard_allow_origin_is_refused_at_startup(tmp_path):
    with pytest.raises(ValueError):
        create_workbench_server(port=0, layer_store=LayerStore(workspace_dir=str(tmp_path)), allow_origins=["*"])


def test_token_is_random_by_default_and_env_overridable(tmp_path, monkeypatch):
    monkeypatch.delenv("GEOAI_BRIDGE_TOKEN", raising=False)
    a = create_workbench_server(port=0, layer_store=LayerStore(workspace_dir=str(tmp_path / "a")))
    b = create_workbench_server(port=0, layer_store=LayerStore(workspace_dir=str(tmp_path / "b")))
    try:
        assert len(a.workbench_token) >= 32 and a.workbench_token != b.workbench_token
    finally:
        a.server_close()
        b.server_close()
    monkeypatch.setenv("GEOAI_BRIDGE_TOKEN", "e" * 32)
    c = create_workbench_server(port=0, layer_store=LayerStore(workspace_dir=str(tmp_path / "c")))
    try:
        assert c.workbench_token == "e" * 32
    finally:
        c.server_close()


def test_short_explicit_token_is_refused(tmp_path):
    with pytest.raises(ValueError):
        create_workbench_server(port=0, layer_store=LayerStore(workspace_dir=str(tmp_path)), token="abc")


def test_export_through_bridge_cannot_write_outside_workspace(bridge, tmp_path):
    victim = tmp_path / "pwned.geojson"
    upload = json.dumps({"name": "p", "geojson": {"type": "FeatureCollection", "features": []}})
    hdrs = _auth({"Content-Type": "application/json"})
    assert _request(bridge, "POST", "/api/layers/upload", hdrs, upload)[0] == 200
    body = json.dumps({"tool": "export_layer", "args": {"layer": "@p", "output_path": str(victim)}})
    status, _, data = _request(bridge, "POST", "/api/invoke", hdrs, body)
    assert not victim.exists()
    assert "outside the allowed directory" in json.dumps(data)


@pytest.fixture()
def wildcard_bridge(tmp_path):
    store = LayerStore(workspace_dir=str(tmp_path / "ws"))
    server = create_workbench_server(host="0.0.0.0", port=0, layer_store=store, token=TOKEN)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_wildcard_bind_accepts_ip_literal_hosts_but_not_hostnames(wildcard_bridge):
    port = wildcard_bridge
    status, _, _ = _request(port, "GET", "/api/tools", _auth(), host=f"192.168.1.20:{port}")
    assert status == 200
    status, _, _ = _request(port, "GET", "/api/tools", _auth(), host=f"rebind.evil.example:{port}")
    assert status == 403
    status, _, _ = _request(port, "GET", "/api/tools", _auth(), host="192.168.1.20:1")
    assert status == 403


def test_loopback_bind_does_not_accept_arbitrary_ip_hosts(bridge):
    status, _, _ = _request(bridge, "GET", "/api/tools", _auth(), host=f"192.168.1.20:{bridge}")
    assert status == 403
