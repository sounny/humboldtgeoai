"""Offline tests for v1.0 MCP prompts/framing/config, CLI mission/sessions, REPL, and Workbench SSE/MCP."""

from __future__ import annotations

import io
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

from humboldt_geoai import geoai_cli, humboldt
from humboldt_geoai.layer_store import LayerStore, set_default_store
from humboldt_geoai.mcp_server import HumboldtMCPServer, build_mcp_client_config
from humboldt_geoai.session_store import SessionStore
from humboldt_geoai.workbench_server import create_workbench_server

REPO_ROOT = Path(__file__).resolve().parent.parent
BRIDGE_TOKEN = "unit-test-v1-bridge-token-012345"
GOOD_ORIGIN = "https://humboldt.sounny.com"


class _ScriptedClient:
    """Deterministic offline LLM mock returning scripted tool calls and replies."""

    def __init__(self, responses: List[Dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls: List[Dict[str, Any]] = []

    def create_completion(
        self,
        *,
        model: str,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        self.calls.append({"model": model, "messages": list(messages), "tools": list(tools)})
        if not self._responses:
            return {"choices": [{"message": {"content": "Mission complete."}}]}
        return self._responses.pop(0)


def _http_request(
    url: str,
    method: str = "GET",
    payload: Dict[str, Any] | None = None,
    *,
    token: str | None = BRIDGE_TOKEN,
    origin: str | None = GOOD_ORIGIN,
) -> Tuple[int, Dict[str, str], str]:
    body = None
    headers: Dict[str, str] = {}
    if origin is not None:
        headers["Origin"] = origin
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, resp_headers, resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        resp_headers = {k.lower(): v for k, v in exc.headers.items()}
        return exc.code, resp_headers, exc.read().decode("utf-8")


def _parse_sse(raw_text: str) -> List[Tuple[str, Dict[str, Any]]]:
    events: List[Tuple[str, Dict[str, Any]]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = "message"
        data_lines: List[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].strip())
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


def _frame_rpc(obj: Dict[str, Any]) -> str:
    body = json.dumps(obj, ensure_ascii=False)
    return f"Content-Length: {len(body.encode('utf-8'))}\r\n\r\n{body}"


def _read_framed_responses(raw_out: str) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    buf = raw_out
    while buf:
        sep = buf.find("\r\n\r\n")
        assert sep != -1, f"Missing header separator in framed output: {buf!r}"
        header_block = buf[:sep]
        length = 0
        for line in header_block.splitlines():
            if line.lower().startswith("content-length:"):
                length = int(line.split(":", 1)[1].strip())
        rest = buf[sep + 4 :]
        rest_bytes = rest.encode("utf-8")
        msg_bytes = rest_bytes[:length]
        results.append(json.loads(msg_bytes.decode("utf-8")))
        buf = rest_bytes[length:].decode("utf-8")
    return results


def test_mcp_prompts_logging_framing_and_client_config(tmp_path):
    server = HumboldtMCPServer()

    init_resp = server.handle_request(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}}
    )
    assert init_resp is not None
    caps = init_resp["result"]["capabilities"]
    assert "prompts" in caps and "logging" in caps

    prompts_resp = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "prompts/list"})
    assert prompts_resp is not None
    prompt_names = {p["name"] for p in prompts_resp["result"]["prompts"]}
    assert {
        "site_suitability_study",
        "hazard_exposure_assessment",
        "watershed_hydrology_report",
        "urban_accessibility_audit",
        "remote_sensing_change_report",
        "spatial_data_qa_audit",
    }.issubset(prompt_names)

    got = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "prompts/get",
            "params": {"name": "site_suitability_study", "arguments": {"location": "Strasbourg", "criteria": "solar"}},
        }
    )
    assert got is not None
    assert "Strasbourg" in got["result"]["messages"][0]["content"]["text"]
    assert "solar" in got["result"]["messages"][0]["content"]["text"]

    bad_prompt = server.handle_request(
        {"jsonrpc": "2.0", "id": 4, "method": "prompts/get", "params": {"name": "missing_prompt"}}
    )
    assert bad_prompt is not None and bad_prompt["error"]["code"] == -32602

    log_ok = server.handle_request(
        {"jsonrpc": "2.0", "id": 5, "method": "logging/setLevel", "params": {"level": "debug"}}
    )
    assert log_ok == {"jsonrpc": "2.0", "id": 5, "result": {}}

    log_bad = server.handle_request(
        {"jsonrpc": "2.0", "id": 6, "method": "logging/setLevel", "params": {"level": "verbose"}}
    )
    assert log_bad is not None and log_bad["error"]["code"] == -32602

    framed_in = (
        _frame_rpc({"jsonrpc": "2.0", "id": 10, "method": "ping"})
        + _frame_rpc({"jsonrpc": "2.0", "method": "notifications/initialized"})
        + _frame_rpc(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "prompts/get",
                "params": {"name": "hazard_exposure_assessment", "arguments": {"location": "Strasbourg \u00e9t\u00e9"}},
            }
        )
    )
    out_buf = io.StringIO()
    assert server.serve_streams(io.StringIO(framed_in), out_buf) == 0
    framed_resps = _read_framed_responses(out_buf.getvalue())
    assert [r["id"] for r in framed_resps] == [10, 11]
    assert "Strasbourg \u00e9t\u00e9" in framed_resps[1]["result"]["messages"][0]["content"]["text"]

    for client in ("claude", "cursor", "vscode", "antigravity", "gemini"):
        cfg = build_mcp_client_config(client=client, workspace=str(tmp_path), profile="full")
        root = "servers" if client == "vscode" else "mcpServers"
        entry = cfg[root]["humboldt-geoai"]
        assert entry["command"] == "geoai-mcp"
        assert "--profile" in entry["args"] and "full" in entry["args"]
        assert "--workspace" in entry["args"]

    with pytest.raises(ValueError):
        build_mcp_client_config(client="unknown-client")


def test_geoai_cli_mission_mcp_config_sessions_and_doctor(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-1234567890")
    monkeypatch.setenv("GEOAI_PROVIDER", "openai")

    assert geoai_cli.main(["--workspace", str(tmp_path), "doctor", "--offline", "--skip-mcp", "--json"]) == 0
    doc_raw = capsys.readouterr().out
    assert "sk-test-key-1234567890" not in doc_raw
    assert json.loads(doc_raw)["ok"] is True

    assert geoai_cli.main(["--workspace", str(tmp_path), "mcp-config", "--client", "vscode", "--profile", "full"]) == 0
    cfg = json.loads(capsys.readouterr().out)
    assert cfg["servers"]["humboldt-geoai"]["command"] == "geoai-mcp"
    assert "full" in cfg["servers"]["humboldt-geoai"]["args"]

    scripted = _ScriptedClient(
        [
            {
                "choices": [
                    {
                        "message": {
                            "content": "Step 1: detect UTM zone for Strasbourg.",
                            "tool_calls": [
                                {
                                    "id": "call_utm_1",
                                    "type": "function",
                                    "function": {
                                        "name": "detect_optimal_utm",
                                        "arguments": json.dumps({"latitude": 48.5734, "longitude": 7.7521}),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
            {"choices": [{"message": {"content": "Strasbourg is in EPSG:32632."}}]},
        ]
    )
    monkeypatch.setattr(geoai_cli, "OpenAICompatibleClient", lambda base_url, api_key: scripted)

    report_path = tmp_path / "reports" / "mission.md"
    rc = geoai_cli.main(
        [
            "--workspace",
            str(tmp_path),
            "mission",
            "Find UTM zone for Strasbourg",
            "--max-steps",
            "4",
            "--report",
            str(report_path),
            "--json",
        ]
    )
    assert rc == 0
    mission_out = json.loads(capsys.readouterr().out)
    assert "EPSG:32632" in mission_out["reply"]
    sid = mission_out["session_id"]
    assert sid
    assert report_path.is_file()
    assert "Humboldt GeoAI Mission Report" in report_path.read_text(encoding="utf-8")

    assert geoai_cli.main(["--workspace", str(tmp_path), "sessions", "list", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert any(s["session_id"] == sid for s in listed["sessions"])

    assert geoai_cli.main(["--workspace", str(tmp_path), "sessions", "show", sid]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["session_id"] == sid
    assert len(shown["turns"]) == 1

    exported_md = tmp_path / "exported_session.md"
    assert geoai_cli.main(["--workspace", str(tmp_path), "sessions", "export", sid, "--out", str(exported_md)]) == 0
    capsys.readouterr()
    assert "detect_optimal_utm" in exported_md.read_text(encoding="utf-8")

    assert geoai_cli.main(["--workspace", str(tmp_path), "sessions", "show", "missing_id"]) == 2
    capsys.readouterr()


def test_humboldt_repl_commands_and_session_persistence(tmp_path, monkeypatch, capsys):
    assert not hasattr(humboldt, "_request_completion")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-repl-12345")
    monkeypatch.setenv("GEOAI_PROVIDER", "openai")

    store = LayerStore(workspace_dir=str(tmp_path))
    store.save_layer(
        {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [7.7511, 48.5819]},
                    "properties": {"name": "Cathedral"},
                }
            ],
        },
        name="cathedral",
        source_tool="test_seed",
    )
    set_default_store(store)

    scripted = _ScriptedClient(
        [
            {"choices": [{"message": {"content": "Mission goal analyzed."}}]},
            {"choices": [{"message": {"content": "Normal turn reply."}}]},
        ]
    )
    monkeypatch.setattr(humboldt, "OpenAICompatibleClient", lambda base_url, api_key: scripted)

    export_file = tmp_path / "repl_export.md"
    inputs = iter(
        [
            "/help",
            "/layers",
            "/inspect @cathedral",
            "/tools geodesy",
            "/doctor",
            "/mission Summarize cathedral layer",
            "Hello Humboldt",
            f"/save {export_file}",
            "exit",
        ]
    )
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))
    monkeypatch.setattr(sys, "argv", ["humboldt", "--workspace", str(tmp_path)])

    humboldt.main()
    stdout = capsys.readouterr().out
    assert "Humboldt REPL commands:" in stdout
    assert "@cathedral" in stdout
    assert "Cathedral" in stdout
    assert "planetary_geodesy" in stdout
    assert "humboldt-geoai" in stdout
    assert "Mission goal analyzed." in stdout
    assert "Normal turn reply." in stdout
    assert export_file.is_file()
    md_text = export_file.read_text(encoding="utf-8")
    assert "Hello Humboldt" in md_text
    assert "Normal turn reply." in md_text

    sstore = SessionStore(workspace_dir=str(tmp_path))
    assert len(sstore.list_sessions()) >= 1


def test_workbench_server_sse_mission_sessions_mcp_and_security(tmp_path):
    store = LayerStore(workspace_dir=str(tmp_path))
    server = create_workbench_server(host="127.0.0.1", port=0, layer_store=store, token=BRIDGE_TOKEN)
    server.workbench_chat_client = _ScriptedClient(
        [
            {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "stream_1",
                                    "type": "function",
                                    "function": {
                                        "name": "detect_optimal_utm",
                                        "arguments": json.dumps({"latitude": 48.5734, "longitude": 7.7521}),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
            {"choices": [{"message": {"content": "Streamed EPSG:32632 answer."}}]},
            {"choices": [{"message": {"content": "Mission complete for UTM check."}}]},
        ]
    )
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # Security checks: missing token gets 401, evil origin gets 403
        st_unauth, _, _ = _http_request(f"{base_url}/api/sessions", token=None)
        assert st_unauth == 401
        st_evil, hdr_evil, _ = _http_request(
            f"{base_url}/mcp", method="POST", payload={"jsonrpc": "2.0", "id": 1, "method": "ping"}, origin="https://evil.example"
        )
        assert st_evil == 403
        assert "access-control-allow-origin" not in hdr_evil

        # Missing message on /api/chat/stream returns 400
        st_bad, hdr_bad, body_bad = _http_request(f"{base_url}/api/chat/stream", method="POST", payload={})
        assert st_bad == 400
        assert hdr_bad.get("access-control-allow-origin") == GOOD_ORIGIN
        assert "Missing required 'message'" in json.loads(body_bad)["error"]

        # Valid SSE stream on /api/chat/stream
        st_sse, hdr_sse, raw_sse = _http_request(
            f"{base_url}/api/chat/stream",
            method="POST",
            payload={"message": "Find UTM zone for 48.5734, 7.7521"},
        )
        assert st_sse == 200
        assert "text/event-stream" in hdr_sse.get("content-type", "")
        assert hdr_sse.get("access-control-allow-private-network") == "true"
        assert hdr_sse.get("access-control-allow-origin") == GOOD_ORIGIN
        sse_events = _parse_sse(raw_sse)
        event_names = [name for name, _ in sse_events]
        assert {"route", "tool_start", "tool_end", "reply", "done"}.issubset(set(event_names))
        assert event_names[-1] == "done"
        assert "EPSG:32632" in sse_events[-1][1]["reply"]

        # /api/mission + /api/sessions + /api/sessions/<id>
        st_miss, hdr_miss, raw_miss = _http_request(
            f"{base_url}/api/mission",
            method="POST",
            payload={"goal": "Verify UTM workflow"},
        )
        assert st_miss == 200
        assert hdr_miss.get("access-control-allow-origin") == GOOD_ORIGIN
        miss_data = json.loads(raw_miss)
        assert miss_data["ok"] is True
        assert "Humboldt GeoAI Mission Report" in miss_data["report_markdown"]
        sid = miss_data["session_id"]
        assert sid

        st_list, _, raw_list = _http_request(f"{base_url}/api/sessions")
        assert st_list == 200
        assert any(s["session_id"] == sid for s in json.loads(raw_list)["sessions"])

        st_get, _, raw_get = _http_request(f"{base_url}/api/sessions/{sid}")
        assert st_get == 200
        assert json.loads(raw_get)["session_id"] == sid

        st_404, _, _ = _http_request(f"{base_url}/api/sessions/does_not_exist")
        assert st_404 == 404

        # Streamable HTTP /mcp
        st_init, hdr_init, raw_init = _http_request(
            f"{base_url}/mcp",
            method="POST",
            payload={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
        )
        assert st_init == 200
        assert hdr_init.get("access-control-allow-private-network") == "true"
        assert json.loads(raw_init)["result"]["serverInfo"]["name"] == "humboldt-geoai"

        st_notif, _, raw_notif = _http_request(
            f"{base_url}/mcp",
            method="POST",
            payload={"jsonrpc": "2.0", "method": "notifications/initialized"},
        )
        assert st_notif == 202
        assert raw_notif == ""

        st_call, _, raw_call = _http_request(
            f"{base_url}/mcp",
            method="POST",
            payload={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "detect_optimal_utm",
                    "arguments": {"latitude": 48.5734, "longitude": 7.7521},
                },
            },
        )
        assert st_call == 200
        call_json = json.loads(raw_call)
        assert call_json["result"]["isError"] is False
        assert "EPSG:32632" in call_json["result"]["content"][0]["text"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_docker_files_and_no_em_en_dashes():
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:" in dockerfile
    assert "EXPOSE 8765" in dockerfile
    assert '"geoai", "serve"' in dockerfile

    compose = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "8765:8765" in compose
    assert "GEOAI_LAYER_DIR" in compose
    assert "GEOAI_BRIDGE_TOKEN" in compose

    for rel_path in (
        "src/humboldt_geoai/mcp_server.py",
        "src/humboldt_geoai/geoai_cli.py",
        "src/humboldt_geoai/humboldt.py",
        "src/humboldt_geoai/workbench_server.py",
        "Dockerfile",
        "docker-compose.yml",
        "tests/test_v1_mcp_cli_bridge.py",
    ):
        text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        assert "\u2014" not in text, f"Em dash found in {rel_path}"
        assert "\u2013" not in text, f"En dash found in {rel_path}"
