"""Tests for the self-improving Humboldt agent harness, eval metrics, and /api/chat."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

from agent_harness import (
    HumboldtAgent,
    ToolRouter,
    validate_and_repair_call,
)
from harness_eval import (
    audit_tool_schemas,
    evaluate_arg_validation_and_repair,
    evaluate_e2e_workflows,
    evaluate_tool_routing,
    run_harness_eval,
)
from layer_store import LayerStore
from tool_registry import create_registry
from workbench_server import create_workbench_server

REPO_ROOT = Path(__file__).resolve().parent.parent


class _ScriptedClient:
    """Deterministic fake OpenAI-compatible client exercising self-repair and discover_tools."""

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
            return {"choices": [{"message": {"content": "Done."}}]}
        return self._responses.pop(0)


def _http_json(url: str, method: str = "GET", payload: Dict[str, Any] | None = None) -> tuple[int, Dict[str, Any]]:
    body = None
    headers = {"Origin": "https://humboldt.sounny.com"}
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_schema_completeness_and_routing_metrics():
    reg = create_registry()
    sa = audit_tool_schemas(reg)
    assert sa["tool_count"] == 120
    assert sa["missing_tool_descriptions"] == 0
    assert sa["missing_param_types"] == 0
    assert sa["missing_param_descriptions"] == 0
    assert sa["invalid_required_fields"] == 0

    router = ToolRouter(reg)
    routing = evaluate_tool_routing(
        router_fn=lambda q, _r, k: router.select_tools(q, top_k=k),
        registry=reg,
        top_k=12,
    )
    assert routing["recall_at_k"] >= 0.95
    assert routing["mrr"] >= 0.90
    assert routing["token_reduction_pct"] >= 75.0


def test_arg_repair_and_e2e_offline_workflows():
    reg = create_registry()
    ar = evaluate_arg_validation_and_repair(validator_fn=validate_and_repair_call, registry=reg)
    assert ar["passed"] == ar["case_count"]
    assert ar["pass_rate"] >= 1.0

    e2e = evaluate_e2e_workflows(reg)
    assert e2e["passed"] == e2e["workflow_count"]
    assert e2e["pass_rate"] >= 1.0


def test_humboldt_agent_loop_with_repair_discover_and_trace(tmp_path):
    reg = create_registry()
    store = LayerStore(workspace_dir=str(tmp_path))
    scripted = _ScriptedClient(
        [
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "detect_optimal_utm",
                                        "arguments": json.dumps({"lat": 48.5819, "lon": 7.7511}),
                                    },
                                },
                                {
                                    "id": "call_2",
                                    "type": "function",
                                    "function": {
                                        "name": "discover_tools",
                                        "arguments": json.dumps({"query": "plus code encode", "limit": 4}),
                                    },
                                },
                            ]
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "call_3",
                                    "type": "function",
                                    "function": {
                                        "name": "plus_code_convert",
                                        "arguments": json.dumps(
                                            {"operation": "encode", "latitude": 48.5819, "longitude": 7.7511}
                                        ),
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "message": {
                            "content": "Resolved UTM zone 32N (EPSG:32632) and Strasbourg Plus Code cleanly."
                        }
                    }
                ]
            },
        ]
    )

    agent = HumboldtAgent(registry=reg, client=scripted, model="test-model", layer_store=store, top_k=8)
    turn = agent.run_turn("Find the optimal UTM zone for Strasbourg and discover plus code tools.")

    assert "EPSG:32632" in turn.reply
    assert len(turn.trace) == 3
    assert turn.trace[0]["ok"] is True
    assert "latitude" in turn.trace[0]["args"]
    assert any("Remapped parameter 'lat' -> 'latitude'" in r for r in turn.trace[0]["repairs"])
    assert turn.trace[1]["tool"] == "discover_tools"
    assert turn.trace[2]["tool"] == "plus_code_convert"
    assert turn.trace[2]["ok"] is True
    assert turn.schema_tokens_saved_pct > 75.0
    assert (tmp_path / "traces.jsonl").is_file()

    step2_tool_names = {t["function"]["name"] for t in scripted.calls[1]["tools"]}
    assert "plus_code_convert" in step2_tool_names


def test_workbench_server_eval_route_and_chat_endpoints(tmp_path):
    store = LayerStore(workspace_dir=str(tmp_path))
    server = create_workbench_server(host="127.0.0.1", port=0, layer_store=store)
    server.workbench_chat_client = _ScriptedClient(
        [
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {
                                        "name": "buffer_geometry",
                                        "arguments": json.dumps(
                                            {
                                                "geojson": str(REPO_ROOT / "examples/strasbourg_cathedral_1km.geojson"),
                                                "distance": 250,
                                            }
                                        ),
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "message": {"content": "Buffered the cathedral zone by 250 m via @layer pipeline."}
                    }
                ]
            },
        ]
    )
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        st_route, route_data = _http_json(f"{base_url}/api/route?q=earthquake+seismic&top_k=5")
        assert st_route == 200
        assert any(t["name"] == "query_earthquakes" for t in route_data["tools"])

        st_eval, eval_data = _http_json(f"{base_url}/api/eval")
        assert st_eval == 200
        assert eval_data["schema_audit"]["missing_param_types"] == 0
        assert eval_data["routing_eval"]["recall_at_k"] >= 0.95

        st_chat, chat_data = _http_json(
            f"{base_url}/api/chat",
            method="POST",
            payload={"message": "Buffer Strasbourg cathedral by 250 meters"},
        )
        assert st_chat == 200
        assert chat_data["ok"] is True
        assert "Buffered" in chat_data["reply"]
        assert len(chat_data["created_layers"]) == 1
        assert chat_data["geojsons"]
        assert any("Remapped parameter 'distance' -> 'distance_meters'" in r for r in chat_data["trace"][0]["repairs"])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_geoai_cli_eval_json():
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "geoai_cli.py"), "eval", "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    rep = json.loads(proc.stdout)
    assert rep["schema_audit"]["missing_param_types"] == 0
    assert rep["arg_repair_eval"]["passed"] == rep["arg_repair_eval"]["case_count"]
    assert run_harness_eval()["e2e_workflows"]["passed"] >= 6
