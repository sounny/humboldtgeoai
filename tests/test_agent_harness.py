"""Tests for closed-loop GeoAI harness optimization, TTL cache, coercion, and /api/optimize."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

from humboldt_geoai import geo_cache

from humboldt_geoai.agent_harness import HumboldtAgent, ToolRouter, validate_and_repair_call
from humboldt_geoai.geo_cache import ToolResponseCache, is_cacheable_tool
from humboldt_geoai.harness_eval import (
    audit_tool_schemas,
    evaluate_arg_validation_and_repair,
    evaluate_cache_speedup,
    evaluate_e2e_workflows,
    evaluate_tool_routing,
    load_routing_benchmark,
    run_harness_eval,
)
from humboldt_geoai.harness_optimizer import mine_trace_lessons, run_self_improvement_loop
from humboldt_geoai.layer_store import LayerStore
from humboldt_geoai.tool_registry import create_registry
from humboldt_geoai.workbench_server import create_workbench_server

BRIDGE_TOKEN = "unit-test-bridge-token-0123456789"

REPO_ROOT = Path(__file__).resolve().parent.parent


class _ScriptedClient:
    """Deterministic fake OpenAI-compatible client exercising repair, cache, and layer context."""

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
    headers = {"Origin": "https://humboldt.sounny.com", "Authorization": f"Bearer {BRIDGE_TOKEN}"}
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_full_126_tool_coverage_and_routing_metrics():
    reg = create_registry()
    sa = audit_tool_schemas(reg)
    assert sa["tool_count"] == 164
    assert sa["missing_tool_descriptions"] == 0
    assert sa["missing_param_types"] == 0
    assert sa["missing_param_descriptions"] == 0
    assert sa["invalid_required_fields"] == 0

    benchmark = load_routing_benchmark()
    assert len(benchmark) == 164
    assert {t for _, t in benchmark} == set(reg.list_tool_names())

    router = ToolRouter(reg)
    routing = evaluate_tool_routing(
        router_fn=lambda q, _r, k: router.select_tools(q, top_k=k),
        registry=reg,
        top_k=12,
        benchmark=benchmark,
    )
    assert routing["recall_at_k"] >= 1.0
    assert routing["recall_at_5"] >= 0.99
    assert routing["mrr"] >= 0.97
    assert routing["token_reduction_pct"] >= 75.0


def test_arg_repair_coercion_e2e_and_cache_speedup():
    reg = create_registry()
    ar = evaluate_arg_validation_and_repair(validator_fn=validate_and_repair_call, registry=reg)
    assert ar["case_count"] == 15
    assert ar["passed"] == 15
    assert ar["pass_rate"] >= 1.0

    e2e = evaluate_e2e_workflows(reg)
    assert e2e["passed"] == e2e["workflow_count"]
    assert e2e["pass_rate"] >= 1.0

    cache_eval = evaluate_cache_speedup(reg)
    assert cache_eval["warm_hits"] == cache_eval["workloads"]
    assert cache_eval["cache_stats"]["hit_rate"] > 0.4


def test_ttl_sqlite_cache_persistence_and_volatile_exclusion(tmp_path, monkeypatch):
    assert is_cacheable_tool("plus_code_convert", {"latitude": 48.5, "longitude": 7.7}) is True
    assert is_cacheable_tool("plus_code_convert", {"geojson": "@layer_1"}) is False
    assert is_cacheable_tool("query_iss_position_and_passes", {}) is False
    assert is_cacheable_tool("query_earthquakes", {}) is False

    db_file = tmp_path / "cache.sqlite3"
    c1 = ToolResponseCache(db_path=str(db_file), default_ttl_seconds=60)
    c1.put("plus_code_convert", {"latitude": 48.5}, '{"code": "8FW9HQQ2+"}', elapsed_ms=12.5)
    assert c1.get("plus_code_convert", {"latitude": 48.5}) == '{"code": "8FW9HQQ2+"}'

    c2 = ToolResponseCache(db_path=str(db_file), default_ttl_seconds=60)
    assert c2.get("plus_code_convert", {"latitude": 48.5}) == '{"code": "8FW9HQQ2+"}'
    assert c2.stats()["hits"] == 1

    base_now = time.time()
    monkeypatch.setattr(geo_cache.time, "time", lambda: base_now)
    c_short = ToolResponseCache(default_ttl_seconds=1)
    c_short.put("plus_code_convert", {"latitude": 1.0}, '{"code": "x"}', ttl_seconds=1)
    monkeypatch.setattr(geo_cache.time, "time", lambda: base_now + 5.0)
    assert c_short.get("plus_code_convert", {"latitude": 1.0}) is None


def test_humboldt_agent_loop_with_repair_discover_cache_and_layer_context(tmp_path):
    reg = create_registry()
    store = LayerStore(workspace_dir=str(tmp_path))
    store.save_layer(
        {
            "type": "FeatureCollection",
            "features": [
                {"type": "Feature", "geometry": {"type": "Point", "coordinates": [7.75, 48.58]}, "properties": {"id": 1}}
            ],
        },
        name="seed_pts",
        source_tool="test_seed",
    )
    cache = ToolResponseCache()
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
                                        "arguments": json.dumps({"lat": "48.5819", "lon": "7.7511"}),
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
                                },
                                {
                                    "id": "call_4",
                                    "type": "function",
                                    "function": {
                                        "name": "plus_code_convert",
                                        "arguments": json.dumps(
                                            {"operation": "encode", "latitude": 48.5819, "longitude": 7.7511}
                                        ),
                                    },
                                },
                            ]
                        }
                    }
                ]
            },
            {
                "choices": [
                    {"message": {"content": "Resolved UTM zone 32N (EPSG:32632) and cached Plus Code cleanly."}}
                ]
            },
        ]
    )

    agent = HumboldtAgent(registry=reg, client=scripted, model="test-model", layer_store=store, cache=cache, top_k=8)
    turn = agent.run_turn("Find the optimal UTM zone for Strasbourg and discover plus code tools.")

    assert "@seed_pts" in scripted.calls[0]["messages"][0]["content"]
    assert "EPSG:32632" in turn.reply
    assert len(turn.trace) == 4
    assert turn.trace[0]["ok"] is True
    assert any("Remapped parameter 'lat' -> 'latitude'" in r for r in turn.trace[0]["repairs"])
    assert any("Coerced 'latitude' str -> number" in r for r in turn.trace[0]["repairs"])
    assert turn.trace[2]["cached"] is False
    assert turn.trace[3]["cached"] is True
    assert cache.stats()["hits"] >= 1
    assert (tmp_path / "traces.jsonl").is_file()


def test_closed_loop_optimizer_and_trace_mining(tmp_path):
    trace_file = tmp_path / "traces.jsonl"
    trace_file.write_text(
        json.dumps(
            {
                "model": "test",
                "trace": [
                    {"tool": "buffer_geometry", "ok": False, "repairs": ["Remapped parameter 'distance' -> 'distance_meters'"]}
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    lessons = mine_trace_lessons(trace_file)
    assert lessons["turns_scanned"] == 1
    assert lessons["failed_tools"]["buffer_geometry"] == 1

    knowledge_copy = tmp_path / "knowledge.json"
    base_k = json.loads((REPO_ROOT / "src" / "humboldt_geoai" / "data" / "harness_knowledge.json").read_text(encoding="utf-8"))
    base_k["tool_keywords"] = {}
    knowledge_copy.write_text(json.dumps(base_k, indent=2), encoding="utf-8")

    opt = run_self_improvement_loop(knowledge_path=knowledge_copy, trace_path=trace_file, max_rounds=3, apply=True)
    assert opt["improved"] is True
    assert opt["persisted"] is True
    assert opt["final"]["mrr"] >= opt["baseline"]["mrr"]
    assert opt["final"]["recall_at_k"] >= 1.0


def test_workbench_server_eval_route_optimize_and_chat_endpoints(tmp_path):
    store = LayerStore(workspace_dir=str(tmp_path))
    server = create_workbench_server(host="127.0.0.1", port=0, layer_store=store, token=BRIDGE_TOKEN)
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
                                                "distance": "250",
                                            }
                                        ),
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
            {"choices": [{"message": {"content": "Buffered the cathedral zone by 250 m via @layer pipeline."}}]},
        ]
    )
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        st_health, health_data = _http_json(f"{base_url}/api/health")
        assert st_health == 200
        assert "cache_stats" in health_data

        st_route, route_data = _http_json(f"{base_url}/api/route?q=earthquake+seismic&top_k=5")
        assert st_route == 200
        assert any(t["name"] == "query_earthquakes" for t in route_data["tools"])
        assert all("properties" in t.get("parameters", {}) for t in route_data["tools"])

        st_route_p, route_post = _http_json(
            f"{base_url}/api/route",
            method="POST",
            payload={"query": "inaturalist wildlife observation", "top_k": 5},
        )
        assert st_route_p == 200
        assert any(t["name"] == "query_inaturalist_observations" for t in route_post["tools"])

        st_eval, eval_data = _http_json(f"{base_url}/api/eval")
        assert st_eval == 200
        assert eval_data["schema_audit"]["missing_param_types"] == 0
        assert eval_data["routing_eval"]["recall_at_k"] >= 1.0

        st_opt, opt_data = _http_json(f"{base_url}/api/optimize", method="POST", payload={"apply": False, "max_rounds": 2})
        assert st_opt == 200
        assert opt_data["final"]["recall_at_k"] >= 1.0

        st_chat, chat_data = _http_json(
            f"{base_url}/api/chat",
            method="POST",
            payload={"message": "Buffer Strasbourg cathedral by 250 meters"},
        )
        assert st_chat == 200
        assert chat_data["ok"] is True
        assert "Buffered" in chat_data["reply"]
        assert len(chat_data["created_layers"]) == 1
        assert any("Coerced 'distance_meters' str -> number" in r for r in chat_data["trace"][0]["repairs"])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_geoai_cli_eval_and_optimize_json():
    proc_eval = subprocess.run(
        [sys.executable, "-m", "humboldt_geoai.geoai_cli", "eval", "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    rep = json.loads(proc_eval.stdout)
    assert rep["schema_audit"]["missing_param_types"] == 0
    assert rep["arg_repair_eval"]["passed"] == 15
    assert run_harness_eval()["e2e_workflows"]["passed"] >= 6

    proc_opt = subprocess.run(
        [sys.executable, "-m", "humboldt_geoai.geoai_cli", "optimize", "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    opt = json.loads(proc_opt.stdout)
    assert opt["benchmark_size"] == 164
    assert opt["final"]["recall_at_k"] >= 1.0
