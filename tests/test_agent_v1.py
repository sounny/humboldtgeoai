"""Offline mock-LLM tests for SessionStore, HumboldtAgent.stream_turn, and run_mission."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from humboldt_geoai.agent_harness import (
    AgentTurnResult,
    HumboldtAgent,
    trim_messages_preserving_pairs,
)
from humboldt_geoai.geo_cache import ToolResponseCache
from humboldt_geoai.layer_store import LayerStore
from humboldt_geoai.session_store import SessionStore
from humboldt_geoai.tool_registry import create_registry

REPO_ROOT = Path(__file__).resolve().parent.parent


class _ScriptedClient:
    """Deterministic offline OpenAI-compatible mock client."""

    def __init__(self, responses: List[Any]) -> None:
        self._responses = list(responses)
        self.calls: List[Dict[str, Any]] = []

    def create_completion(
        self,
        *,
        model: str,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        self.calls.append(
            {
                "model": model,
                "messages": json.loads(json.dumps(messages)),
                "tools": list(tools),
            }
        )
        if not self._responses:
            return {"choices": [{"message": {"content": "Mission complete."}}]}
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def _assert_valid_tool_pairing(messages: List[Dict[str, Any]]) -> None:
    """Verify every assistant tool_calls block is immediately followed by all matching tool outputs."""
    i = 0
    while i < len(messages):
        msg = messages[i]
        role = msg.get("role")
        assert role != "tool", f"Orphaned tool message at index {i}: {msg}"
        assert role != "function", f"Orphaned function message at index {i}: {msg}"
        if role == "assistant" and msg.get("tool_calls"):
            expected_ids = [str(tc["id"]) for tc in msg["tool_calls"]]
            seen_ids: List[str] = []
            j = i + 1
            while j < len(messages) and messages[j].get("role") == "tool":
                seen_ids.append(str(messages[j].get("tool_call_id")))
                j += 1
            assert seen_ids == expected_ids, f"Mismatched tool pairing: expected {expected_ids}, got {seen_ids}"
            i = j
            continue
        i += 1


def test_session_store_in_memory_and_disk_persistence(tmp_path):
    mem = SessionStore()
    sid_mem = mem.create_session(title="In-Memory Mission", metadata={"env": "test"})
    assert sid_mem.startswith("sess_")
    turn = mem.append_turn(
        sid_mem,
        "Find UTM zone",
        "Zone 32N",
        [{"tool": "detect_optimal_utm", "ok": True, "cached": False, "ms": 1.2, "repairs": []}],
        [],
    )
    assert turn["turn_index"] == 1
    assert mem.get_session(sid_mem)["title"] == "In-Memory Mission"
    assert len(mem.list_sessions()) == 1
    md_mem = mem.export_markdown(sid_mem)
    assert "# In-Memory Mission" in md_mem
    assert "detect_optimal_utm" in md_mem
    assert "\u2014" not in md_mem and "\u2013" not in md_mem

    with pytest.raises(KeyError):
        mem.get_session("sess_does_not_exist")
    with pytest.raises(ValueError):
        mem.get_session("../escape")

    disk = SessionStore(workspace_dir=tmp_path)
    sid_disk = disk.create_session(title="Strasbourg Buffer Study", metadata={"project": "v1"})
    session_file = tmp_path / "sessions" / f"{sid_disk}.json"
    assert session_file.is_file()

    disk.append_turn(
        sid_disk,
        "Buffer cathedral",
        "Buffered by 250 m as @buffer_geometry_1",
        [
            {
                "tool": "buffer_geometry",
                "ok": True,
                "cached": False,
                "ms": 4.5,
                "layer_handle": "@buffer_geometry_1",
                "repairs": ["Coerced 'distance_meters' str -> number"],
            }
        ],
        ["@buffer_geometry_1"],
    )

    reloaded = SessionStore(workspace_dir=tmp_path)
    sessions = reloaded.list_sessions()
    assert len(sessions) == 1
    assert sessions[0]["session_id"] == sid_disk
    assert sessions[0]["turn_count"] == 1
    assert sessions[0]["created_layers"] == ["@buffer_geometry_1"]

    md_disk = reloaded.export_markdown(sid_disk)
    assert "@buffer_geometry_1" in md_disk
    assert "Coerced 'distance_meters' str -> number" in md_disk
    assert "\u2014" not in md_disk and "\u2013" not in md_disk


def test_agent_turn_result_backward_compatibility_defaults():
    res = AgentTurnResult(reply="ok")
    assert res.reply == "ok"
    assert res.plan == []
    assert res.report_markdown == ""
    assert res.session_id is None
    assert res.telemetry == {}


def test_stream_turn_events_and_error_handling(tmp_path):
    reg = create_registry()
    store = LayerStore(workspace_dir=str(tmp_path))
    cache = ToolResponseCache()
    client = _ScriptedClient(
        [
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "tc_1",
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
            {"choices": [{"message": {"content": "Encoded Strasbourg cathedral Plus Code."}}]},
        ]
    )
    agent = HumboldtAgent(registry=reg, client=client, model="mock-v1", layer_store=store, cache=cache, top_k=6)
    events = list(agent.stream_turn("Encode Strasbourg cathedral to Plus Code"))

    # All streamed events must be JSON-serializable for SSE transport.
    json.dumps(events)

    names = [ev["event"] for ev in events]
    assert names == ["route", "tool_start", "tool_end", "reply", "done"]
    assert events[0]["active_tools_count"] >= 6
    assert events[1]["tool"] == "plus_code_convert"
    assert events[2]["ok"] is True
    assert "Encoded" in events[3]["reply"]
    assert events[4]["telemetry"]["step_count"] == 2
    assert events[4]["telemetry"]["tool_calls_count"] == 1

    err_client = _ScriptedClient([RuntimeError("Upstream HTTP 503")])
    err_agent = HumboldtAgent(registry=reg, client=err_client, model="mock-v1", layer_store=store)
    err_events = list(err_agent.stream_turn("Trigger upstream failure"))
    assert [ev["event"] for ev in err_events] == ["route", "error"]
    assert "503" in err_events[1]["error"]


def test_run_mission_multistep_discover_session_and_report(tmp_path):
    reg = create_registry()
    store = LayerStore(workspace_dir=str(tmp_path))
    cache = ToolResponseCache()
    sessions = SessionStore(workspace_dir=tmp_path)
    cathedral_file = str(REPO_ROOT / "examples" / "strasbourg_cathedral_1km.geojson")

    client = _ScriptedClient(
        [
            {
                "choices": [
                    {
                        "message": {
                            "content": "1. Discover buffering tools\n2. Buffer Strasbourg zone and compute geodesic area",
                            "tool_calls": [
                                {
                                    "id": "m1",
                                    "type": "function",
                                    "function": {
                                        "name": "discover_tools",
                                        "arguments": json.dumps({"query": "buffer geometry geodesic area", "limit": 6}),
                                    },
                                }
                            ],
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
                                    "id": "m2",
                                    "type": "function",
                                    "function": {
                                        "name": "buffer_geometry",
                                        "arguments": json.dumps({"geojson": cathedral_file, "distance": "150"}),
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
                            "tool_calls": [
                                {
                                    "id": "m3",
                                    "type": "function",
                                    "function": {
                                        "name": "plus_code_convert",
                                        "arguments": json.dumps(
                                            {"operation": "encode", "latitude": 48.5819, "longitude": 7.7511}
                                        ),
                                    },
                                },
                                {
                                    "id": "m4",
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
                    {"message": {"content": "Buffered cathedral zone into @buffer_geometry_1 and encoded Plus Code."}}
                ]
            },
        ]
    )

    seen_steps: List[Dict[str, Any]] = []
    agent = HumboldtAgent(registry=reg, client=client, model="mock-v1", layer_store=store, cache=cache, top_k=6)
    res = agent.run_mission(
        "Discover spatial tools, buffer Strasbourg cathedral by 150m, and encode Plus Code",
        max_steps=12,
        step_callback=seen_steps.append,
        session_store=sessions,
    )

    assert "Buffered cathedral zone" in res.reply
    assert len(res.trace) == 4
    assert len(seen_steps) == 4
    assert len(res.created_layers) == 1
    assert res.created_layers[0] in res.geojsons
    assert res.session_id is not None
    assert len(res.plan) >= 4
    assert res.telemetry["step_count"] == 4
    assert res.telemetry["tool_calls_count"] == 4
    assert res.telemetry["cache_hits"] == 1
    assert res.telemetry["repairs"] >= 2
    assert res.telemetry["repairs_count"] >= 2
    assert res.telemetry["discovered_tools_count"] == 1
    assert res.telemetry["loop_guard_triggered"] is False
    assert res.telemetry["total_ms"] >= 0.0

    assert "# Humboldt GeoAI Mission Report" in res.report_markdown
    assert res.created_layers[0] in res.report_markdown
    assert "buffer_geometry" in res.report_markdown
    assert "\u2014" not in res.report_markdown and "\u2013" not in res.report_markdown

    stored_session = sessions.get_session(res.session_id)
    assert len(stored_session["turns"]) == 1

    # Reusing the same session_id appends a second turn cleanly.
    client2 = _ScriptedClient([{"choices": [{"message": {"content": "Follow-up confirmed."}}]}])
    agent2 = HumboldtAgent(registry=reg, client=client2, model="mock-v1", layer_store=store)
    res2 = agent2.run_mission("Confirm layer count", session_store=sessions, session_id=res.session_id)
    assert res2.session_id == res.session_id
    assert len(sessions.get_session(res.session_id)["turns"]) == 2


def test_run_mission_repeat_identical_error_loop_guard(tmp_path):
    reg = create_registry()
    store = LayerStore(workspace_dir=str(tmp_path))
    bad_call = {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "id": "bad_1",
                            "type": "function",
                            "function": {
                                "name": "buffer_geometry",
                                "arguments": json.dumps({"geojson": "@missing_layer", "distance_meters": 100}),
                            },
                        }
                    ]
                }
            }
        ]
    }
    client = _ScriptedClient([json.loads(json.dumps(bad_call)) for _ in range(8)])
    agent = HumboldtAgent(registry=reg, client=client, model="mock-v1", layer_store=store)
    res = agent.run_mission("Buffer missing layer", max_steps=10)

    assert res.telemetry["loop_guard_triggered"] is True
    assert res.telemetry["step_count"] == 3
    assert len(res.trace) == 3
    assert "Loop guard halted" in res.reply
    # Second call should have injected loop guard warning into tool output.
    tool_msgs = [m["content"] for m in res.messages if m.get("role") == "tool"]
    assert any("[LOOP GUARD]" in msg for msg in tool_msgs)


def test_trim_messages_preserving_pairs_unit_and_mission(tmp_path):
    msgs = [
        {"role": "system", "content": "System prompt"},
        {"role": "user", "content": "Old question " + ("x" * 120)},
        {"role": "assistant", "content": "Old answer " + ("y" * 120)},
        {"role": "user", "content": "Mission goal"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "a", "arguments": "{}"}},
                {"id": "t2", "type": "function", "function": {"name": "b", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "t1", "name": "a", "content": "out1 " + ("z" * 100)},
        {"role": "tool", "tool_call_id": "t2", "name": "b", "content": "out2 " + ("w" * 100)},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "t3", "type": "function", "function": {"name": "c", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "t3", "name": "c", "content": "latest out"},
    ]
    trimmed, dropped = trim_messages_preserving_pairs(
        msgs, max_chars=450, max_messages=6, preserve_goal_index=3
    )
    assert dropped > 0
    assert trimmed[0]["role"] == "system"
    assert trimmed[1]["content"] == "Mission goal"
    assert trimmed[-1]["content"] == "latest out"
    _assert_valid_tool_pairing(trimmed)

    # End-to-end bounded trimming inside run_mission across multi-step tool calls + long history.
    reg = create_registry()
    store = LayerStore(workspace_dir=str(tmp_path))
    long_history = [
        {"role": "user" if idx % 2 == 0 else "assistant", "content": f"Turn {idx} " + ("h" * 180)}
        for idx in range(8)
    ]
    client = _ScriptedClient(
        [
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "s1",
                                    "type": "function",
                                    "function": {
                                        "name": "plus_code_convert",
                                        "arguments": json.dumps(
                                            {"operation": "encode", "latitude": 48.58, "longitude": 7.75}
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
                            "tool_calls": [
                                {
                                    "id": "s2",
                                    "type": "function",
                                    "function": {
                                        "name": "detect_optimal_utm",
                                        "arguments": json.dumps({"latitude": 48.58, "longitude": 7.75}),
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
            {"choices": [{"message": {"content": "Finished with bounded context."}}]},
        ]
    )
    agent = HumboldtAgent(
        registry=reg,
        client=client,
        model="mock-v1",
        layer_store=store,
        context_char_budget=900,
        max_context_messages=6,
    )
    res = agent.run_mission("Encode and detect UTM", history=long_history, max_steps=6)
    assert res.telemetry["trimmed_messages_count"] > 0
    for call in client.calls:
        _assert_valid_tool_pairing(call["messages"])
        assert call["messages"][0]["role"] == "system"
        assert any(m.get("content") == "Encode and detect UTM" for m in call["messages"])
