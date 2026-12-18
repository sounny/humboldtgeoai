"""Malformed tool-call JSON from an LLM must come back as a tool error, never crash the turn."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import pytest

from humboldt_geoai.agent_harness import HumboldtAgent
from humboldt_geoai.tool_registry import create_registry


class _Client:
    def __init__(self, responses: List[Dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.messages_seen: List[List[Dict[str, Any]]] = []

    def create_completion(self, *, model, messages, tools):
        self.messages_seen.append([dict(m) for m in messages])
        if self._responses:
            return self._responses.pop(0)
        return {"choices": [{"message": {"content": "Recovered."}}]}


def _tool_call(arguments: Any, name: str = "calculate_distance") -> Dict[str, Any]:
    return {
        "choices": [
            {
                "message": {
                    "content": None,
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": name, "arguments": arguments}}
                    ],
                }
            }
        ]
    }


@pytest.fixture
def registry():
    return create_registry()


@pytest.mark.parametrize("bad_arguments", ["{not json", '{"coordinates": ', "[1, 2, 3]", '"just a string"', "42"])
def test_malformed_tool_call_arguments_become_tool_errors(registry, bad_arguments):
    client = _Client([_tool_call(bad_arguments)])
    agent = HumboldtAgent(registry=registry, client=client, model="m")
    turn = agent.run_turn("distance between two points")

    assert turn.reply == "Recovered."
    assert turn.trace and turn.trace[0]["ok"] is False
    tool_msgs = [m for m in client.messages_seen[-1] if m.get("role") == "tool"]
    assert len(tool_msgs) == 1
    payload = json.loads(tool_msgs[0]["content"])
    assert payload["error"]
    assert payload["repair_hint"]


def test_malformed_legacy_function_call_arguments_become_function_errors(registry):
    legacy = {
        "choices": [
            {"message": {"content": None, "function_call": {"name": "calculate_distance", "arguments": "{oops"}}}
        ]
    }
    client = _Client([legacy])
    turn = HumboldtAgent(registry=registry, client=client, model="m").run_turn("distance")
    assert turn.reply == "Recovered."
    fn_msgs = [m for m in client.messages_seen[-1] if m.get("role") == "function"]
    assert fn_msgs and json.loads(fn_msgs[0]["content"])["error"]


def test_malformed_discover_tools_arguments_do_not_crash(registry):
    client = _Client([_tool_call("{bad", name="discover_tools")])
    turn = HumboldtAgent(registry=registry, client=client, model="m").run_turn("find a tool")
    assert turn.reply == "Recovered."
    assert turn.trace[0]["ok"] is False


def test_registry_invoke_reports_invalid_json_as_error_string(registry):
    out = registry.invoke("calculate_distance", "{broken")
    assert out.startswith("Error running calculate_distance:")
    assert "Invalid JSON" in out
