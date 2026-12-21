"""Offline unit tests for native multi-provider LLM clients, token/cost telemetry, and trace mining."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

from humboldt_geoai.agent_harness import OpenAICompatibleClient
from humboldt_geoai.geoai_cli import main as cli_main
from humboldt_geoai.harness_optimizer import build_trace_regression_report, mine_trace_lessons
from humboldt_geoai.llm_clients import (
    AnthropicClient,
    GeminiNativeClient,
    OllamaNativeClient,
    create_llm_client,
    estimate_cost_usd,
    extract_token_usage,
)

SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "geocode_locations",
            "description": "Geocode places.",
            "parameters": {"type": "object", "properties": {"locations": {"type": "array"}}, "required": ["locations"]},
        },
    }
]


def _mock_post(payload: dict) -> MagicMock:
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = payload
    return resp


def test_create_llm_client_routing():
    assert isinstance(create_llm_client(provider="anthropic", base_url="https://api.anthropic.com", api_key="k"), AnthropicClient)
    assert isinstance(create_llm_client(provider="gemini", base_url="https://generativelanguage.googleapis.com", api_key="k"), GeminiNativeClient)
    assert isinstance(create_llm_client(provider="gemini", base_url="https://generativelanguage.googleapis.com/v1beta/openai/", api_key="k"), OpenAICompatibleClient)
    assert isinstance(create_llm_client(provider="ollama", base_url="http://localhost:11434", api_key="ollama"), OllamaNativeClient)
    assert isinstance(create_llm_client(provider="ollama", base_url="http://localhost:11434/v1", api_key="ollama"), OpenAICompatibleClient)
    assert isinstance(create_llm_client(provider="openai", base_url="https://api.openai.com/v1", api_key="k"), OpenAICompatibleClient)


def test_anthropic_native_client_normalizes_tool_use_and_usage():
    fake_raw = {
        "content": [
            {"type": "text", "text": "Checking Austin coordinates."},
            {"type": "tool_use", "id": "toolu_1", "name": "geocode_locations", "input": {"locations": ["Austin, TX"]}},
        ],
        "usage": {"input_tokens": 100, "output_tokens": 40},
    }
    with patch("humboldt_geoai.llm_clients.requests.post", return_value=_mock_post(fake_raw)) as mock_post:
        client = AnthropicClient(api_key="test-key")
        out = client.create_completion(
            model="claude-sonnet-4-20250514",
            messages=[{"role": "system", "content": "Be exact"}, {"role": "user", "content": "Geocode Austin"}],
            tools=SAMPLE_TOOLS,
        )
    assert mock_post.call_args.kwargs["headers"]["x-api-key"] == "test-key"
    assert out["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "geocode_locations"
    assert out["usage"] == {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140}


def test_gemini_native_client_normalizes_function_call_and_usage():
    fake_raw = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"functionCall": {"name": "geocode_locations", "args": {"locations": ["Austin, TX"]}}},
                    ]
                }
            }
        ],
        "usageMetadata": {"promptTokenCount": 80, "candidatesTokenCount": 25, "totalTokenCount": 105},
    }
    with patch("humboldt_geoai.llm_clients.requests.post", return_value=_mock_post(fake_raw)) as mock_post:
        client = GeminiNativeClient(api_key="gem-key")
        out = client.create_completion(
            model="gemini-2.5-flash",
            messages=[{"role": "user", "content": "Geocode Austin"}],
            tools=SAMPLE_TOOLS,
        )
    assert mock_post.call_args.kwargs["headers"]["x-goog-api-key"] == "gem-key"
    assert out["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "geocode_locations"
    assert out["usage"] == {"prompt_tokens": 80, "completion_tokens": 25, "total_tokens": 105}


def test_ollama_native_client_and_cost_estimates():
    fake_raw = {
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "geocode_locations", "arguments": {"locations": ["Austin"]}}}],
        },
        "prompt_eval_count": 60,
        "eval_count": 15,
    }
    with patch("humboldt_geoai.llm_clients.requests.post", return_value=_mock_post(fake_raw)):
        client = OllamaNativeClient()
        out = client.create_completion(
            model="llama3.2",
            messages=[{"role": "user", "content": "Geocode Austin"}],
            tools=SAMPLE_TOOLS,
        )
    assert out["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "geocode_locations"
    assert out["usage"] == {"prompt_tokens": 60, "completion_tokens": 15, "total_tokens": 75}
    assert extract_token_usage(fake_raw)["total_tokens"] == 75
    assert estimate_cost_usd("llama3.2", 1000, 1000) == 0.0
    assert estimate_cost_usd("gpt-4o-mini", 1_000_000, 1_000_000) == 0.75
    assert estimate_cost_usd("unknown-custom-model-xyz", 100, 100) is None


def test_mine_trace_lessons_and_cli_eval_traces(tmp_path, capsys):
    trace_file = tmp_path / "traces.jsonl"
    rec = {
        "model": "gpt-4o-mini",
        "trace": [
            {"tool": "query_arcgis_featureserver", "ok": False, "args": {"layer_url": "http://bad"}, "repairs": []},
            {"tool": "query_arcgis_featureserver", "ok": False, "args": {"layer_url": "http://bad"}, "repairs": []},
            {
                "tool": "load_geojson",
                "ok": True,
                "args": {},
                "repairs": ["coerced_int"],
                "audit_warnings": [{"code": "coded_integer_domain", "severity": "warning"}],
            },
        ],
    }
    trace_file.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    lessons = mine_trace_lessons(trace_file)
    assert lessons["turns_scanned"] == 1
    assert lessons["failed_tools"]["query_arcgis_featureserver"] == 2
    assert lessons["repeated_failures"] == [{"tool": "query_arcgis_featureserver", "failure_count": 2}]
    assert lessons["audit_warnings_by_code"]["coded_integer_domain"] == 1
    assert len(lessons["regression_cases"]) == 3

    rep = build_trace_regression_report(trace_file)
    assert rep["exists"] is True

    rc = cli_main(["eval", "--traces", str(trace_file), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["trace_regressions"]["lessons"]["failed_tools"]["query_arcgis_featureserver"] == 2
