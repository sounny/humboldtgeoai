"""Conformance tests that spawn the real ``geoai-mcp`` server and speak JSON-RPC over stdio."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from humboldt_geoai import mcp_profiles
from humboldt_geoai import tool_registry

DEFAULT_TOOLS_LIST_BUDGET_BYTES = 15 * 1024
SESSION_TIMEOUT_S = 120
POINT = '{"type":"Point","coordinates":[7.7381,48.5234]}'


def _server_command() -> List[str]:
    scripts = Path(sys.executable).parent
    for name in ("geoai-mcp", "geoai-mcp.exe"):
        candidate = scripts / name
        if candidate.exists():
            return [str(candidate)]
    return [sys.executable, "-m", "humboldt_geoai.mcp_server"]


def _request(req_id: int, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    message: Dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        message["params"] = params
    return message


def _call(req_id: int, name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    params: Dict[str, Any] = {"name": name}
    if arguments is not None:
        params["arguments"] = arguments
    return _request(req_id, "tools/call", params)


def _session(
    messages: Sequence[Any],
    *,
    args: Sequence[str] = (),
    env: Optional[Dict[str, str]] = None,
    workspace: Optional[Path] = None,
) -> Tuple[Dict[Any, Dict[str, Any]], List[Dict[str, Any]], subprocess.CompletedProcess]:
    """Run one server process: returns (responses by id, all responses in order, process)."""
    full_env = {k: v for k, v in os.environ.items() if not k.startswith("GEOAI_")}
    full_env.update(env or {})
    command = _server_command() + list(args)
    if workspace is not None:
        command += ["--workspace", str(workspace)]
    payload = "".join((m if isinstance(m, str) else json.dumps(m)) + "\n" for m in messages)
    proc = subprocess.run(
        command,
        input=payload,
        capture_output=True,
        text=True,
        timeout=SESSION_TIMEOUT_S,
        cwd=str(REPO_ROOT),
        env=full_env,
    )
    ordered = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    return {r.get("id"): r for r in ordered}, ordered, proc


def _text(response: Dict[str, Any]) -> str:
    return response["result"]["content"][0]["text"]


def _listed_names(response: Dict[str, Any]) -> List[str]:
    return [t["name"] for t in response["result"]["tools"]]


def test_initialize_reports_capabilities_and_profile():
    by_id, _, proc = _session([_request(1, "initialize", {"protocolVersion": "2025-06-18"})])
    assert proc.returncode == 0
    result = by_id[1]["result"]
    assert result["protocolVersion"] == "2025-06-18"
    assert result["serverInfo"]["name"] == "humboldt-geoai"
    assert "tools" in result["capabilities"] and "resources" in result["capabilities"]
    total = len(tool_registry.create_registry().list_tool_names())
    assert f"provides {total} open geospatial tools" in result["instructions"]
    assert "search_tools" in result["instructions"]


def test_default_tools_list_is_core_plus_meta_and_within_byte_budget():
    by_id, ordered, proc = _session([_request(1, "tools/list")])
    assert proc.returncode == 0
    size = len(json.dumps(ordered[0]).encode("utf-8"))
    assert size < DEFAULT_TOOLS_LIST_BUDGET_BYTES, f"default tools/list is {size} bytes"

    names = _listed_names(by_id[1])
    assert names == [n for n in tool_registry.create_registry().list_tool_names() if n in mcp_profiles.CORE_TOOLS] + [
        "search_tools",
        "describe_tool",
    ]
    assert set(mcp_profiles.CORE_TOOLS) <= set(names)
    for tool in by_id[1]["result"]["tools"]:
        assert tool["inputSchema"]["type"] == "object"
        assert "readOnlyHint" in tool["annotations"]


def test_full_profile_lists_every_tool():
    registry_names = tool_registry.create_registry().list_tool_names()
    by_id, _, proc = _session([_request(1, "tools/list")], args=["--profile", "full"])
    assert proc.returncode == 0
    assert _listed_names(by_id[1]) == registry_names + ["search_tools", "describe_tool"]


def test_toolsets_flag_and_environment_select_tools():
    registry = tool_registry.create_registry()
    terrain = [e["name"] for e in registry.list_tools() if mcp_profiles.toolset_of_category(e["category"]) == "terrain"]
    assert terrain

    by_flag, _, proc = _session([_request(1, "tools/list")], args=["--toolsets", "terrain"])
    assert proc.returncode == 0
    assert _listed_names(by_flag[1]) == terrain + ["search_tools", "describe_tool"]

    by_env, _, _ = _session([_request(1, "tools/list")], env={"GEOAI_MCP_TOOLSETS": "core,terrain"})
    listed = set(_listed_names(by_env[1]))
    assert set(terrain) <= listed and set(mcp_profiles.CORE_TOOLS) <= listed

    by_profile_env, _, _ = _session([_request(1, "tools/list")], env={"GEOAI_MCP_PROFILE": "full"})
    assert len(_listed_names(by_profile_env[1])) == len(registry.list_tool_names()) + 2


@pytest.mark.parametrize(
    "args",
    [["--toolsets", "not_a_toolset"], ["--profile", "full", "--toolsets", "terrain"]],
)
def test_invalid_profile_selection_exits_2(args):
    _, _, proc = _session([], args=args)
    assert proc.returncode == 2
    assert proc.stdout == ""
    assert "toolset" in proc.stderr or "profile" in proc.stderr


def test_unlisted_tool_is_callable_by_name_and_returns_structured_content():
    assert "convert_dd_to_dms" not in mcp_profiles.CORE_TOOLS
    by_id, _, _ = _session(
        [
            _call(1, "convert_dd_to_dms", {"coordinates": "48.5234,7.7381"}),
            _call(2, "buffer_geometry", {"geojson": POINT, "distance_meters": 500, "save_as": "conf_buf"}),
        ]
    )
    dms = by_id[1]["result"]
    assert dms["isError"] is False
    assert "48" in dms["content"][0]["text"]

    buf = by_id[2]["result"]
    assert buf["isError"] is False
    assert buf["structuredContent"]["layer_handle"] == "@conf_buf"
    assert json.loads(buf["content"][0]["text"]) == buf["structuredContent"]


def test_bad_calls_return_is_error_with_repair_hints():
    by_id, _, _ = _session(
        [
            _call(1, "no_such_tool"),
            _call(2, "buffer_geometry", {"geojson": POINT}),
            _call(3, "buffer_geometry", {"geojson": POINT, "distance_meters": "far"}),
            _call(4, "calculate_distance", {"coordinates": "1,2,3,4", "bogus": 1}),
            _call(5, "calculate_distance", {"coordinates": "@missing_layer"}),
            _call(6, "buffer_geometry", ["not", "an", "object"]),
        ]
    )
    for req_id in range(1, 7):
        assert "error" not in by_id[req_id], by_id[req_id]
        result = by_id[req_id]["result"]
        assert result["isError"] is True
        assert result["content"][0]["text"].startswith("Error:")

    assert "Hint:" in _text(by_id[1]) and "search_tools" in _text(by_id[1])
    assert "distance_meters" in _text(by_id[2]) and "buffer_geometry(" in _text(by_id[2])
    assert "expects type" in _text(by_id[3])
    assert "bogus" in _text(by_id[4]) and "coordinates" in _text(by_id[4])
    assert "@missing_layer" in _text(by_id[5])
    assert by_id[2]["result"]["structuredContent"]["signature"].startswith("buffer_geometry(")


def test_tool_reported_failure_is_marked_is_error():
    by_id, _, _ = _session([_call(1, "buffer_geometry", {"geojson": "not geojson", "distance_meters": 5})])
    result = by_id[1]["result"]
    assert result["isError"] is True
    assert "neither valid JSON" in result["structuredContent"]["error"]


def test_notifications_get_no_response_and_protocol_errors_keep_codes():
    messages: List[Any] = [
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "method": "tools/list"},
        {"jsonrpc": "2.0", "method": "unknown/notification"},
        {"jsonrpc": "2.0", "method": "tools/call", "params": {"name": "no_such_tool"}},
        _request(1, "ping"),
        _request(2, "unknown/method"),
        _request(3, "tools/call", {}),
        "{not json",
        "[1, 2]",
        _request(4, "ping"),
    ]
    _, ordered, proc = _session(messages)
    assert proc.returncode == 0
    assert [r.get("id") for r in ordered] == [1, 2, 3, None, None, 4]
    assert ordered[0]["result"] == {}
    assert ordered[1]["error"]["code"] == -32601
    assert ordered[2]["error"]["code"] == -32602
    assert ordered[3]["error"]["code"] == -32700
    assert ordered[4]["error"]["code"] == -32600


def test_search_and_describe_tools_reach_unlisted_tools():
    by_id, _, _ = _session(
        [
            _call(1, "search_tools", {"query": "viewshed from an observer on a dem grid"}),
            _call(2, "search_tools", {"toolset": "terrain", "top_k": 3}),
            _call(3, "search_tools"),
            _call(4, "describe_tool", {"name": "calculate_viewshed_grid"}),
            _call(5, "describe_tool", {"name": "calculate_viewshed"}),
            _call(6, "search_tools", {"toolset": "nope"}),
            _call(7, "search_tools", {"toolset": "core", "top_k": 25}),
        ]
    )
    results = by_id[1]["result"]["structuredContent"]["results"]
    assert "calculate_viewshed_grid" in [r["name"] for r in results]
    assert all({"name", "summary", "listed", "toolset"} <= set(r) for r in results)
    assert not [r for r in results if r["name"] == "calculate_viewshed_grid"][0]["listed"]

    terrain = by_id[2]["result"]["structuredContent"]["results"]
    assert len(terrain) == 3 and {r["toolset"] for r in terrain} == {"terrain"}

    assert "terrain" in by_id[3]["result"]["structuredContent"]["toolsets"]

    described = by_id[4]["result"]["structuredContent"]
    assert described["name"] == "calculate_viewshed_grid"
    assert described["inputSchema"]["type"] == "object" and described["listed"] is False

    assert by_id[5]["result"]["isError"] is True
    assert "calculate_viewshed_grid" in _text(by_id[5])
    assert by_id[6]["result"]["isError"] is True

    core = by_id[7]["result"]["structuredContent"]["results"]
    assert {r["name"] for r in core} == set(mcp_profiles.CORE_TOOLS)
    assert all(r["listed"] for r in core)


def test_layers_are_exposed_as_resources(tmp_path):
    by_id, _, proc = _session(
        [
            _request(1, "resources/list"),
            _call(2, "buffer_geometry", {"geojson": POINT, "distance_meters": 250, "save_as": "res_buf"}),
            _request(3, "resources/list"),
            _request(4, "resources/read", {"uri": "layer://res_buf"}),
            _request(5, "resources/read", {"uri": "layer://last"}),
            _request(6, "resources/read", {"uri": "layer://nope"}),
            _request(7, "resources/read", {"uri": "file:///etc/passwd"}),
            _request(8, "resources/templates/list"),
        ],
        workspace=tmp_path,
    )
    assert proc.returncode == 0
    assert by_id[1]["result"]["resources"] == []

    listed = by_id[3]["result"]["resources"]
    assert [r["uri"] for r in listed] == ["layer://res_buf"]
    assert listed[0]["mimeType"] == "application/geo+json"
    assert listed[0]["name"] == "@res_buf"

    contents = by_id[4]["result"]["contents"]
    assert contents[0]["uri"] == "layer://res_buf"
    assert json.loads(contents[0]["text"])["type"] == "FeatureCollection"
    assert by_id[5]["result"]["contents"][0]["text"] == contents[0]["text"]

    assert by_id[6]["error"]["code"] == -32002
    assert by_id[7]["error"]["code"] == -32002
    assert by_id[8]["result"]["resourceTemplates"][0]["uriTemplate"] == "layer://{name}"


def test_annotations_describe_writers_and_live_tools():
    by_id, _, _ = _session([_request(1, "tools/list")], args=["--profile", "full"])
    annotations = {t["name"]: t["annotations"] for t in by_id[1]["result"]["tools"]}

    assert annotations["clear_layers"] == {
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": True,
        "openWorldHint": False,
    }
    assert annotations["export_layer"]["readOnlyHint"] is False
    assert annotations["export_layer"]["destructiveHint"] is False
    assert annotations["buffer_geometry"] == {"readOnlyHint": True, "openWorldHint": False}
    for name in ("geocode_locations", "query_earthquakes", "calculate_route", "calculate_line_of_sight"):
        assert annotations[name]["openWorldHint"] is True, name
    assert annotations["search_tools"]["readOnlyHint"] is True


def test_annotation_tables_only_reference_registered_tools():
    names = set(tool_registry.create_registry().list_tool_names())
    for table in (
        mcp_profiles.CORE_TOOLS,
        mcp_profiles.OPEN_WORLD_TOOLS,
        mcp_profiles.WRITER_TOOLS,
        mcp_profiles.DESTRUCTIVE_TOOLS,
    ):
        assert set(table) <= names
    assert mcp_profiles.DESTRUCTIVE_TOOLS <= mcp_profiles.WRITER_TOOLS
    assert len(mcp_profiles.CORE_TOOLS) <= 16


def test_every_category_maps_to_a_known_toolset():
    registry = tool_registry.create_registry()
    for category in registry.list_categories():
        assert mcp_profiles.toolset_of_category(category) in mcp_profiles.TOOLSET_NAMES


def test_resolve_selection_precedence():
    env = {"GEOAI_MCP_TOOLSETS": "vector", "GEOAI_MCP_PROFILE": "full"}
    assert mcp_profiles.resolve_selection(None, None, {}) == ("core", [])
    assert mcp_profiles.resolve_selection(None, None, env) == ("custom", ["vector"])
    assert mcp_profiles.resolve_selection("core", None, env) == ("core", [])
    assert mcp_profiles.resolve_selection(None, "raster,all", env) == ("full", [])
    assert mcp_profiles.resolve_selection(None, None, {"GEOAI_MCP_PROFILE": "full"}) == ("full", [])
    with pytest.raises(mcp_profiles.ProfileError):
        mcp_profiles.resolve_selection("full", "vector", {})
    with pytest.raises(mcp_profiles.ProfileError):
        mcp_profiles.resolve_selection(None, None, {"GEOAI_MCP_PROFILE": "huge"})
