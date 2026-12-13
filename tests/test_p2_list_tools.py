"""ToolRegistry.list_tools and the matching `geoai list-tools` options."""

from __future__ import annotations

import json

import pytest

from humboldt_geoai import geoai_cli
from humboldt_geoai.tool_registry import ToolRegistry, create_registry


@pytest.fixture(scope="module")
def registry():
    return create_registry()


def _toy_registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register_tool(
        name="alpha_tool",
        description="Does alpha things with rasters.",
        parameters={"type": "object", "properties": {"x": {"type": "number", "description": "x"}}, "required": ["x"]},
        handler=lambda args: "a",
        category="Custom",
    )
    reg.register_tool(
        name="beta_tool",
        description="Does beta things with vectors.",
        parameters={"type": "object", "properties": {}},
        handler=lambda args: "b",
    )
    return reg


def test_list_tools_returns_name_description_category_parameters():
    entries = _toy_registry().list_tools()
    assert [e["name"] for e in entries] == ["alpha_tool", "beta_tool"]
    first = entries[0]
    assert set(first) == {"name", "description", "category", "parameters"}
    assert first["category"] == "Custom"
    assert first["parameters"]["required"] == ["x"]
    assert entries[1]["category"] == "Plugins & Other"


def test_list_tools_search_matches_name_and_description_case_insensitively():
    reg = _toy_registry()
    assert [e["name"] for e in reg.list_tools(search="RASTERS")] == ["alpha_tool"]
    assert [e["name"] for e in reg.list_tools(search="beta")] == ["beta_tool"]
    assert reg.list_tools(search="nothing-matches-this") == []


def test_list_tools_category_filter_is_case_insensitive():
    reg = _toy_registry()
    assert [e["name"] for e in reg.list_tools(category="custom")] == ["alpha_tool"]


def test_every_builtin_tool_has_a_real_category(registry):
    entries = registry.list_tools()
    assert len(entries) == len(registry.list_tool_names())
    assert all(e["category"] != "Plugins & Other" for e in entries), [
        e["name"] for e in entries if e["category"] == "Plugins & Other"
    ]


def test_list_tools_matches_openai_functions(registry):
    from_list = [(e["name"], e["description"], e["parameters"]) for e in registry.list_tools()]
    from_fn = [(f["name"], f["description"], f["parameters"]) for f in registry.openai_functions()]
    assert from_list == from_fn


def test_cli_list_tools_json_search_and_category(capsys):
    assert geoai_cli.main(["list-tools", "--json", "--search", "haversine"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload and all("haversine" in (t["name"] + t["description"]).lower() for t in payload)
    assert set(payload[0]) == {"name", "description", "category", "parameters"}

    assert geoai_cli.main(["list-tools", "--json", "--category", "terrain"]) == 0
    names = {t["name"] for t in json.loads(capsys.readouterr().out)}
    assert "analyze_terrain_hydrology" in names
    assert "buffer_geometry" not in names


def test_cli_list_tools_default_output_is_unchanged(capsys):
    assert geoai_cli.main(["list-tools", "--search", "calculate_distance"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out and out[0].startswith("- calculate_distance: ")


def test_cli_list_tools_unknown_category_exits_2_and_names_valid_ones(capsys):
    assert geoai_cli.main(["list-tools", "--category", "no-such-category"]) == 2
    err = capsys.readouterr().err
    assert "Vector Geoprocessing" in err


def test_mcp_tools_list_uses_registry_listing():
    from humboldt_geoai.mcp_server import HumboldtMCPServer

    server = HumboldtMCPServer(registry=_toy_registry(), profile="full")
    names = [t["name"] for t in server.list_tools_payload()["tools"]]
    assert names == ["alpha_tool", "beta_tool", "search_tools", "describe_tool"]
