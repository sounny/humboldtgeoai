"""Zero-dependency stdio Model Context Protocol (MCP) server for Humboldt GeoAI.

Exposes the registered built-in and plugin geospatial tools over newline-delimited
JSON-RPC 2.0 stdio transport so any MCP client (Antigravity, Claude Code, Claude
Desktop, Cursor, VS Code, Gemini CLI) can invoke Humboldt directly.

By default ``tools/list`` shows the ``core`` profile plus the ``search_tools`` and
``describe_tool`` meta tools; every other tool stays callable by name. Use ``--profile full``
or ``--toolsets terrain,raster`` to list more. Stored ``@layer`` handles are exposed as
``layer://<name>`` resources.

Usage:
    geoai mcp
    geoai-mcp --workspace ./.geoai_layers
    geoai-mcp --profile full
    geoai-mcp --toolsets core,terrain
    python mcp_server.py --raw-geojson
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, TextIO, Tuple

from humboldt_geoai.agent_harness import (
    ToolRouter,
    _suggest_tools,
    find_unknown_parameters,
    load_harness_knowledge,
    validate_and_repair_call,
)
from humboldt_geoai.geoai_version import get_version
from humboldt_geoai.layer_store import LayerStore, get_default_store, set_default_store
from humboldt_geoai.mcp_profiles import (
    DEFAULT_PROFILE,
    ENV_PROFILE,
    ENV_TOOLSETS,
    META_TOOLS,
    PROFILES,
    TOOLSET_NAMES,
    ProfileError,
    annotations_for,
    describe_selection,
    in_toolset,
    resolve_selection,
    select_listed_names,
    short_description,
    toolset_of_category,
)
from humboldt_geoai.tool_common import set_paths_unrestricted
from humboldt_geoai.tool_registry import ToolRegistry, create_registry

SERVER_NAME = "humboldt-geoai"
SERVER_VERSION = get_version()
SUPPORTED_PROTOCOL_VERSION = "2024-11-05"

LAYER_URI_PREFIX = "layer://"
LAYER_MIME_TYPE = "application/geo+json"
RESOURCE_NOT_FOUND = -32002
SEARCH_DEFAULT_TOP_K = 8
SEARCH_MAX_TOP_K = 25

_NO_RESPONSE_KEYS = ("result", "error")
_BYTES_PER_UTF8_CHAR_UPPER = 4

_LOG_LEVEL_MAP: Dict[str, int] = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "notice": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
    "critical": logging.CRITICAL,
    "alert": logging.CRITICAL,
    "emergency": logging.CRITICAL,
}

_SUPPORTED_MCP_CLIENTS: Tuple[str, ...] = (
    "claude",
    "cursor",
    "vscode",
    "antigravity",
    "gemini",
)

_PROMPT_SPECS: Dict[str, Dict[str, Any]] = {
    "site_suitability_study": {
        "description": (
            "Multi-criteria site suitability workflow with OSM/DEM inputs, tessellation, MCDA, and web map export."
        ),
        "arguments": [
            {"name": "location", "description": "Study city, region, or bounding area.", "required": True},
            {
                "name": "criteria",
                "description": "Weighted suitability criteria (e.g., transit, elevation, green space).",
                "required": True,
            },
            {"name": "layer", "description": "Optional existing @layer handle or GeoJSON path.", "required": False},
        ],
        "template": (
            "Run a spatial site suitability study for {location} evaluating criteria: {criteria}. "
            "Starting input layer (if provided): {layer}. "
            "Steps: (1) Geocode {location} with geocode_locations or inspect {layer} with inspect_layer; "
            "(2) Harvest candidate features via query_osm_features and generate analysis grid cells via "
            "generate_tessellation; (3) Score candidate cells with spatial_suitability_mcda using normalized "
            "weights; (4) Chain outputs via @layer handles and generate an interactive map with "
            "generate_leaflet_html or export_layer."
        ),
        "defaults": {
            "location": "the target study area",
            "criteria": "proximity, terrain, and land access",
            "layer": "@last (if available)",
        },
    },
    "hazard_exposure_assessment": {
        "description": "Natural hazard exposure assessment combining live feeds, proximity buffers, and hotspots.",
        "arguments": [
            {"name": "location", "description": "Target city, region, or coordinates.", "required": True},
            {
                "name": "hazard_type",
                "description": "Hazard focus (earthquake, flood, wildfire, storm, or all).",
                "required": False,
            },
            {"name": "days", "description": "Lookback window in days for recent events.", "required": False},
        ],
        "template": (
            "Conduct a hazard exposure assessment for {location} focusing on {hazard_type} over the past "
            "{days} days. Steps: (1) Geocode {location} with geocode_locations and build impact buffers via "
            "buffer_geometry; (2) Query live events via query_earthquakes, query_natural_events, and "
            "query_nws_alerts (where applicable); (3) Intersect exposed assets with spatial_join and quantify "
            "clustering via hot_spot_analysis_getis_ord; (4) Summarize affected feature counts and @layers."
        ),
        "defaults": {
            "location": "the target study region",
            "hazard_type": "all natural hazards",
            "days": "30",
        },
    },
    "watershed_hydrology_report": {
        "description": "Terrain hydrology, depression filling, watershed delineation, and river discharge analysis.",
        "arguments": [
            {"name": "location", "description": "Watershed, basin, or coordinate area.", "required": True},
            {"name": "pour_point", "description": "Optional outlet latitude,longitude.", "required": False},
        ],
        "template": (
            "Produce a watershed hydrology report for {location} (outlet/pour point: {pour_point}). "
            "Steps: (1) Acquire DEM data with fetch_elevation_grid (or use an existing DEM grid); "
            "(2) Fill sinks and delineate basins with fill_depressions_and_delineate_watersheds; "
            "(3) Compute D8 flow accumulation, TWI, TRI, and curvature with analyze_terrain_hydrology; "
            "(4) Extract contour isolines via generate_contour_isolines and check river conditions via "
            "query_watershed_flood_discharge and query_usgs_streamgauges."
        ),
        "defaults": {"location": "the target basin", "pour_point": "auto-detected outlet"},
    },
    "urban_accessibility_audit": {
        "description": "Urban service accessibility audit using isochrones, 2SFCA, and street network centrality.",
        "arguments": [
            {"name": "city", "description": "Target city or district.", "required": True},
            {
                "name": "amenity",
                "description": "Target amenity type (e.g., hospital, school, transit).",
                "required": True,
            },
            {
                "name": "travel_minutes",
                "description": "Catchment travel-time threshold in minutes.",
                "required": False,
            },
        ],
        "template": (
            "Run an urban accessibility audit in {city} for '{amenity}' within {travel_minutes} minutes. "
            "Steps: (1) Geocode {city} with geocode_locations and extract supply amenities with query_osm_features; "
            "(2) Build travel-time catchments with generate_isochrone and compute OD travel times via "
            "calculate_route_matrix; (3) Measure spatial access equity using calculate_two_step_fca_accessibility "
            "and street connectivity via analyze_spatial_network_graph; (4) Summarize underserved zones."
        ),
        "defaults": {
            "city": "the target municipality",
            "amenity": "healthcare and transit",
            "travel_minutes": "15",
        },
    },
    "remote_sensing_change_report": {
        "description": "Earth observation STAC search, spectral indices, change detection, and zonal stats.",
        "arguments": [
            {"name": "aoi", "description": "Area of interest as place name, GeoJSON, or @layer.", "required": True},
            {
                "name": "date_range",
                "description": "Comparison dates or window (e.g., 2024-06 to 2025-06).",
                "required": False,
            },
            {
                "name": "index",
                "description": "Primary spectral index (NDVI, NBR, NDWI, NDBI, MNDWI).",
                "required": False,
            },
        ],
        "template": (
            "Generate a remote sensing change report for {aoi} across {date_range} using {index}. "
            "Steps: (1) Search imagery scenes via search_stac_imagery; "
            "(2) Compute spectral indices via calculate_spectral_indices and bi-temporal deltas via "
            "calculate_change_detection; (3) Summarize regional patterns with calculate_raster_zonal_stats, "
            "unsupervised_kmeans_raster, or analyze_ndvi_phenology_timeseries; (4) Report quantitative shifts."
        ),
        "defaults": {"aoi": "@last or target AOI", "date_range": "baseline vs latest period", "index": "NDVI"},
    },
    "spatial_data_qa_audit": {
        "description": "Schema, RFC 7946 winding, OGC geometry validity, CRS/UTM, and attribute QA audit.",
        "arguments": [
            {"name": "layer", "description": "Input GeoJSON string, file path, or @layer handle.", "required": True},
            {
                "name": "required_fields",
                "description": "Optional comma-separated required property names.",
                "required": False,
            },
        ],
        "template": (
            "Perform a comprehensive spatial data QA audit on {layer} (required fields: {required_fields}). "
            "Steps: (1) Inspect layer metadata with inspect_layer and validate RFC 7946 compliance via "
            "validate_geojson_schema; (2) Detect and repair invalid geometries with validate_and_repair_geometries; "
            "(3) Identify optimal metric CRS via detect_optimal_utm and compute shape compactness via "
            "calculate_shape_metrics; (4) Summarize attribute completeness and anomalies with summarize_attributes."
        ),
        "defaults": {"layer": "@last", "required_fields": "none specified"},
    },
}

SEARCH_TOOLS_SCHEMA: Dict[str, Any] = {
    "name": "search_tools",
    "description": (
        "Find Humboldt tools by keyword, including tools not listed in tools/list. Every tool can be "
        "called by name with tools/call. Without arguments, returns the toolsets and their sizes."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Task or capability keywords, for example 'viewshed'."},
            "toolset": {"type": "string", "description": "Limit results to one toolset, for example 'terrain'."},
            "top_k": {"type": "integer", "description": "Maximum matches to return (default 8, max 25)."},
        },
    },
    "outputSchema": {
        "type": "object",
        "properties": {"results": {"type": "array"}, "toolsets": {"type": "object"}},
    },
}
DESCRIBE_TOOL_SCHEMA: Dict[str, Any] = {
    "name": "describe_tool",
    "description": "Return the full description and JSON input schema of any Humboldt tool, listed or not.",
    "inputSchema": {
        "type": "object",
        "properties": {"name": {"type": "string", "description": "Exact tool name."}},
        "required": ["name"],
    },
    "outputSchema": {
        "type": "object",
        "properties": {"name": {"type": "string"}, "inputSchema": {"type": "object"}},
        "required": ["name"],
    },
}
_META_ANNOTATIONS = {"readOnlyHint": True, "openWorldHint": False}


def _jsonrpc_result(req_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _tool_result(
    text: str, *, is_error: bool = False, structured: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    result: Dict[str, Any] = {"content": [{"type": "text", "text": text}], "isError": is_error}
    if structured is not None:
        result["structuredContent"] = structured
    return result


def _signature(tool: Any) -> str:
    params = (tool.parameters or {}).get("properties") or {}
    required = set((tool.parameters or {}).get("required") or [])
    parts = [f"{key}{'*' if key in required else ''}: {spec.get('type', 'string')}" for key, spec in params.items()]
    return f"{tool.name}({', '.join(parts)})"


def _layer_resource_name(handle: str) -> str:
    return handle[1:] if handle.startswith("@") else handle


def _read_exact_utf8_bytes(stream: TextIO, num_bytes: int) -> str:
    """Read `num_bytes` UTF-8 bytes from a text stream without over-reading past the message."""
    if num_bytes <= 0:
        return ""
    chunks: List[str] = []
    bytes_read = 0
    while bytes_read < num_bytes:
        remaining = num_bytes - bytes_read
        chars_to_read = max(1, remaining // _BYTES_PER_UTF8_CHAR_UPPER)
        chunk = stream.read(chars_to_read)
        if not chunk:
            break
        chunks.append(chunk)
        bytes_read += len(chunk.encode("utf-8"))
    return "".join(chunks)


def _write_jsonrpc_message(stdout: TextIO, payload_obj: Dict[str, Any], *, framed: bool) -> None:
    body = json.dumps(payload_obj, ensure_ascii=False)
    if framed:
        byte_len = len(body.encode("utf-8"))
        stdout.write(f"Content-Length: {byte_len}\r\n\r\n{body}")
    else:
        stdout.write(body + "\n")
    stdout.flush()


def build_mcp_client_config(
    client: str = "claude",
    workspace: Optional[str] = None,
    profile: str = DEFAULT_PROFILE,
) -> Dict[str, Any]:
    """Generate a ready-to-paste MCP client configuration dictionary pointing to `geoai-mcp`."""
    normalized = (client or "claude").strip().lower()
    if normalized not in _SUPPORTED_MCP_CLIENTS:
        supported = ", ".join(_SUPPORTED_MCP_CLIENTS)
        raise ValueError(f"Unsupported MCP client '{client}'. Expected one of: {supported}.")

    normalized_profile = (profile or DEFAULT_PROFILE).strip().lower()
    if normalized_profile not in PROFILES:
        raise ValueError(f"Unsupported MCP profile '{profile}'. Expected one of: {', '.join(PROFILES)}.")

    args: List[str] = []
    if workspace:
        args.extend(["--workspace", str(Path(workspace).resolve())])
    args.extend(["--profile", normalized_profile])

    if normalized == "vscode":
        return {
            "servers": {
                SERVER_NAME: {
                    "type": "stdio",
                    "command": "geoai-mcp",
                    "args": args,
                }
            }
        }

    return {
        "mcpServers": {
            SERVER_NAME: {
                "command": "geoai-mcp",
                "args": args,
            }
        }
    }


class HumboldtMCPServer:
    """Minimal, spec-compliant JSON-RPC 2.0 MCP server backed by ToolRegistry."""

    def __init__(
        self,
        registry: Optional[ToolRegistry] = None,
        *,
        compact_layers: bool = True,
        profile: str = DEFAULT_PROFILE,
        toolsets: Optional[Sequence[str]] = None,
        layer_store: Optional[LayerStore] = None,
    ) -> None:
        self.registry = registry or create_registry()
        self.compact_layers = compact_layers
        self.profile = profile if not toolsets else "custom"
        self.toolsets = list(toolsets or [])
        self._layer_store = layer_store
        self._log_level = "warning"
        self._router: Optional[ToolRouter] = None
        self._knowledge: Optional[Dict[str, Any]] = None
        self._listed: List[str] = select_listed_names(
            self.registry.list_tools(), self.profile, self.toolsets
        )

    @property
    def layer_store(self) -> LayerStore:
        return self._layer_store or get_default_store()

    def listed_tool_names(self) -> List[str]:
        return list(self._listed)

    def list_tools_payload(self) -> Dict[str, Any]:
        listed = set(self._listed)
        tools: List[Dict[str, Any]] = []
        for entry in self.registry.list_tools():
            if entry["name"] not in listed:
                continue
            tools.append(
                {
                    "name": entry["name"],
                    "description": entry["description"],
                    "inputSchema": entry["parameters"],
                    "annotations": annotations_for(entry["name"], entry["category"]),
                }
            )
        for schema in (SEARCH_TOOLS_SCHEMA, DESCRIBE_TOOL_SCHEMA):
            tools.append({**schema, "annotations": dict(_META_ANNOTATIONS)})
        return {"tools": tools}

    def _initialize_result(self, params: Dict[str, Any]) -> Dict[str, Any]:
        client_version = params.get("protocolVersion") or SUPPORTED_PROTOCOL_VERSION
        total = len(self.registry.list_tool_names())
        return {
            "protocolVersion": client_version,
            "capabilities": {
                "tools": {"listChanged": False},
                "resources": {"subscribe": False, "listChanged": False},
                "prompts": {"listChanged": False},
                "logging": {},
            },
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            "instructions": (
                f"Humboldt GeoAI provides {total} open geospatial tools (vector geoprocessing, geodesy, "
                "spatial statistics, terrain and hydrology, raster indices, routing, and live open-data "
                f"feeds). This session lists {len(self._listed)} of them "
                f"({describe_selection(self.profile, self.toolsets)}). Every tool is callable by name through "
                "tools/call even when it is not listed: use search_tools to find tools and describe_tool "
                "for a full schema. GeoJSON outputs are stored as @layer handles that can be passed "
                "directly to downstream tools and read as layer:// resources."
            ),
        }

    def _error_result(self, message: str, hint: str, tool: Any = None) -> Dict[str, Any]:
        lines = [f"Error: {message}"]
        structured: Dict[str, Any] = {"error": message}
        if hint:
            lines.append(f"Hint: {hint}")
            structured["repair_hint"] = hint
        if tool is not None:
            signature = _signature(tool)
            lines.append(f"Signature (* = required): {signature}")
            structured["signature"] = signature
        return _tool_result("\n".join(lines), is_error=True, structured=structured)

    def _get_router(self) -> ToolRouter:
        if self._router is None:
            self._knowledge = load_harness_knowledge()
            self._router = ToolRouter(self.registry, knowledge=self._knowledge)
        return self._router

    def _toolset_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for entry in self.registry.list_tools():
            key = toolset_of_category(entry["category"])
            counts[key] = counts.get(key, 0) + 1
        return counts

    def _search_tools(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        query = str(arguments.get("query") or "").strip()
        toolset = str(arguments.get("toolset") or "").strip().lower()
        if toolset and toolset not in TOOLSET_NAMES:
            return self._error_result(
                f"Unknown toolset '{toolset}'.", f"Valid toolsets: {', '.join(TOOLSET_NAMES)}."
            )
        try:
            top_k = int(arguments.get("top_k") or SEARCH_DEFAULT_TOP_K)
        except (TypeError, ValueError):
            return self._error_result("'top_k' must be an integer.", "Pass a number from 1 to 25.")
        top_k = max(1, min(top_k, SEARCH_MAX_TOP_K))

        if not query and not toolset:
            payload: Dict[str, Any] = {
                "toolsets": self._toolset_counts(),
                "hint": "Pass 'query' and/or 'toolset' to list tools. All tools are callable by name.",
            }
            return _tool_result(json.dumps(payload), structured=payload)

        entries = {e["name"]: e for e in self.registry.list_tools()}
        if query:
            ranked = [t.name for t in self._get_router().select_tools(query, top_k=len(entries))]
        else:
            ranked = list(entries)
        if toolset:
            ranked = [n for n in ranked if in_toolset(n, entries[n]["category"], toolset)]
        listed = set(self._listed)
        results = []
        for name in ranked[:top_k]:
            entry = entries[name]
            results.append(
                {
                    "name": name,
                    "toolset": toolset_of_category(entry["category"]),
                    "category": entry["category"],
                    "summary": short_description(entry["description"]),
                    "required": list(entry["parameters"].get("required") or []),
                    "listed": name in listed,
                }
            )
        payload = {"results": results, "hint": "Use describe_tool for a full schema; call any tool by name."}
        return _tool_result(json.dumps(payload), structured=payload)

    def _describe_tool(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        name = str(arguments.get("name") or "").strip()
        tool = self.registry.get_tool(name) if name else None
        if tool is None:
            return self._unknown_tool_result(name)
        category = self.registry.category_of(tool)
        payload = {
            "name": tool.name,
            "description": tool.description,
            "category": category,
            "toolset": toolset_of_category(category),
            "listed": tool.name in set(self._listed),
            "annotations": annotations_for(tool.name, category),
            "inputSchema": tool.parameters,
        }
        return _tool_result(json.dumps(payload), structured=payload)

    def _unknown_tool_result(self, name: str) -> Dict[str, Any]:
        suggestions = _suggest_tools(self.registry, name, self._get_router_knowledge()) if name else []
        hint = "Use search_tools to find tools by keyword."
        if suggestions:
            hint = f"Did you mean: {', '.join(suggestions)}? " + hint
        return self._error_result(f"Unknown tool '{name}'.", hint)

    def _get_router_knowledge(self) -> Dict[str, Any]:
        self._get_router()
        return self._knowledge or {}

    @staticmethod
    def _looks_like_error(text: str) -> bool:
        if text.startswith("Error running "):
            return True
        if text.lstrip().startswith("{"):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                logging.debug("Tool output is not a JSON error payload: %s", exc)
                return False
            return isinstance(parsed, dict) and "error" in parsed and len(parsed) <= 3
        return False

    def _call_tool(self, tool_name: str, arguments: Any) -> Dict[str, Any]:
        if arguments is None:
            arguments = {}
        if tool_name in META_TOOLS:
            if not isinstance(arguments, dict):
                return self._error_result("Tool arguments must be a JSON object.", "Pass an object of named arguments.")
            handler = self._search_tools if tool_name == "search_tools" else self._describe_tool
            return handler(arguments)

        tool = self.registry.get_tool(tool_name)
        if tool is None:
            return self._unknown_tool_result(tool_name)
        if not isinstance(arguments, (dict, str)):
            return self._error_result(
                "Tool arguments must be a JSON object.", "Pass an object of named arguments.", tool
            )

        store = self.layer_store
        check = validate_and_repair_call(self.registry, store, tool_name, arguments)
        if not check["valid"]:
            return self._error_result(check["error"], check.get("repair_hint", ""), tool)
        unknown = find_unknown_parameters(self.registry, tool_name, check["args"])
        if unknown:
            valid = ", ".join((tool.parameters.get("properties") or {}).keys()) or "(none)"
            return self._error_result(
                f"Unknown parameter(s) for {tool_name}: {', '.join(sorted(unknown))}.",
                f"Valid parameters: {valid}.",
                tool,
            )

        output = self.registry.invoke(
            tool_name,
            check["args"],
            compact_layers=self.compact_layers,
            layer_store=self._layer_store,
        )
        text = "" if output is None else str(output)
        is_error = self._looks_like_error(text)
        structured: Optional[Dict[str, Any]] = None
        if text.lstrip().startswith("{"):
            try:
                decoded = json.loads(text)
            except json.JSONDecodeError:
                decoded = None
            if isinstance(decoded, dict):
                structured = decoded
        return _tool_result(text, is_error=is_error, structured=structured)

    def _list_resources(self) -> Dict[str, Any]:
        resources = []
        for meta in self.layer_store.list_layers():
            name = _layer_resource_name(str(meta.get("layer_handle") or meta.get("name")))
            kinds = ", ".join(meta.get("geometry_types") or []) or "no geometry"
            resources.append(
                {
                    "uri": f"{LAYER_URI_PREFIX}{name}",
                    "name": f"@{name}",
                    "description": (
                        f"{meta.get('feature_count', 0)} features ({kinds}) from {meta.get('source_tool', 'manual')}."
                    ),
                    "mimeType": LAYER_MIME_TYPE,
                }
            )
        return {"resources": resources}

    @staticmethod
    def _list_resource_templates() -> Dict[str, Any]:
        return {
            "resourceTemplates": [
                {
                    "uriTemplate": f"{LAYER_URI_PREFIX}{{name}}",
                    "name": "layer",
                    "description": "A stored @layer as GeoJSON. Use 'last' for the most recent layer.",
                    "mimeType": LAYER_MIME_TYPE,
                }
            ]
        }

    def _read_resource(self, req_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        uri = str(params.get("uri") or "")
        if not uri.startswith(LAYER_URI_PREFIX):
            return _jsonrpc_error(req_id, RESOURCE_NOT_FOUND, f"Resource not found: '{uri}'")
        try:
            layer = self.layer_store.get_layer(uri[len(LAYER_URI_PREFIX):])
        except KeyError as exc:
            return _jsonrpc_error(req_id, RESOURCE_NOT_FOUND, f"Resource not found: '{uri}'. {exc.args[0]}")
        contents = [{"uri": uri, "mimeType": LAYER_MIME_TYPE, "text": json.dumps(layer)}]
        return _jsonrpc_result(req_id, {"contents": contents})

    @staticmethod
    def list_prompts_payload() -> Dict[str, Any]:
        prompts = [
            {
                "name": name,
                "description": spec["description"],
                "arguments": spec["arguments"],
            }
            for name, spec in _PROMPT_SPECS.items()
        ]
        return {"prompts": prompts}

    @staticmethod
    def _get_prompt(req_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        prompt_name = str(params.get("name") or "").strip()
        if not prompt_name:
            return _jsonrpc_error(req_id, -32602, "Invalid params: 'name' is required.")
        spec = _PROMPT_SPECS.get(prompt_name)
        if spec is None:
            return _jsonrpc_error(req_id, -32602, f"Unknown prompt: '{prompt_name}'")

        raw_args = params.get("arguments")
        if raw_args is None:
            raw_args = {}
        if not isinstance(raw_args, dict):
            return _jsonrpc_error(req_id, -32602, "Invalid params: 'arguments' must be an object.")

        rendered_args: Dict[str, str] = {}
        for arg_spec in spec["arguments"]:
            arg_name = arg_spec["name"]
            val = raw_args.get(arg_name)
            if val is None or str(val).strip() == "":
                rendered_args[arg_name] = str(spec["defaults"].get(arg_name, arg_name))
            else:
                rendered_args[arg_name] = str(val).strip()

        rendered_text = spec["template"].format(**rendered_args)
        return _jsonrpc_result(
            req_id,
            {
                "description": spec["description"],
                "messages": [{"role": "user", "content": {"type": "text", "text": rendered_text}}],
            },
        )

    def _set_logging_level(self, req_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        raw_level = params.get("level")
        if not raw_level or not isinstance(raw_level, str):
            return _jsonrpc_error(req_id, -32602, "Invalid params: 'level' is required.")
        level = raw_level.strip().lower()
        py_level = _LOG_LEVEL_MAP.get(level)
        if py_level is None:
            allowed = ", ".join(_LOG_LEVEL_MAP.keys())
            return _jsonrpc_error(req_id, -32602, f"Invalid log level '{level}'. Allowed: {allowed}.")
        self._log_level = level
        logging.getLogger().setLevel(py_level)
        return _jsonrpc_result(req_id, {})

    def handle_request(self, message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process one parsed JSON-RPC 2.0 message; return None for notifications and responses."""
        method = message.get("method")
        if "id" not in message:
            return None
        req_id = message["id"]
        if not isinstance(method, str):
            if any(key in message for key in _NO_RESPONSE_KEYS):
                return None
            return _jsonrpc_error(req_id, -32600, "Invalid Request: 'method' must be a string.")
        params = message.get("params") or {}
        if not isinstance(params, dict):
            return _jsonrpc_error(req_id, -32602, "Invalid params: expected an object.")

        if method == "initialize":
            return _jsonrpc_result(req_id, self._initialize_result(params))
        if method == "ping":
            return _jsonrpc_result(req_id, {})
        if method == "tools/list":
            return _jsonrpc_result(req_id, self.list_tools_payload())
        if method == "tools/call":
            if not params.get("name") or not isinstance(params.get("name"), str):
                return _jsonrpc_error(req_id, -32602, "Invalid params: 'name' is required.")
            return _jsonrpc_result(req_id, self._call_tool(params["name"], params.get("arguments")))
        if method == "resources/list":
            return _jsonrpc_result(req_id, self._list_resources())
        if method == "resources/templates/list":
            return _jsonrpc_result(req_id, self._list_resource_templates())
        if method == "resources/read":
            return self._read_resource(req_id, params)
        if method == "prompts/list":
            return _jsonrpc_result(req_id, self.list_prompts_payload())
        if method == "prompts/get":
            return self._get_prompt(req_id, params)
        if method == "logging/setLevel":
            return self._set_logging_level(req_id, params)
        return _jsonrpc_error(req_id, -32601, f"Method not found: '{method}'")

    def _read_framed_body(self, first_header_line: str, stdin: TextIO) -> Tuple[Optional[str], Optional[str]]:
        headers: Dict[str, str] = {}
        line = first_header_line
        while True:
            stripped = line.strip()
            if not stripped:
                break
            if ":" in line:
                key, _, val = line.partition(":")
                headers[key.strip().lower()] = val.strip()
            line = stdin.readline()
            if line == "":
                break

        raw_len = headers.get("content-length")
        if raw_len is None:
            return None, "Missing Content-Length header"
        try:
            length = int(raw_len)
        except ValueError:
            return None, f"Invalid Content-Length header: '{raw_len}'"
        if length < 0:
            return None, f"Negative Content-Length header: {length}"
        return _read_exact_utf8_bytes(stdin, length), None

    def _dispatch_raw_payload(self, raw_json: str) -> Optional[Dict[str, Any]]:
        try:
            msg = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            return _jsonrpc_error(None, -32700, f"Parse error: {exc}")
        if not isinstance(msg, dict):
            return _jsonrpc_error(None, -32600, "Invalid Request")
        try:
            return self.handle_request(msg)
        except (RuntimeError, ValueError, TypeError, LookupError, OSError) as exc:
            logging.exception("Unexpected MCP server error")
            return None if "id" not in msg else _jsonrpc_error(msg["id"], -32603, f"Internal error: {exc}")

    def serve_streams(self, stdin: TextIO, stdout: TextIO) -> int:
        """Serve newline-delimited or Content-Length framed JSON-RPC messages from stdin to stdout."""
        while True:
            raw_line = stdin.readline()
            if raw_line == "":
                break
            stripped = raw_line.strip()
            if not stripped:
                continue

            lower = stripped.lower()
            is_header = lower.startswith("content-length:") or (
                not stripped.startswith("{")
                and not stripped.startswith("[")
                and ":" in stripped
                and stripped.split(":", 1)[0].strip().lower() in {"content-length", "content-type"}
            )
            if is_header:
                body, header_err = self._read_framed_body(raw_line, stdin)
                if header_err is not None or body is None:
                    resp: Optional[Dict[str, Any]] = _jsonrpc_error(
                        None, -32700, f"Parse error: {header_err}"
                    )
                else:
                    resp = self._dispatch_raw_payload(body)
                if resp is not None:
                    _write_jsonrpc_message(stdout, resp, framed=True)
            else:
                resp = self._dispatch_raw_payload(stripped)
                if resp is not None:
                    _write_jsonrpc_message(stdout, resp, framed=False)
        return 0


def run_mcp_server(
    *,
    workspace: Optional[str] = None,
    compact_layers: bool = True,
    profile: Optional[str] = None,
    toolsets: Optional[str] = None,
) -> int:
    """Configure workspace store and run the stdio MCP server loop."""
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.WARNING,
        format="%(levelname)s [humboldt-mcp]: %(message)s",
    )
    try:
        resolved_profile, resolved_toolsets = resolve_selection(profile, toolsets)
    except ProfileError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2
    if workspace:
        set_default_store(LayerStore(workspace_dir=workspace))
    server = HumboldtMCPServer(
        compact_layers=compact_layers, profile=resolved_profile, toolsets=resolved_toolsets
    )
    return server.serve_streams(sys.stdin, sys.stdout)


def add_profile_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the shared ``--profile`` and ``--toolsets`` options to an argument parser."""
    parser.add_argument(
        "--profile",
        choices=PROFILES,
        default=None,
        help=(
            f"Tools to list: 'core' (default, about 15 flagship tools plus search_tools and describe_tool) "
            f"or 'full' (every tool). Unlisted tools stay callable by name. Env: {ENV_PROFILE}."
        ),
    )
    parser.add_argument(
        "--toolsets",
        default=None,
        help=(
            "Comma separated toolsets to list instead of a profile: "
            f"{', '.join(TOOLSET_NAMES)}, or 'all'. Env: {ENV_TOOLSETS}."
        ),
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Humboldt GeoAI as a stdio Model Context Protocol (MCP) server."
    )
    parser.add_argument(
        "--workspace",
        default=None,
        help="Optional directory to persist GeoJSON @layers across tool calls.",
    )
    parser.add_argument(
        "--raw-geojson",
        action="store_true",
        help="Return full raw GeoJSON payloads instead of compact @layer summaries.",
    )
    add_profile_arguments(parser)
    parser.add_argument(
        "--version",
        action="version",
        version=f"geoai-mcp {SERVER_VERSION}",
    )
    parser.add_argument(
        "--allow-paths",
        action="store_true",
        help="Let tools write files anywhere (default: inside --workspace, or the current directory).",
    )
    args = parser.parse_args()
    if args.allow_paths:
        set_paths_unrestricted(True)
    return run_mcp_server(
        workspace=args.workspace,
        compact_layers=not args.raw_geojson,
        profile=args.profile,
        toolsets=args.toolsets,
    )


if __name__ == "__main__":
    raise SystemExit(main())
