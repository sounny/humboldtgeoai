"""Zero-dependency stdio Model Context Protocol (MCP) server for Humboldt GeoAI.

Exposes all registered built-in and plugin geospatial tools over newline-delimited
JSON-RPC 2.0 stdio transport so any MCP client (Antigravity, Claude Code, Claude
Desktop, Cursor, VS Code, Gemini CLI) can invoke Humboldt directly.

Usage:
    geoai mcp
    geoai-mcp --workspace ./.geoai_layers
    python mcp_server.py --raw-geojson
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Any, Dict, Optional, TextIO

from geoai_version import get_version
from layer_store import LayerStore, set_default_store
from tool_common import set_paths_unrestricted
from tool_registry import ToolRegistry, create_registry

SERVER_NAME = "humboldt-geoai"
SERVER_VERSION = get_version()
SUPPORTED_PROTOCOL_VERSION = "2024-11-05"


def _jsonrpc_result(req_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


class HumboldtMCPServer:
    """Minimal, spec-compliant JSON-RPC 2.0 MCP server backed by ToolRegistry."""

    def __init__(
        self,
        registry: Optional[ToolRegistry] = None,
        *,
        compact_layers: bool = True,
    ) -> None:
        self.registry = registry or create_registry()
        self.compact_layers = compact_layers

    def list_tools_payload(self) -> Dict[str, Any]:
        tools = [
            {"name": t["name"], "description": t["description"], "inputSchema": t["parameters"]}
            for t in self.registry.list_tools()
        ]
        return {"tools": tools}

    def handle_request(self, message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process a single parsed JSON-RPC 2.0 message and return response or None for notifications."""
        method = message.get("method")
        req_id = message.get("id")
        params = message.get("params") or {}

        # Notifications have no `id` and must not produce a response
        if req_id is None:
            return None

        if method == "initialize":
            client_version = params.get("protocolVersion") or SUPPORTED_PROTOCOL_VERSION
            return _jsonrpc_result(
                req_id,
                {
                    "protocolVersion": client_version,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                    "instructions": (
                        f"Humboldt GeoAI provides {len(self.registry.list_tool_names())} open geospatial "
                        "tools (vector & Turf/PostGIS geometry, "
                        "2SFCA/Huff/segregation urban metrics, great-circle arcs, schema validation, "
                        "attribute tables/expressions/joins, shape compactness & survey sampling, "
                        "PySAL LISA/Geary-C/Fisher-Jenks/Ripley-K/weights/k-means/Kriging/GWR, "
                        "MovingPandas trajectories & OSMnx graphs, Priority-Flood watersheds/contours/focal/reclass/"
                        "cost-path/FRAGSTATS/zonal/viewshed, planetary geodesy & MGRS/UTM/Maidenhead/Plus Codes/"
                        "ECEF/ENU, OSRM routing & OD matrix, live weather/POWER/NWS/USGS/tides/marine/SWPC/"
                        "ISS/ephemeris/OSM landuse/GBIF/Wikipedia/ADS-B/World Bank/Census/earthquakes/EONET, "
                        "STAC/Indices/PCA/K-means/phenology/MCDA, multi-step workflow pipelines, "
                        "and a spatial @layer scratchpad). GeoJSON tool outputs are stored under "
                        "@layer handles that can be passed directly to downstream tools."
                    ),
                },
            )

        if method == "ping":
            return _jsonrpc_result(req_id, {})

        if method == "tools/list":
            return _jsonrpc_result(req_id, self.list_tools_payload())

        if method == "tools/call":
            if not isinstance(params, dict) or not params.get("name"):
                return _jsonrpc_error(req_id, -32602, "Invalid params: 'name' is required.")

            tool_name = str(params["name"])
            arguments = params.get("arguments") or {}
            if not self.registry.has_tool(tool_name):
                return _jsonrpc_error(req_id, -32602, f"Unknown tool: '{tool_name}'")

            output = self.registry.invoke(
                tool_name,
                arguments,
                compact_layers=self.compact_layers,
            )
            text = "" if output is None else str(output)

            is_error = text.startswith("Error running ")
            if not is_error and text.lstrip().startswith("{"):
                try:
                    parsed = json.loads(text)
                    if isinstance(parsed, dict) and "error" in parsed and len(parsed) <= 3:
                        is_error = True
                except json.JSONDecodeError as exc:
                    logging.debug("Tool output is not a JSON error payload: %s", exc)

            return _jsonrpc_result(
                req_id,
                {
                    "content": [{"type": "text", "text": text}],
                    "isError": is_error,
                },
            )

        return _jsonrpc_error(req_id, -32601, f"Method not found: '{method}'")

    def serve_streams(self, stdin: TextIO, stdout: TextIO) -> int:
        """Serve newline-delimited JSON-RPC messages from stdin to stdout."""
        for raw_line in stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
                if not isinstance(msg, dict):
                    resp: Optional[Dict[str, Any]] = _jsonrpc_error(None, -32600, "Invalid Request")
                else:
                    resp = self.handle_request(msg)
            except json.JSONDecodeError as exc:
                resp = _jsonrpc_error(None, -32700, f"Parse error: {exc}")
            except Exception as exc:
                logging.exception("Unexpected MCP server error")
                resp = _jsonrpc_error(None, -32603, f"Internal error: {exc}")

            if resp is not None:
                stdout.write(json.dumps(resp) + "\n")
                stdout.flush()
        return 0


def run_mcp_server(*, workspace: Optional[str] = None, compact_layers: bool = True) -> int:
    """Configure workspace store and run the stdio MCP server loop."""
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.WARNING,
        format="%(levelname)s [humboldt-mcp]: %(message)s",
    )
    if workspace:
        set_default_store(LayerStore(workspace_dir=workspace))
    server = HumboldtMCPServer(compact_layers=compact_layers)
    return server.serve_streams(sys.stdin, sys.stdout)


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
    return run_mcp_server(workspace=args.workspace, compact_layers=not args.raw_geojson)


if __name__ == "__main__":
    raise SystemExit(main())
