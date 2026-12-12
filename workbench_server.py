"""Zero-dependency local HTTP JSON bridge connecting workbench.html to all 138 GeoAI tools."""

from __future__ import annotations

import json
import logging
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional, Tuple

from agent_harness import (
    HumboldtAgent,
    OpenAICompatibleClient,
    ToolRouter,
    validate_and_repair_call,
)
from geo_cache import ToolResponseCache
from harness_eval import run_harness_eval
from harness_optimizer import run_self_improvement_loop
from layer_store import (
    LayerStore,
    get_default_store,
    is_geojson_layer_payload,
    set_default_store,
)
from llm_config import resolve_llm_config
from mcp_server import SERVER_VERSION
from tool_registry import ToolRegistry, create_registry

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765

_HTTP_OK = 200
_HTTP_NO_CONTENT = 204
_HTTP_BAD_REQUEST = 400
_HTTP_NOT_FOUND = 404
_HTTP_TOO_LARGE = 413
_HTTP_BAD_GATEWAY = 502
_DEFAULT_ROUTE_K = 12

_MAX_BODY_BYTES = 10_485_760
_MIN_PORT = 0
_MAX_PORT = 65_535
_LAYER_PREFIX = "/api/layers/"
_ALLOWED_CORS_ORIGINS = {
    "https://humboldt.sounny.com",
    "https://sounny.github.io",
}
_LOCAL_ORIGIN_PREFIXES = (
    "http://127.0.0.1",
    "http://localhost",
    "http://[::1]",
)


def _resolve_cors_origin(origin: Optional[str]) -> str:
    """Allow humboldt.sounny.com and loopback browser origins."""
    if not origin:
        return "*"
    cleaned = origin.strip()
    if cleaned in _ALLOWED_CORS_ORIGINS or cleaned.startswith(_LOCAL_ORIGIN_PREFIXES):
        return cleaned
    return "*"


def _decode_json_result(raw_output: Optional[str]) -> Tuple[Any, Optional[Dict[str, Any]]]:
    """Decode tool string output when valid JSON and flag GeoJSON payloads."""
    if raw_output is None:
        return None, None
    stripped = raw_output.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
            geojson = parsed if is_geojson_layer_payload(parsed) else None
            return parsed, geojson
        except json.JSONDecodeError:
            return raw_output, None
    return raw_output, None


def _build_invoke_payload(
    registry: ToolRegistry,
    store: LayerStore,
    payload: Dict[str, Any],
) -> Tuple[int, Dict[str, Any]]:
    """Invoke a registered tool against the shared LayerStore."""
    tool_name = str(payload.get("tool") or "").strip()
    if not tool_name:
        return _HTTP_BAD_REQUEST, {"error": "Missing required 'tool' field."}
    if not registry.get_tool(tool_name):
        return _HTTP_NOT_FOUND, {"error": f"Unknown tool: {tool_name}"}

    args = payload.get("args")
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return _HTTP_BAD_REQUEST, {"error": "'args' must be a JSON object."}

    set_default_store(store)
    check = validate_and_repair_call(registry, store, tool_name, args)
    if not check["valid"]:
        return _HTTP_BAD_REQUEST, {
            "tool": tool_name,
            "ok": False,
            "error": check["error"],
            "repair_hint": check.get("repair_hint", ""),
            "repairs": check.get("repairs", []),
        }

    save_as = payload.get("save_as")
    raw_output = registry.invoke(
        tool_name,
        check["args"],
        compact_layers=False,
        layer_store=store,
        save_as=str(save_as) if save_as else None,
    )
    decoded, geojson = _decode_json_result(raw_output)
    is_error = isinstance(decoded, dict) and bool(decoded.get("error"))
    if isinstance(raw_output, str) and raw_output.startswith(f"Error running {tool_name}:"):
        is_error = True

    layers = store.list_layers()
    layer_handle = layers[-1].get("layer_handle") if (geojson is not None and layers) else None

    return _HTTP_OK, {
        "tool": tool_name,
        "ok": not is_error,
        "result": decoded,
        "raw_text": raw_output,
        "geojson": geojson,
        "layer_handle": layer_handle,
        "repairs": check.get("repairs", []),
        "layers": layers,
    }


def _build_chat_payload(
    registry: ToolRegistry,
    store: LayerStore,
    payload: Dict[str, Any],
    chat_client: Optional[Any] = None,
    cache: Optional[ToolResponseCache] = None,
) -> Tuple[int, Dict[str, Any]]:
    """Execute a routed HumboldtAgent multi-step chat turn via the local bridge."""
    message = str(payload.get("message") or "").strip()
    if not message:
        return _HTTP_BAD_REQUEST, {"error": "Missing required 'message' field."}

    set_default_store(store)
    cfg = resolve_llm_config(
        provider=payload.get("provider"),
        base_url=payload.get("base_url"),
        api_key=payload.get("api_key"),
        model=payload.get("model"),
    )
    client = chat_client or OpenAICompatibleClient(base_url=cfg.base_url, api_key=cfg.api_key)
    top_k = int(payload.get("top_k") or _DEFAULT_ROUTE_K)
    agent = HumboldtAgent(
        registry=registry,
        client=client,
        model=cfg.model,
        layer_store=store,
        cache=cache,
        top_k=top_k,
    )
    try:
        turn = agent.run_turn(message, history=payload.get("history"))
    except (RuntimeError, ValueError) as exc:
        return _HTTP_BAD_GATEWAY, {
            "ok": False,
            "error": str(exc),
            "provider": cfg.provider,
            "model": cfg.model,
        }
    return _HTTP_OK, {
        "ok": True,
        "reply": turn.reply,
        "trace": turn.trace,
        "created_layers": turn.created_layers,
        "geojsons": turn.geojsons,
        "layers": store.list_layers(),
        "schema_tokens_saved_pct": turn.schema_tokens_saved_pct,
        "active_tools_count": turn.active_tools_count,
        "cache_stats": cache.stats() if cache is not None else None,
        "provider": cfg.provider,
        "model": cfg.model,
    }


def _build_route_payload(registry: ToolRegistry, query: str, raw_k: Any) -> Tuple[int, Dict[str, Any]]:
    try:
        top_k = max(1, int(raw_k if raw_k is not None else _DEFAULT_ROUTE_K))
    except (TypeError, ValueError):
        top_k = _DEFAULT_ROUTE_K
    selected = ToolRouter(registry).select_tools(query, top_k=top_k)
    return _HTTP_OK, {
        "query": query,
        "top_k": top_k,
        "tools": [
            {"name": t.name, "description": t.description, "parameters": t.parameters}
            for t in selected
        ],
    }


def _build_upload_payload(store: LayerStore, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    """Store a GeoJSON object from the browser inside LayerStore."""
    geojson_obj = payload.get("geojson")
    if not isinstance(geojson_obj, dict) or not geojson_obj.get("type"):
        return _HTTP_BAD_REQUEST, {"error": "'geojson' must be a valid GeoJSON object."}
    raw_name = payload.get("name")
    layer_name = str(raw_name).strip() if raw_name else None
    meta = store.save_layer(geojson_obj, name=layer_name, source_tool="workbench_upload")
    return _HTTP_OK, {
        "ok": True,
        "layer_handle": meta["layer_handle"],
        "summary": meta,
        "layers": store.list_layers(),
    }


def _handle_get_request(
    registry: ToolRegistry,
    store: LayerStore,
    raw_path: str,
    cache: Optional[ToolResponseCache] = None,
) -> Tuple[int, Dict[str, Any]]:
    """Route GET endpoints for health, tool catalog, eval, routing, and layers."""
    path = urllib.parse.urlparse(raw_path).path
    if path == "/api/health":
        return _HTTP_OK, {
            "status": "ok",
            "server": "humboldt-workbench",
            "version": SERVER_VERSION,
            "tool_count": len(registry.list_tool_names()),
            "layers": store.list_layers(),
            "cache_stats": cache.stats() if cache is not None else None,
        }
    if path == "/api/tools":
        tools = [
            {"name": fn["name"], "description": fn["description"], "parameters": fn["parameters"]}
            for fn in registry.openai_functions()
        ]
        return _HTTP_OK, {"version": SERVER_VERSION, "tool_count": len(tools), "tools": tools}
    if path == "/api/layers":
        return _HTTP_OK, {"layers": store.list_layers()}
    if path == "/api/eval":
        return _HTTP_OK, run_harness_eval(registry=registry)
    if path == "/api/route":
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(raw_path).query)
        query = (qs.get("q") or qs.get("query") or [""])[0]
        raw_k = (qs.get("top_k") or [_DEFAULT_ROUTE_K])[0]
        return _build_route_payload(registry, query, raw_k)
    if path.startswith(_LAYER_PREFIX):
        layer_key = urllib.parse.unquote(path[len(_LAYER_PREFIX) :]).strip()
        try:
            return _HTTP_OK, store.get_layer(layer_key)
        except KeyError as exc:
            return _HTTP_NOT_FOUND, {"error": str(exc)}
    return _HTTP_NOT_FOUND, {"error": f"Unknown endpoint: {path}"}


def _handle_post_request(
    registry: ToolRegistry,
    store: LayerStore,
    raw_path: str,
    payload: Dict[str, Any],
    chat_client: Optional[Any] = None,
    cache: Optional[ToolResponseCache] = None,
) -> Tuple[int, Dict[str, Any]]:
    """Route POST endpoints for tool execution, chat harness, optimizer, and layer upload."""
    path = urllib.parse.urlparse(raw_path).path
    if path == "/api/invoke":
        return _build_invoke_payload(registry, store, payload)
    if path == "/api/layers/upload":
        return _build_upload_payload(store, payload)
    if path == "/api/chat":
        return _build_chat_payload(registry, store, payload, chat_client=chat_client, cache=cache)
    if path == "/api/route":
        query = str(payload.get("q") or payload.get("query") or "")
        return _build_route_payload(registry, query, payload.get("top_k"))
    if path == "/api/optimize":
        trace_path = (store.workspace_dir / "traces.jsonl") if store.workspace_dir else None
        report = run_self_improvement_loop(
            registry=registry,
            trace_path=trace_path,
            max_rounds=int(payload.get("max_rounds") or 3),
            apply=bool(payload.get("apply", False)),
        )
        return _HTTP_OK, report
    return _HTTP_NOT_FOUND, {"error": f"Unknown endpoint: {path}"}


def _handle_delete_request(store: LayerStore, raw_path: str) -> Tuple[int, Dict[str, Any]]:
    """Route DELETE endpoints for clearing or removing stored layers."""
    path = urllib.parse.urlparse(raw_path).path
    if path == "/api/layers":
        cleared = store.clear()
        return _HTTP_OK, {"cleared": cleared, "layers": []}
    if path.startswith(_LAYER_PREFIX):
        layer_key = urllib.parse.unquote(path[len(_LAYER_PREFIX) :]).strip()
        try:
            removed = store.remove_layer(layer_key)
        except KeyError as exc:
            return _HTTP_NOT_FOUND, {"error": str(exc)}
        return _HTTP_OK, {"removed": removed, "layers": store.list_layers()}
    return _HTTP_NOT_FOUND, {"error": f"Unknown endpoint: {path}"}


class WorkbenchRequestHandler(BaseHTTPRequestHandler):
    """HTTP JSON handler for local GeoAI tool execution and @layer sync."""

    server_version = f"HumboldtWorkbench/{SERVER_VERSION}"

    def log_message(self, fmt: str, *args: Any) -> None:
        logging.debug("workbench %s - %s", self.address_string(), fmt % args)

    def _send_cors_headers(self) -> None:
        origin = self.headers.get("Origin")
        self.send_header("Access-Control-Allow-Origin", _resolve_cors_origin(origin))
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Accept")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Vary", "Origin")

    def _write_json(self, status: int, body: Dict[str, Any]) -> None:
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _read_json_body(self) -> Tuple[Optional[Dict[str, Any]], Optional[Tuple[int, str]]]:
        raw_len = self.headers.get("Content-Length") or "0"
        try:
            content_len = int(raw_len)
        except ValueError:
            return None, (_HTTP_BAD_REQUEST, "Invalid Content-Length header.")
        if content_len < 0:
            return None, (_HTTP_BAD_REQUEST, "Negative Content-Length header.")
        if content_len > _MAX_BODY_BYTES:
            return None, (_HTTP_TOO_LARGE, "Request payload exceeds 10 MB limit.")
        if not content_len:
            return {}, None
        raw_bytes = self.rfile.read(content_len)
        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return None, (_HTTP_BAD_REQUEST, f"Invalid JSON request body: {exc}")
        if not isinstance(parsed, dict):
            return None, (_HTTP_BAD_REQUEST, "Request body must be a JSON object.")
        return parsed, None

    def handle_http_request(self) -> None:
        """Dispatch HTTP OPTIONS, GET, POST, and DELETE requests with snake_case method."""
        if self.command == "OPTIONS":
            self.send_response(_HTTP_NO_CONTENT)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.command == "GET":
            cache = self.server.workbench_cache if hasattr(self.server, "workbench_cache") else None
            status, body = _handle_get_request(
                self.server.workbench_registry, self.server.workbench_store, self.path, cache=cache
            )
            self._write_json(status, body)
            return
        if self.command == "POST":
            body, err = self._read_json_body()
            if err is not None:
                self._write_json(err[0], {"error": err[1]})
                return
            chat_client = (
                self.server.workbench_chat_client
                if hasattr(self.server, "workbench_chat_client")
                else None
            )
            cache = self.server.workbench_cache if hasattr(self.server, "workbench_cache") else None
            status, resp = _handle_post_request(
                self.server.workbench_registry,
                self.server.workbench_store,
                self.path,
                body or {},
                chat_client=chat_client,
                cache=cache,
            )
            self._write_json(status, resp)
            return
        if self.command == "DELETE":
            status, body = _handle_delete_request(self.server.workbench_store, self.path)
            self._write_json(status, body)
            return
        self._write_json(_HTTP_NOT_FOUND, {"error": f"Unsupported method: {self.command}"})

    do_OPTIONS = handle_http_request
    do_GET = handle_http_request
    do_POST = handle_http_request
    do_DELETE = handle_http_request


def create_workbench_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    workspace: Optional[str] = None,
    registry: Optional[ToolRegistry] = None,
    layer_store: Optional[LayerStore] = None,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer exposing all Humboldt GeoAI tools over localhost HTTP."""
    if port < _MIN_PORT or port > _MAX_PORT:
        raise ValueError(f"Port must be between {_MIN_PORT} and {_MAX_PORT}, got {port}.")

    active_store = layer_store
    if active_store is None:
        if workspace:
            active_store = LayerStore(workspace_dir=workspace)
        else:
            active_store = get_default_store()
    set_default_store(active_store)

    db_path = str(active_store.workspace_dir / "tool_cache.sqlite3") if active_store.workspace_dir else None
    server = ThreadingHTTPServer((host, int(port)), WorkbenchRequestHandler)
    server.workbench_registry = registry or create_registry()
    server.workbench_store = active_store
    server.workbench_cache = ToolResponseCache(db_path=db_path)
    server.workbench_chat_client = None
    return server


def run_workbench_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    workspace: Optional[str] = None,
) -> int:
    """Run the local GeoAI Workbench bridge until KeyboardInterrupt."""
    server = create_workbench_server(host=host, port=port, workspace=workspace)
    bound_host, bound_port = server.server_address[:2]
    logging.info(
        "Humboldt Workbench local bridge listening at http://%s:%s (Ctrl+C to stop)",
        bound_host,
        bound_port,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logging.info("Stopping Humboldt Workbench local bridge.")
    finally:
        server.server_close()
    return 0
