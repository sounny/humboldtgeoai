"""Zero-dependency local HTTP JSON bridge connecting workbench.html to all 138 GeoAI tools."""

from __future__ import annotations

import hmac
import ipaddress
import json
import logging
import os
import re
import secrets
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, FrozenSet, Iterable, Optional, Tuple

from humboldt_geoai.agent_harness import (
    HumboldtAgent,
    OpenAICompatibleClient,
    ToolRouter,
    validate_and_repair_call,
)
from humboldt_geoai.geo_cache import ToolResponseCache
from humboldt_geoai.harness_eval import run_harness_eval
from humboldt_geoai.harness_optimizer import run_self_improvement_loop
from humboldt_geoai.layer_store import (
    LayerStore,
    get_default_store,
    is_geojson_layer_payload,
    set_default_store,
)
from humboldt_geoai.llm_config import resolve_llm_config
from humboldt_geoai.mcp_server import SERVER_VERSION
from humboldt_geoai.tool_registry import ToolRegistry, create_registry

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765

_HTTP_OK = 200
_HTTP_NO_CONTENT = 204
_HTTP_BAD_REQUEST = 400
_HTTP_UNAUTHORIZED = 401
_HTTP_FORBIDDEN = 403
_HTTP_NOT_FOUND = 404
_HTTP_TOO_LARGE = 413
_HTTP_UNSUPPORTED_MEDIA_TYPE = 415
_HTTP_BAD_GATEWAY = 502
_DEFAULT_ROUTE_K = 12

_MAX_BODY_BYTES = 10_485_760
_MIN_PORT = 0
_MAX_PORT = 65_535
_LAYER_PREFIX = "/api/layers/"
TOKEN_ENV = "GEOAI_BRIDGE_TOKEN"
_MIN_TOKEN_LEN = 16
_PUBLIC_ORIGINS = ("https://humboldt.sounny.com",)
_ORIGIN_RE = re.compile(r"^https?://[A-Za-z0-9.\-]+(?::\d{1,5})?$|^https?://\[[0-9A-Fa-f:]+\](?::\d{1,5})?$")
_LOOPBACK_NAMES = ("127.0.0.1", "localhost", "[::1]")
_ALLOWED_METHODS = "GET, POST, DELETE, OPTIONS"
_ALLOWED_HEADERS = "Authorization, Content-Type, Accept"
_PUBLIC_PATHS = frozenset({"/api/health"})


def generate_token() -> str:
    """Return a fresh random bearer token for one bridge run."""
    return secrets.token_urlsafe(32)


def normalize_origin(origin: str) -> str:
    """Validate an exact browser origin (scheme, host, optional port); wildcards and paths are refused."""
    cleaned = str(origin).strip().rstrip("/")
    if not _ORIGIN_RE.match(cleaned):
        raise ValueError(
            f"Invalid origin {origin!r}: use an exact origin such as https://example.org or http://localhost:8000 "
            "(no wildcard, path, or null)."
        )
    return cleaned


def build_allowed_origins(port: int, extra: Iterable[str] = ()) -> FrozenSet[str]:
    """Exact-match origin allowlist: the public site, this bridge's own loopback origins, and operator extras."""
    origins = set(_PUBLIC_ORIGINS)
    origins.update(f"http://{name}:{port}" for name in _LOOPBACK_NAMES)
    origins.update(normalize_origin(item) for item in extra)
    return frozenset(origins)


def build_allowed_hosts(bound_host: str, port: int) -> FrozenSet[str]:
    """Host header values accepted by the bridge (defeats DNS rebinding): loopback names plus the bound address."""
    hosts = {f"{name}:{port}" for name in _LOOPBACK_NAMES}
    bound = str(bound_host).strip().lower()
    if bound and bound not in ("0.0.0.0", "::"):
        hosts.add(f"[{bound}]:{port}" if ":" in bound and not bound.startswith("[") else f"{bound}:{port}")
    return frozenset(hosts)


def _resolve_token(token: Optional[str]) -> str:
    chosen = token if token is not None else (os.environ.get(TOKEN_ENV, "").strip() or generate_token())
    if len(chosen) < _MIN_TOKEN_LEN:
        raise ValueError(f"Bridge token must be at least {_MIN_TOKEN_LEN} characters.")
    return chosen


def _bearer_token(header_value: Optional[str]) -> str:
    parts = (header_value or "").split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return ""


def _is_json_content_type(header_value: Optional[str]) -> bool:
    return (header_value or "").split(";", 1)[0].strip().lower() == "application/json"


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
    authenticated: bool = True,
) -> Tuple[int, Dict[str, Any]]:
    """Route GET endpoints for health, tool catalog, eval, routing, and layers."""
    path = urllib.parse.urlparse(raw_path).path
    if path == "/api/health":
        body: Dict[str, Any] = {
            "status": "ok",
            "server": "humboldt-workbench",
            "version": SERVER_VERSION,
            "tool_count": len(registry.list_tool_names()),
            "auth_required": True,
        }
        if authenticated:
            body["layers"] = store.list_layers()
            body["cache_stats"] = cache.stats() if cache is not None else None
        return _HTTP_OK, body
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

    cors_origin: Optional[str] = None

    def _send_cors_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Vary", "Origin")
        if self.cors_origin:
            self.send_header("Access-Control-Allow-Origin", self.cors_origin)
            self.send_header("Access-Control-Allow-Methods", _ALLOWED_METHODS)
            self.send_header("Access-Control-Allow-Headers", _ALLOWED_HEADERS)
            self.send_header("Access-Control-Allow-Private-Network", "true")

    def _write_json(self, status: int, body: Dict[str, Any], extra_headers: Optional[Dict[str, str]] = None) -> None:
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _is_ip_literal_host_on_wildcard_bind(self, host: str) -> bool:
        """On 0.0.0.0/:: binds clients reach the bridge by interface IP; IP-literal Hosts cannot be DNS-rebound."""
        if not getattr(self.server, "workbench_wildcard_bind", False):
            return False
        name, _, port = host.rpartition(":")
        if not name or port != str(self.server.server_address[1]):
            return False
        try:
            ipaddress.ip_address(name.strip("[]"))
        except ValueError:
            return False
        return True

    def _guard_origin_and_host(self) -> bool:
        """Reject foreign Host headers (DNS rebinding) and any Origin outside the exact allowlist."""
        self.cors_origin = None
        host = (self.headers.get("Host") or "").strip().lower()
        if host not in self.server.workbench_allowed_hosts and not self._is_ip_literal_host_on_wildcard_bind(host):
            self._write_json(_HTTP_FORBIDDEN, {"error": "Host header is not allowed for this bridge."})
            return False
        origin = self.headers.get("Origin")
        if origin is None:
            return True
        if origin.strip() not in self.server.workbench_allowed_origins:
            self._write_json(
                _HTTP_FORBIDDEN,
                {"error": "Origin is not allowed. Restart `geoai serve` with --allow-origin to trust another origin."},
            )
            return False
        self.cors_origin = origin.strip()
        return True

    def _has_valid_token(self) -> bool:
        supplied = _bearer_token(self.headers.get("Authorization"))
        expected = self.server.workbench_token
        return bool(supplied) and hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8"))

    def _reject_unauthorized(self) -> None:
        self._write_json(
            _HTTP_UNAUTHORIZED,
            {
                "error": (
                    "Missing or invalid bridge token. "
                    "Send 'Authorization: Bearer <token>' (printed by `geoai serve`)."
                )
            },
            extra_headers={"WWW-Authenticate": "Bearer"},
        )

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
        """Dispatch HTTP requests behind the Host, Origin, content-type and token guards."""
        if not self._guard_origin_and_host():
            return
        if self.command == "OPTIONS":
            self.send_response(_HTTP_NO_CONTENT)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.command not in ("GET", "POST", "DELETE"):
            self._write_json(_HTTP_NOT_FOUND, {"error": f"Unsupported method: {self.command}"})
            return
        if self.command == "POST" and not _is_json_content_type(self.headers.get("Content-Type")):
            self._write_json(_HTTP_UNSUPPORTED_MEDIA_TYPE, {"error": "Content-Type must be application/json."})
            return
        route = urllib.parse.urlparse(self.path).path
        is_public = self.command == "GET" and route in _PUBLIC_PATHS
        authenticated = self._has_valid_token()
        if not authenticated and not is_public:
            self._reject_unauthorized()
            return
        cache = getattr(self.server, "workbench_cache", None)
        if self.command == "GET":
            status, body = _handle_get_request(
                self.server.workbench_registry,
                self.server.workbench_store,
                self.path,
                cache=cache,
                authenticated=authenticated,
            )
            self._write_json(status, body)
            return
        if self.command == "POST":
            body, err = self._read_json_body()
            if err is not None:
                self._write_json(err[0], {"error": err[1]})
                return
            status, resp = _handle_post_request(
                self.server.workbench_registry,
                self.server.workbench_store,
                self.path,
                body or {},
                chat_client=getattr(self.server, "workbench_chat_client", None),
                cache=cache,
            )
            self._write_json(status, resp)
            return
        status, body = _handle_delete_request(self.server.workbench_store, self.path)
        self._write_json(status, body)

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
    token: Optional[str] = None,
    allow_origins: Iterable[str] = (),
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer exposing all Humboldt GeoAI tools over localhost HTTP.

    Every request must carry an allowed Host header and (when sent) an allowed Origin; every endpoint except
    the minimal `/api/health` liveness probe also needs the per-run bearer `token` (random unless given or set
    in GEOAI_BRIDGE_TOKEN). The CORS allowlist is exact-match and never contains a wildcard.
    """
    if port < _MIN_PORT or port > _MAX_PORT:
        raise ValueError(f"Port must be between {_MIN_PORT} and {_MAX_PORT}, got {port}.")
    resolved_token = _resolve_token(token)
    extra_origins = [normalize_origin(item) for item in allow_origins]

    active_store = layer_store
    if active_store is None:
        if workspace:
            active_store = LayerStore(workspace_dir=workspace)
        else:
            active_store = get_default_store()
    set_default_store(active_store)

    db_path = str(active_store.workspace_dir / "tool_cache.sqlite3") if active_store.workspace_dir else None
    server = ThreadingHTTPServer((host, int(port)), WorkbenchRequestHandler)
    bound_port = server.server_address[1]
    server.workbench_registry = registry or create_registry()
    server.workbench_store = active_store
    server.workbench_cache = ToolResponseCache(db_path=db_path)
    server.workbench_chat_client = None
    server.workbench_token = resolved_token
    server.workbench_allowed_origins = build_allowed_origins(bound_port, extra_origins)
    server.workbench_allowed_hosts = build_allowed_hosts(host, bound_port)
    server.workbench_wildcard_bind = str(host).strip() in ("0.0.0.0", "::", "")
    return server


def run_workbench_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    workspace: Optional[str] = None,
    token: Optional[str] = None,
    allow_origins: Iterable[str] = (),
) -> int:
    """Run the local GeoAI Workbench bridge until KeyboardInterrupt."""
    server = create_workbench_server(
        host=host, port=port, workspace=workspace, token=token, allow_origins=allow_origins
    )
    bound_host, bound_port = server.server_address[:2]
    banner = [
        f"Humboldt Workbench local bridge listening at http://{bound_host}:{bound_port} (Ctrl+C to stop)",
        f"Bridge token (paste it into the workbench once): {server.workbench_token}",
        "Allowed origins: " + ", ".join(sorted(server.workbench_allowed_origins)),
    ]
    if bound_host not in ("127.0.0.1", "::1", "localhost"):
        banner.append(f"WARNING: bound to {bound_host}; other machines on the network can reach this port.")
    sys.stderr.write("\n".join(banner) + "\n")
    sys.stderr.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logging.info("Stopping Humboldt Workbench local bridge.")
    finally:
        server.server_close()
    return 0
