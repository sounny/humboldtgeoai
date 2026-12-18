"""`geoai doctor`: environment self-check to paste into a bug report.

Checks the Python version, core and optional dependencies, the tool registry, the LLM configuration (never
printing a key), reachability of the public APIs the live tools depend on, and a real stdio MCP round trip.
A failed network probe is a warning (the machine may be offline or behind a proxy); a missing core
dependency, an empty registry or a broken MCP server is a failure and makes the exit code 1.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

from humboldt_geoai.geoai_version import get_version

MIN_PYTHON = (3, 10)
OK, WARN, FAIL, SKIP = "ok", "warn", "fail", "skip"
_MARKS = {OK: "[ok]  ", WARN: "[warn]", FAIL: "[FAIL]", SKIP: "[--]  "}

CORE_DEPENDENCIES: Sequence[Tuple[str, str]] = (
    ("requests", "requests"),
    ("numpy", "numpy"),
    ("shapely", "shapely"),
    ("pyproj", "pyproj"),
)
OPTIONAL_DEPENDENCIES: Sequence[Tuple[str, str, str]] = (
    ("openai", "openai", "llm"),
    ("geopy", "geopy", "llm"),
    ("gradio", "gradio", "web"),
    ("folium", "folium", "web"),
    ("rasterio", "rasterio", "raster"),
    ("terrio", "terrio", "terrio"),
)
NETWORK_PROBES: Sequence[Tuple[str, str]] = (
    ("Nominatim (geocoding)", "https://nominatim.openstreetmap.org/status.php?format=json"),
    (
        "Open-Meteo (weather, elevation, air quality)",
        "https://api.open-meteo.com/v1/forecast?latitude=48.58&longitude=7.75&current=temperature_2m",
    ),
    ("USGS ComCat (earthquakes)", "https://earthquake.usgs.gov/fdsnws/event/1/version"),
    ("Overpass (OpenStreetMap)", "https://overpass-api.de/api/status"),
)
_MCP_TIMEOUT_SECONDS = 60
_DEFAULT_PROBE_TIMEOUT = 5.0
_HTTP_ERROR_FLOOR = 400
_EXPECTED_DISTANCE_KM = "111.20"


@dataclass
class Check:
    """One doctor finding."""

    group: str
    name: str
    status: str
    detail: str = ""


def _installed_version(dist_name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def check_python() -> List[Check]:
    version = ".".join(str(part) for part in sys.version_info[:3])
    supported = sys.version_info[:2] >= MIN_PYTHON
    detail = f"{version} ({platform.python_implementation()}) on {platform.system()} {platform.machine()}"
    if not supported:
        detail += f"; humboldt-geoai needs Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer"
    return [
        Check("environment", "humboldt-geoai", OK, get_version()),
        Check("environment", "python", OK if supported else FAIL, detail),
    ]


def check_dependencies() -> List[Check]:
    checks: List[Check] = []
    for module_name, dist_name in CORE_DEPENDENCIES:
        try:
            importlib.import_module(module_name)
        except (ImportError, OSError, RuntimeError, AttributeError) as exc:
            checks.append(Check("core dependencies", dist_name, FAIL, f"import failed: {exc}"))
            continue
        checks.append(Check("core dependencies", dist_name, OK, _installed_version(dist_name) or "installed"))
    for module_name, dist_name, extra in OPTIONAL_DEPENDENCIES:
        try:
            importlib.import_module(module_name)
        except ImportError:
            hint = f"not installed (pip install 'humboldt-geoai[{extra}]')"
            checks.append(Check("optional dependencies", dist_name, SKIP, hint))
        except (OSError, RuntimeError, AttributeError, ValueError) as exc:
            checks.append(Check("optional dependencies", dist_name, WARN, f"installed but import failed: {exc}"))
        else:
            checks.append(Check("optional dependencies", dist_name, OK, _installed_version(dist_name) or "installed"))
    return checks


def check_registry() -> List[Check]:
    try:
        from humboldt_geoai.tool_registry import create_registry

        registry = create_registry()
        count = len(registry.list_tool_names())
    except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError, KeyError) as exc:
        return [Check("tools", "registry", FAIL, f"could not build the tool registry: {exc}")]
    status = OK if count else FAIL
    detail = f"{count} tools registered"
    plugins = os.getenv("GEOAI_PLUGIN_MODULES", "").strip()
    if plugins:
        detail += f" (plugins requested: {plugins})"
    return [Check("tools", "registry", status, detail)]


def _redact_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.username or parsed.password:
        host = parsed.hostname or ""
        port = f":{parsed.port}" if parsed.port else ""
        return parsed._replace(netloc=f"{host}{port}").geturl()
    return url


def check_llm_config() -> List[Check]:
    try:
        from humboldt_geoai.llm_config import PROVIDER_PRESETS, missing_api_key_message, resolve_llm_config

        cfg = resolve_llm_config()
    except (ImportError, RuntimeError, AttributeError, ValueError, KeyError) as exc:
        return [Check("llm", "configuration", WARN, f"could not resolve the LLM configuration: {exc}")]
    preset = PROVIDER_PRESETS.get(cfg.provider, {})
    if preset.get("default_api_key") and cfg.api_key == preset["default_api_key"]:
        key_state = "not needed (local default)"
    else:
        key_state = "set" if (cfg.api_key or "").strip().lower() not in {"", "unused"} else "not set"
    detail = f"provider={cfg.provider} model={cfg.model} base_url={_redact_url(cfg.base_url)} api_key={key_state}"
    problem = missing_api_key_message(cfg)
    if problem:
        return [Check("llm", "configuration", WARN, f"{detail}; chat needs a key (tools work without one)")]
    return [Check("llm", "configuration", OK, detail)]


def _probe_url(url: str, timeout: float) -> Tuple[bool, str]:
    request = urllib.request.Request(url, headers={"User-Agent": f"humboldt-geoai-doctor/{get_version()}"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            code = int(getattr(response, "status", 200))
    except urllib.error.HTTPError as exc:
        return exc.code < _HTTP_ERROR_FLOOR, f"HTTP {exc.code}"
    except (urllib.error.URLError, OSError, ValueError) as exc:
        reason = getattr(exc, "reason", exc)
        return False, str(reason)
    return code < _HTTP_ERROR_FLOOR, f"HTTP {code}"


def check_network(timeout: float, probe: Optional[Callable[[str, float], Tuple[bool, str]]] = None) -> List[Check]:
    run_probe = probe or _probe_url
    checks: List[Check] = []
    for label, url in NETWORK_PROBES:
        reachable, detail = run_probe(url, timeout)
        host = urlparse(url).hostname or url
        checks.append(Check("network", label, OK if reachable else WARN, f"{host}: {detail}"))
    return checks


def check_mcp_round_trip() -> List[Check]:
    """Start the real stdio MCP server, list tools and call ``calculate_distance`` once."""
    client = {"name": "geoai-doctor", "version": "0"}
    call = {"name": "calculate_distance", "arguments": {"coordinates": "0,0,0,1"}}
    requests_in: List[Dict[str, Any]] = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": client},
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": call},
    ]
    payload = "\n".join(json.dumps(item) for item in requests_in) + "\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "humboldt_geoai.mcp_server"],
            input=payload,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=_MCP_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [Check("mcp", "stdio self-test", FAIL, f"could not run the MCP server: {exc}")]
    replies: Dict[Any, Dict[str, Any]] = {}
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            replies[message.get("id")] = message
    if proc.returncode != 0 and not replies:
        tail = proc.stderr.strip()[-300:]
        return [Check("mcp", "stdio self-test", FAIL, f"server exited with code {proc.returncode}: {tail}")]
    missing = [i for i in (1, 2, 3) if i not in replies]
    if missing:
        return [Check("mcp", "stdio self-test", FAIL, f"no reply to request id(s) {missing}")]
    tools = (replies[2].get("result") or {}).get("tools") or []
    result = replies[3].get("result") or {}
    if result.get("isError") or _EXPECTED_DISTANCE_KM not in json.dumps(result):
        got = json.dumps(result)[:200]
        return [Check("mcp", "stdio self-test", FAIL, f"calculate_distance returned an unexpected result: {got}")]
    version = ((replies[1].get("result") or {}).get("serverInfo") or {}).get("version", "?")
    detail = f"initialize, tools/list ({len(tools)} listed) and tools/call passed (server {version})"
    return [Check("mcp", "stdio self-test", OK, detail)]


def run_doctor(
    *, offline: bool = False, timeout: float = _DEFAULT_PROBE_TIMEOUT, skip_mcp: bool = False
) -> Dict[str, Any]:
    """Run every check and return ``{"checks": [...], "summary": {...}, "ok": bool}``."""
    checks: List[Check] = []
    checks += check_python()
    checks += check_dependencies()
    checks += check_registry()
    checks += check_llm_config()
    if offline:
        checks.append(Check("network", "reachability", SKIP, "skipped (--offline)"))
    else:
        checks += check_network(timeout)
    if skip_mcp:
        checks.append(Check("mcp", "stdio self-test", SKIP, "skipped (--skip-mcp)"))
    else:
        checks += check_mcp_round_trip()
    summary = {state: sum(1 for c in checks if c.status == state) for state in (OK, WARN, FAIL, SKIP)}
    return {"checks": [asdict(c) for c in checks], "summary": summary, "ok": summary[FAIL] == 0}


def format_report(report: Dict[str, Any]) -> str:
    """Plain-text report meant to be pasted into a GitHub issue code block."""
    lines: List[str] = [f"geoai doctor ({get_version()})"]
    group = None
    for check in report["checks"]:
        if check["group"] != group:
            group = check["group"]
            lines.append("")
            lines.append(group)
        mark = _MARKS.get(check["status"], "[?]   ")
        lines.append(f"  {mark} {check['name']}: {check['detail']}")
    summary = report["summary"]
    lines.append("")
    lines.append(
        f"Summary: {summary[OK]} ok, {summary[WARN]} warning(s), {summary[FAIL]} failure(s), {summary[SKIP]} skipped"
    )
    return "\n".join(lines)
