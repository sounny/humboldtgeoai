"""Unified command-line interface and GeoAI harness for Humboldt."""

from __future__ import annotations

import argparse
import difflib
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NoReturn, Sequence

from humboldt_geoai.agent_harness import (
    HumboldtAgent,
    OpenAICompatibleClient,
    find_unknown_parameters,
    validate_and_repair_call,
)
from humboldt_geoai.doctor import format_report, run_doctor
from humboldt_geoai.geo_cache import ToolResponseCache
from humboldt_geoai.geoai_version import get_version
from humboldt_geoai.harness_eval import format_eval_summary, run_harness_eval
from humboldt_geoai.harness_optimizer import build_trace_regression_report, run_self_improvement_loop
from humboldt_geoai.llm_clients import create_llm_client
from humboldt_geoai.layer_store import LayerStore, get_default_store, set_default_store
from humboldt_geoai.llm_config import (
    PROVIDER_PRESETS,
    explicit_or_none,
    missing_api_key_message,
    resolve_api_key,
    resolve_base_url,
    resolve_llm_config,
    resolve_model,
)
from humboldt_geoai.mcp_profiles import DEFAULT_PROFILE, PROFILES
from humboldt_geoai.mcp_server import add_profile_arguments, build_mcp_client_config, run_mcp_server
from humboldt_geoai.session_store import SessionStore
from humboldt_geoai.tool_common import set_paths_unrestricted
from humboldt_geoai.tool_registry import create_registry
from humboldt_geoai.workbench_server import DEFAULT_HOST, DEFAULT_PORT, run_workbench_server

_DEFAULT_MISSION_MAX_STEPS = 12
_DEFAULT_TOP_K = 12
_HISTORY_LIMIT = 20
_MCP_CLIENTS = ("claude", "cursor", "vscode", "antigravity", "gemini")

SYSTEM_PROMPT = (
    "You are Humboldt, an expert GIS, Remote Sensing, and GeoAI Agent named after "
    "Alexander von Humboldt. Always use the provided tools for geospatial tasks and "
    "never fabricate coordinates, elevations, routes, or statistics. "
    "Spatial tools automatically store GeoJSON outputs as @layer handles (such as "
    "'@query_osm_features_1' or '@last'). Pass those @layer handles directly into "
    "downstream tools (buffer_geometry, spatial_overlay, spatial_join, clip_features, "
    "calculate_geodesic_geometry, export_layer) instead of copying raw GeoJSON arrays."
)

TEXT_FIELD_BY_TOOL = {
    "load_geojson": "geojson",
    "load_kml": "kml",
    "load_csv": "csv",
}


class GeoaiArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that suggests the closest subcommand for a mistyped one."""

    def error(self, message: str) -> NoReturn:
        match = re.search(r"invalid choice: '([^']*)' \(choose from (.*)\)", message)
        hint = ""
        if match:
            choices = [c.strip().strip("'") for c in match.group(2).split(",")]
            close = difflib.get_close_matches(match.group(1), choices, n=1, cutoff=0.6)
            if close:
                hint = f"\nDid you mean '{close[0]}'?"
        self.print_usage(sys.stderr)
        self.exit(2, f"{self.prog}: error: {message}{hint}\n")


_COORD_COMMANDS = {"reverse", "dms", "distance"}
_NEGATIVE_COORD_TOKEN = re.compile(r"^-\d+(\.\d*)?\s*[,;]")


def _normalize_argv(argv: Sequence[str]) -> List[str]:
    """Route negative-looking coordinates (``-33.9,151.2``) to ``--coords`` so argparse keeps them as values."""
    out: List[str] = []
    in_coord_command = False
    skip = False
    for i, token in enumerate(argv):
        if skip:
            skip = False
            continue
        if token == "--":
            out.extend(argv[i:])
            break
        if not in_coord_command and token in _COORD_COMMANDS:
            in_coord_command = True
            out.append(token)
            continue
        if in_coord_command and token == "--coords" and i + 1 < len(argv):
            out.append(f"--coords={argv[i + 1]}")
            skip = True
            continue
        if in_coord_command and _NEGATIVE_COORD_TOKEN.match(token):
            out.append(f"--coords={token}")
            continue
        out.append(token)
    return out


def _build_parser() -> argparse.ArgumentParser:
    parser = GeoaiArgumentParser(
        prog="geoai",
        description="GeoAI CLI, Spatial Harness, LLM Chat, and stdio MCP Server.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"geoai {get_version()}",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=os.getenv("HUMBOLDT_DEBUG", "0") in ("1", "true", "True"),
        help="Enable debug logging.",
    )
    parser.add_argument(
        "--workspace",
        default=os.getenv("GEOAI_LAYER_DIR") or None,
        help="Directory to persist @layer GeoJSON files across commands.",
    )

    parser.add_argument(
        "--allow-paths",
        action="store_true",
        help=(
            "Let tools write files anywhere (default: output paths must stay inside the workspace, "
            "or the current directory when no workspace is set)."
        ),
    )

    subparsers = parser.add_subparsers(dest="command")

    list_tools_cmd = subparsers.add_parser("list-tools", help="List registered tools and exit.")
    list_tools_cmd.add_argument(
        "--search", default="", help="Only tools whose name or description contains every given word."
    )
    list_tools_cmd.add_argument(
        "--category", default="", help="Only tools in this category (for example 'Surface & Terrain' or 'terrain')."
    )
    list_tools_cmd.add_argument(
        "--json", action="store_true", help="Print name, description, category, and parameters as JSON."
    )

    describe_tool = subparsers.add_parser(
        "describe-tool", help="Print the JSON parameter schema for a registered tool."
    )
    describe_tool.add_argument("tool_name", help="Registered tool name.")

    layers_cmd = subparsers.add_parser(
        "layers", help="List spatial @layers stored in the active workspace."
    )
    layers_cmd.add_argument("--clear", action="store_true", help="Clear all stored layers.")

    run_tool = subparsers.add_parser("run-tool", help="Run any registered tool by name.")
    run_tool.add_argument("tool_name", help="Registered tool name.")
    run_tool.add_argument(
        "--arg",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Named tool argument as KEY=VALUE (repeatable). Value is parsed as JSON if valid, else kept as string.",
    )
    run_tool.add_argument(
        "--args-file",
        default="",
        help="Path to a UTF-8 JSON file containing a tool arguments object (- reads stdin).",
    )
    run_tool.add_argument(
        "--args-json",
        default="",
        help='JSON object of named arguments (e.g. \'{"latitude": 48.5, "longitude": 7.7}\'); - reads stdin.',
    )
    run_tool.add_argument(
        "--payload",
        default="",
        help="Primary string payload (or JSON args object) for the tool (- reads stdin).",
    )
    run_tool.add_argument(
        "--adm",
        default="ADM0",
        help="Administrative level for fetch_geo_boundaries (default ADM0).",
    )
    run_tool.add_argument(
        "--save-as",
        default=None,
        help="Optional @layer name to save GeoJSON output under in the workspace.",
    )
    run_tool.add_argument(
        "--compact",
        action="store_true",
        help="Return compact @layer summary JSON instead of raw GeoJSON.",
    )

    for cmd_name, help_text in [
        ("geocode", "Geocode newline/semicolon-separated locations."),
        ("reverse", "Reverse geocode lat,lon pairs."),
        ("dms", "Convert decimal degree lat,lon pairs to DMS."),
        ("distance", "Compute haversine distances from lat1,lon1,lat2,lon2 pairs."),
    ]:
        cmd = subparsers.add_parser(cmd_name, help=help_text)
        cmd.add_argument(
            "value",
            nargs="?",
            default="",
            help="Input text. Use - or omit it to read stdin.",
        )
        if cmd_name in _COORD_COMMANDS:
            cmd.add_argument(
                "--coords",
                default="",
                help="Same as the positional input; use for values starting with a minus sign.",
            )

    boundaries = subparsers.add_parser(
        "boundaries",
        help="Fetch boundary coordinates from geoBoundaries by ISO code.",
    )
    boundaries.add_argument("iso", help="ISO 3166-1 alpha-3 code, e.g., USA")
    boundaries.add_argument("--adm", default="ADM0", help="Admin level (ADM0/ADM1/...)")

    mcp_cmd = subparsers.add_parser(
        "mcp",
        help="Run Humboldt as a zero-dependency stdio Model Context Protocol (MCP) server.",
    )
    mcp_cmd.add_argument(
        "--raw-geojson",
        action="store_true",
        help="Return raw GeoJSON payloads instead of compact @layer summaries.",
    )
    add_profile_arguments(mcp_cmd)

    mcp_cfg_cmd = subparsers.add_parser(
        "mcp-config",
        help="Generate ready-to-paste MCP client configuration JSON.",
    )
    mcp_cfg_cmd.add_argument(
        "--client",
        choices=_MCP_CLIENTS,
        default="claude",
        help="Target MCP client format (default: claude).",
    )
    mcp_cfg_cmd.add_argument(
        "--profile",
        choices=PROFILES,
        default=DEFAULT_PROFILE,
        help=f"MCP profile to configure in generated args (default: {DEFAULT_PROFILE}).",
    )

    mission_cmd = subparsers.add_parser(
        "mission",
        help="Run an autonomous multi-step GeoAI mission.",
    )
    mission_cmd.add_argument("goal", nargs="+", help="Mission goal prompt.")
    mission_cmd.add_argument(
        "--report",
        default=None,
        help="Optional file path to write the Markdown mission report.",
    )
    mission_cmd.add_argument(
        "--max-steps",
        type=int,
        default=int(os.getenv("HUMBOLDT_MAX_STEPS", _DEFAULT_MISSION_MAX_STEPS)),
        help=f"Maximum mission steps (default: {_DEFAULT_MISSION_MAX_STEPS}).",
    )
    mission_cmd.add_argument(
        "--provider",
        choices=["auto", *PROVIDER_PRESETS.keys()],
        default=None,
        help="LLM provider preset.",
    )
    mission_cmd.add_argument("--base-url", default=None, help="OpenAI-compatible API base URL.")
    mission_cmd.add_argument("--api-key", default=None, help="API key.")
    mission_cmd.add_argument("--model", default=None, help="Model name.")
    mission_cmd.add_argument(
        "--top-k",
        type=int,
        default=_DEFAULT_TOP_K,
        help=f"Initial routed tools count (default: {_DEFAULT_TOP_K}).",
    )
    mission_cmd.add_argument("--session-id", default=None, help="Existing session ID to append to.")
    mission_cmd.add_argument("--json", action="store_true", help="Print full JSON mission output.")

    sessions_cmd = subparsers.add_parser(
        "sessions",
        help="List, inspect, or export persisted Humboldt sessions.",
    )
    sessions_sub = sessions_cmd.add_subparsers(dest="sessions_command")
    sessions_list = sessions_sub.add_parser("list", help="List saved sessions.")
    sessions_list.add_argument("--json", action="store_true", help="Print JSON output.")
    sessions_show = sessions_sub.add_parser("show", help="Show full JSON for a session.")
    sessions_show.add_argument("session_id", help="Session ID.")
    sessions_export = sessions_sub.add_parser("export", help="Export a session as Markdown.")
    sessions_export.add_argument("session_id", help="Session ID.")
    sessions_export.add_argument("--out", default=None, help="Output Markdown file path.")

    serve_cmd = subparsers.add_parser(
        "serve",
        help="Start local HTTP bridge so https://humboldt.sounny.com/workbench.html can run every registered tool.",
    )
    serve_cmd.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"Bind address for the local workbench bridge (default: {DEFAULT_HOST}).",
    )
    serve_cmd.add_argument(
        "--allow-origin",
        action="append",
        default=[],
        metavar="ORIGIN",
        help=(
            "Also accept this exact browser origin, for example http://localhost:8000 when serving workbench.html "
            "locally (repeatable; wildcards are refused). A per-run bearer token is printed at startup; "
            "set GEOAI_BRIDGE_TOKEN to choose it."
        ),
    )
    serve_cmd.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Port for the local workbench bridge (default: {DEFAULT_PORT}).",
    )

    eval_cmd = subparsers.add_parser(
        "eval",
        help="Run the Humboldt GeoAI harness self-improvement audit and benchmarks.",
    )
    eval_cmd.add_argument("--json", action="store_true", help="Print full JSON report.")
    eval_cmd.add_argument("--top-k", type=int, default=12, help="Top-K tools for dynamic router audit (default: 12).")
    eval_cmd.add_argument(
        "--traces",
        nargs="?",
        const="traces.jsonl",
        default=None,
        help="Optional path to traces.jsonl to mine failures and spatial audit warnings into regression specs.",
    )

    opt_cmd = subparsers.add_parser(
        "optimize",
        help="Run regression-gated closed-loop optimization over harness_knowledge.json.",
    )
    opt_cmd.add_argument("--apply", action="store_true", help="Persist improved knowledge to harness_knowledge.json.")
    opt_cmd.add_argument("--max-rounds", type=int, default=5, help="Maximum optimization rounds (default: 5).")
    opt_cmd.add_argument("--json", action="store_true", help="Print full optimizer JSON report.")

    doctor_cmd = subparsers.add_parser(
        "doctor",
        help="Check Python, dependencies, API reachability and the MCP server; paste the output into bug reports.",
    )
    doctor_cmd.add_argument("--json", action="store_true", help="Print the report as JSON.")
    doctor_cmd.add_argument("--offline", action="store_true", help="Skip the network reachability probes.")
    doctor_cmd.add_argument("--skip-mcp", action="store_true", help="Skip the stdio MCP server self-test.")
    doctor_cmd.add_argument(
        "--timeout", type=float, default=5.0, help="Seconds to wait for each network probe (default: 5)."
    )

    chat = subparsers.add_parser(
        "chat",
        help="Start interactive LLM + spatial harness chat (Humboldt mode).",
    )
    chat.add_argument(
        "--provider",
        choices=["auto", *PROVIDER_PRESETS.keys()],
        default=None,
        help="LLM provider preset (auto detects OpenAI, Gemini, OpenRouter, or Ollama).",
    )
    chat.add_argument("--base-url", default=resolve_base_url(), help="OpenAI-compatible API base URL.")
    chat.add_argument("--api-key", default=resolve_api_key(), help="API key.")
    chat.add_argument("--model", default=resolve_model(), help="Model name.")
    chat.add_argument(
        "--max-steps",
        type=int,
        default=int(os.getenv("HUMBOLDT_MAX_STEPS", 5)),
        help="Maximum consecutive tool calls per user turn (default: 5).",
    )

    return parser


def _read_value_or_stdin(value: str) -> str:
    if value == "-":
        return sys.stdin.read().strip()
    if value:
        return value
    if not sys.stdin.isatty():
        return sys.stdin.read().strip()
    return ""


def _parse_kv_arg(entry: str) -> tuple[str, Any]:
    """Parse a KEY=VALUE CLI argument, decoding VALUE as JSON when valid."""
    if "=" not in entry:
        raise ValueError(f"--arg must be KEY=VALUE (got '{entry}').")
    key, raw_val = entry.split("=", 1)
    key = key.strip()
    if not key:
        raise ValueError(f"--arg key cannot be empty (got '{entry}').")
    try:
        val = json.loads(raw_val)
    except json.JSONDecodeError:
        val = raw_val
    return key, val


def _tool_args_for(
    tool_name: str,
    payload: str,
    adm: str = "ADM0",
    args_json: str = "",
    args_file: str = "",
    kv_args: list[str] | None = None,
) -> Dict[str, Any]:
    if args_file or args_json or kv_args:
        merged: Dict[str, Any] = {}
        if args_file:
            try:
                if args_file == "-":
                    file_obj = json.loads(sys.stdin.read())
                else:
                    with open(args_file, "r", encoding="utf-8") as fh:
                        file_obj = json.load(fh)
            except OSError as exc:
                raise ValueError(f"Could not read --args-file '{args_file}': {exc}") from exc
            except json.JSONDecodeError as exc:
                raise ValueError(f"--args-file '{args_file}' is not valid JSON: {exc}") from exc
            if not isinstance(file_obj, dict):
                raise ValueError(f"--args-file '{args_file}' must contain a JSON object.")
            merged.update(file_obj)
        if args_json:
            try:
                parsed = json.loads(sys.stdin.read() if args_json == "-" else args_json)
            except json.JSONDecodeError as exc:
                raise ValueError(f"--args-json is not valid JSON: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError("--args-json must be a JSON object.")
            merged.update(parsed)
        for entry in kv_args or []:
            k, v = _parse_kv_arg(entry)
            merged[k] = v
        return merged

    if tool_name == "geocode_locations":
        return {"locations": payload}
    if tool_name in {"convert_dd_to_dms", "reverse_geocode_coordinates", "calculate_distance"}:
        return {"coordinates": payload}
    if tool_name in TEXT_FIELD_BY_TOOL:
        return {TEXT_FIELD_BY_TOOL[tool_name]: payload}
    if tool_name == "fetch_geo_boundaries":
        return {"iso": payload, "adm": adm}

    stripped = (payload or "").strip()
    if stripped.startswith("@"):
        return {"geojson": stripped}
    if stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                if parsed.get("type") in (
                    "FeatureCollection",
                    "Feature",
                    "Point",
                    "LineString",
                    "Polygon",
                    "MultiPoint",
                    "MultiLineString",
                    "MultiPolygon",
                ):
                    return {"geojson": stripped}
                return parsed
        except json.JSONDecodeError as exc:
            logging.debug("Tool payload is not JSON, passing it through as plain input: %s", exc)
    return {"input": payload}


def _fit_payload_to_schema(registry, tool_name: str, tool_args: Dict[str, Any]) -> Dict[str, Any]:
    """Map the generic ``{"input": ...}`` fallback onto the tool's only required parameter."""
    if set(tool_args) != {"input"}:
        return tool_args
    tool = registry.get_tool(tool_name)
    props = (tool.parameters.get("properties") or {}) if tool else {}
    if "input" in props:
        return tool_args
    required = list((tool.parameters.get("required") or [])) if tool else []
    if len(required) == 1:
        return {required[0]: tool_args["input"]}
    return tool_args


def _print_tool_usage_error(registry, tool_name: str, lines: List[str]) -> None:
    tool = registry.get_tool(tool_name)
    for line in lines:
        print(line, file=sys.stderr)
    if tool:
        print(f"Parameters for {tool_name}:", file=sys.stderr)
        print(json.dumps(tool.parameters, indent=2), file=sys.stderr)


def _check_tool_args(registry, tool_name: str, tool_args: Dict[str, Any]) -> Dict[str, Any] | None:
    """Validate and repair CLI arguments; print the schema and a hint to stderr and return None on failure."""
    tool = registry.get_tool(tool_name)
    required = set((tool.parameters.get("required") or [])) if tool else set()
    tool_args = {k: v for k, v in tool_args.items() if not (k in required and v == "")}
    unknown = find_unknown_parameters(registry, tool_name, tool_args)
    if unknown:
        valid = ", ".join((registry.get_tool(tool_name).parameters.get("properties") or {}).keys())
        _print_tool_usage_error(
            registry,
            tool_name,
            [
                f"Error: unknown parameter(s) for {tool_name}: {', '.join(sorted(unknown))}.",
                f"Hint: valid parameters are: {valid or '(none)'}.",
            ],
        )
        return None
    check = validate_and_repair_call(registry, get_default_store(), tool_name, tool_args)
    if not check["valid"]:
        _print_tool_usage_error(
            registry,
            tool_name,
            [f"Error: {check['error']}", f"Hint: {check.get('repair_hint', '')}".rstrip()],
        )
        return None
    for note in check.get("repairs") or []:
        logging.debug("Repaired %s call: %s", tool_name, note)
    return check["args"]


def _run_tool_command(args: argparse.Namespace, registry) -> int:
    if args.command == "geocode":
        payload = _read_value_or_stdin(args.value)
        print(registry.invoke("geocode_locations", {"locations": payload}) or "")
        return 0
    if args.command == "reverse":
        payload = _read_value_or_stdin(args.coords or args.value)
        print(registry.invoke("reverse_geocode_coordinates", {"coordinates": payload}) or "")
        return 0
    if args.command == "dms":
        payload = _read_value_or_stdin(args.coords or args.value)
        print(registry.invoke("convert_dd_to_dms", {"coordinates": payload}) or "")
        return 0
    if args.command == "distance":
        payload = _read_value_or_stdin(args.coords or args.value)
        print(registry.invoke("calculate_distance", {"coordinates": payload}) or "")
        return 0
    if args.command == "boundaries":
        print(registry.invoke("fetch_geo_boundaries", {"iso": args.iso, "adm": args.adm}) or "")
        return 0
    if args.command == "run-tool":
        if not registry.has_tool(args.tool_name):
            print(f"Unknown tool: {args.tool_name}", file=sys.stderr)
            return 2
        payload = _read_value_or_stdin(args.payload) if args.payload == "-" else args.payload
        if (
            not payload
            and not args.args_json
            and not args.args_file
            and not args.arg
            and not sys.stdin.isatty()
        ):
            payload = sys.stdin.read().strip()
        try:
            tool_args = _tool_args_for(
                args.tool_name,
                payload,
                args.adm,
                args.args_json,
                args.args_file,
                args.arg,
            )
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        tool_args = _fit_payload_to_schema(registry, args.tool_name, tool_args)
        checked = _check_tool_args(registry, args.tool_name, tool_args)
        if checked is None:
            return 2
        result = registry.invoke(
            args.tool_name,
            checked,
            compact_layers=bool(args.compact),
            save_as=args.save_as,
        )
        print(result or "")
        return 0
    return 1


def _request_completion(client, model: str, messages: list, registry):
    """Call OpenAI chat completions using modern `tools` with legacy `functions` fallback."""
    try:
        return client.chat.completions.create(
            model=model,
            messages=messages,
            tools=registry.openai_tools(),
            tool_choice="auto",
            max_tokens=1200,
        )
    except Exception:
        return client.chat.completions.create(
            model=model,
            messages=messages,
            functions=registry.openai_functions(),
            function_call="auto",
            max_tokens=1200,
        )


def _run_chat_mode(args: argparse.Namespace, registry) -> int:
    cfg = resolve_llm_config(
        provider=args.provider,
        base_url=explicit_or_none(args.base_url, resolve_base_url()),
        api_key=explicit_or_none(args.api_key, resolve_api_key()),
        model=explicit_or_none(args.model, resolve_model()),
    )
    key_problem = missing_api_key_message(cfg)
    if key_problem:
        print(key_problem, file=sys.stderr)
        return 2
    client = create_llm_client(
        provider=cfg.provider,
        base_url=cfg.base_url,
        api_key=cfg.api_key,
        default_client_cls=OpenAICompatibleClient,
    )
    agent = HumboldtAgent(
        registry=registry,
        client=client,
        model=cfg.model,
        layer_store=get_default_store(),
        cache=ToolResponseCache(),
        system_prompt=SYSTEM_PROMPT,
    )
    history: list[Dict[str, Any]] = []

    print(
        f"Hi, I'm Humboldt CLI ({len(registry.list_tool_names())} tools | "
        f"provider={cfg.provider} | model={cfg.model}). "
        "Dynamic routing + self-repair active. Type '/layers', '/tools', '/eval', or 'exit'."
    )
    while True:
        try:
            user_input = input("geoai> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            return 0

        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            return 0
        if not user_input:
            continue
        if user_input == "/layers":
            print(registry.invoke("list_layers", {}))
            continue
        if user_input == "/tools":
            for tool in registry.openai_functions():
                print(f"- {tool['name']}: {tool['description']}")
            continue
        if user_input == "/eval":
            print(format_eval_summary(run_harness_eval(registry=registry)))
            continue

        def _on_step(step: Dict[str, Any]) -> None:
            if args.debug or step.get("repairs") or not step.get("ok"):
                print(f"[TRACE] {step['tool']} ok={step['ok']} repairs={step.get('repairs')} ({step['ms']} ms)")

        try:
            turn = agent.run_turn(user_input, history=history, step_callback=_on_step, max_steps=args.max_steps)
        except Exception as exc:
            print(f"[ERROR] LLM request failed ({cfg.provider} @ {cfg.base_url}): {exc}", file=sys.stderr)
            continue

        print(turn.reply)
        history.extend([{"role": "user", "content": user_input}, {"role": "assistant", "content": turn.reply}])
        if len(history) > _HISTORY_LIMIT:
            history = history[-_HISTORY_LIMIT:]


def _run_mission_cmd(args: argparse.Namespace, registry: Any) -> int:
    """Execute an autonomous GeoAI mission via HumboldtAgent.run_mission."""
    goal = " ".join(args.goal).strip()
    if not goal:
        print("Error: Mission goal cannot be empty.", file=sys.stderr)
        return 2

    cfg = resolve_llm_config(
        provider=args.provider,
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
    )
    key_problem = missing_api_key_message(cfg)
    if key_problem:
        print(key_problem, file=sys.stderr)
        return 2

    store = get_default_store()
    ws_str = str(store.workspace_dir) if store.workspace_dir else None
    db_path = str(store.workspace_dir / "tool_cache.sqlite3") if store.workspace_dir else None
    cache = ToolResponseCache(db_path=db_path)
    session_store = SessionStore(workspace_dir=ws_str)
    client = create_llm_client(
        provider=cfg.provider,
        base_url=cfg.base_url,
        api_key=cfg.api_key,
        default_client_cls=OpenAICompatibleClient,
    )
    agent = HumboldtAgent(
        registry=registry,
        client=client,
        model=cfg.model,
        layer_store=store,
        cache=cache,
        system_prompt=SYSTEM_PROMPT,
        top_k=args.top_k,
    )

    def _on_step(step: Dict[str, Any]) -> None:
        if args.debug or step.get("repairs") or not step.get("ok"):
            print(f"[TRACE] {step['tool']} ok={step['ok']} ({step.get('ms', 0)} ms)", file=sys.stderr)

    try:
        turn = agent.run_mission(
            goal,
            max_steps=args.max_steps,
            step_callback=_on_step,
            session_store=session_store,
            session_id=args.session_id,
        )
    except (RuntimeError, ValueError, TypeError, LookupError, OSError) as exc:
        print(f"[ERROR] Mission failed ({cfg.provider} @ {cfg.base_url}): {exc}", file=sys.stderr)
        return 1

    report_text = turn.report_markdown or turn.reply
    if args.report:
        out_path = Path(args.report)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report_text, encoding="utf-8")

    if args.json:
        print(
            json.dumps(
                {
                    "reply": turn.reply,
                    "plan": turn.plan,
                    "report_markdown": turn.report_markdown,
                    "session_id": turn.session_id,
                    "telemetry": turn.telemetry,
                    "trace": turn.trace,
                    "created_layers": turn.created_layers,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    else:
        print(report_text)
    return 0


def _run_sessions_cmd(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """List, inspect, or export persisted Humboldt sessions."""
    store = get_default_store()
    ws = str(store.workspace_dir) if store.workspace_dir else args.workspace
    sstore = SessionStore(workspace_dir=ws)
    sub = args.sessions_command
    if sub == "list":
        items = sstore.list_sessions()
        if args.json:
            print(json.dumps({"sessions": items}, indent=2, ensure_ascii=False))
            return 0
        if not items:
            print("No sessions found.")
            return 0
        for item in items:
            print(f"{item['session_id']} | {item.get('title', '')} | turns={item.get('turn_count', 0)}")
        return 0

    if sub == "show":
        try:
            sess = sstore.get_session(args.session_id)
        except (KeyError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(sess, indent=2, ensure_ascii=False))
        return 0

    if sub == "export":
        try:
            markdown = sstore.export_markdown(args.session_id)
        except (KeyError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(markdown, encoding="utf-8")
            print(f"Exported session {args.session_id} to {out_path}")
        else:
            print(markdown)
        return 0

    parser.print_help()
    return 0


def _run_list_tools_cmd(args: argparse.Namespace, registry: Any) -> int:
    category = args.category.strip()
    entries = registry.list_tools(search=args.search, category=category)
    if category and not entries and not registry.list_tools(category=category):
        print(
            f"Unknown category: {category}. Valid categories: {', '.join(registry.list_categories())}",
            file=sys.stderr,
        )
        return 2
    if args.json:
        print(json.dumps(entries, indent=2))
    else:
        for entry in entries:
            print(f"- {entry['name']}: {entry['description']}")
    return 0


def _run_optimize_cmd(args: argparse.Namespace, registry: Any) -> int:
    store = get_default_store()
    trace_path = (store.workspace_dir / "traces.jsonl") if store.workspace_dir else None
    opt_rep = run_self_improvement_loop(
        registry=registry,
        trace_path=trace_path,
        max_rounds=args.max_rounds,
        apply=bool(args.apply),
    )
    if args.json:
        print(json.dumps(opt_rep, indent=2))
    else:
        b = opt_rep["baseline"]
        f = opt_rep["final"]
        print(
            f"Benchmark: {opt_rep['benchmark_size']} tools | Improved: {opt_rep['improved']} "
            f"| Persisted: {opt_rep['persisted']}\n"
            f"Baseline -> Recall@12={b['recall_at_k']:.4f}, Recall@5={b['recall_at_5']:.4f}, "
            f"Top1={b['top1_accuracy']:.4f}, MRR={b['mrr']:.4f}\n"
            f"Final    -> Recall@12={f['recall_at_k']:.4f}, Recall@5={f['recall_at_5']:.4f}, "
            f"Top1={f['top1_accuracy']:.4f}, MRR={f['mrr']:.4f}"
        )
    return 0


def _dispatch_command(args: argparse.Namespace, parser: argparse.ArgumentParser, registry: Any) -> int:
    if args.command == "list-tools":
        return _run_list_tools_cmd(args, registry)
    if args.command == "describe-tool":
        tool = registry.get_tool(args.tool_name)
        if not tool:
            print(f"Unknown tool: {args.tool_name}", file=sys.stderr)
            return 2
        print(
            json.dumps(
                {"name": tool.name, "description": tool.description, "parameters": tool.parameters},
                indent=2,
            )
        )
        return 0
    if args.command == "layers":
        store = get_default_store()
        if args.clear:
            print(f"Cleared {store.clear()} layer(s).")
            return 0
        print(json.dumps({"layers": store.list_layers()}, indent=2))
        return 0
    if args.command == "mission":
        return _run_mission_cmd(args, registry)
    if args.command == "sessions":
        return _run_sessions_cmd(args, parser)
    if args.command == "chat":
        return _run_chat_mode(args, registry)
    if args.command == "eval":
        report = run_harness_eval(top_k=args.top_k, registry=registry)
        if args.traces is not None:
            trace_report = build_trace_regression_report(Path(args.traces))
            report["trace_regressions"] = trace_report
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(format_eval_summary(report))
            if args.traces is not None:
                lessons = report["trace_regressions"]["lessons"]
                print(
                    f"Trace regressions ({args.traces}): turns={lessons['turns_scanned']}, "
                    f"failed_tools={len(lessons['failed_tools'])}, "
                    f"audit_warnings={sum(lessons['audit_warnings_by_code'].values())}, "
                    f"cases={len(lessons['regression_cases'])}"
                )
        return 0
    if args.command == "optimize":
        return _run_optimize_cmd(args, registry)
    if args.command in {"geocode", "reverse", "dms", "distance", "boundaries", "run-tool"}:
        return _run_tool_command(args, registry)
    parser.print_help()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    args = parser.parse_args(_normalize_argv(raw_argv))

    if args.allow_paths:
        set_paths_unrestricted(True)

    if args.command == "mcp":
        return run_mcp_server(
            workspace=args.workspace,
            compact_layers=not args.raw_geojson,
            profile=args.profile,
            toolsets=args.toolsets,
        )

    if args.command == "mcp-config":
        cfg = build_mcp_client_config(
            client=args.client,
            workspace=args.workspace,
            profile=args.profile,
        )
        print(json.dumps(cfg, indent=2))
        return 0

    if args.command == "doctor":
        report = run_doctor(offline=args.offline, timeout=args.timeout, skip_mcp=args.skip_mcp)
        print(json.dumps(report, indent=2) if args.json else format_report(report))
        return 0 if report["ok"] else 1

    if args.command == "serve":
        logging.basicConfig(
            level=logging.DEBUG if args.debug else logging.INFO,
            format="%(levelname)s: %(message)s",
        )
        try:
            return run_workbench_server(
                host=args.host, port=args.port, workspace=args.workspace, allow_origins=args.allow_origin
            )
        except ValueError as exc:
            parser.error(str(exc))

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    if args.workspace:
        set_default_store(LayerStore(workspace_dir=args.workspace))

    registry = create_registry()
    return _dispatch_command(args, parser, registry)


if __name__ == "__main__":
    raise SystemExit(main())
