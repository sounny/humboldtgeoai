"""Unified command-line interface and GeoAI harness for Humboldt."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any, Dict

from agent_harness import HumboldtAgent, OpenAICompatibleClient
from geo_cache import ToolResponseCache
from geoai_version import get_version
from harness_eval import format_eval_summary, run_harness_eval
from harness_optimizer import run_self_improvement_loop
from layer_store import LayerStore, get_default_store, set_default_store
from llm_config import (
    PROVIDER_PRESETS,
    explicit_or_none,
    resolve_api_key,
    resolve_base_url,
    resolve_llm_config,
    resolve_model,
)
from mcp_server import run_mcp_server
from tool_registry import create_registry
from workbench_server import DEFAULT_HOST, DEFAULT_PORT, run_workbench_server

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


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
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

    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("list-tools", help="List all registered tools and exit.")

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
        help="Path to a UTF-8 JSON file containing a tool arguments object.",
    )
    run_tool.add_argument(
        "--args-json",
        default="",
        help='JSON object of named arguments (e.g. \'{"latitude": 48.5, "longitude": 7.7}\').',
    )
    run_tool.add_argument(
        "--payload",
        default="",
        help="Primary string payload (or JSON args object) for the tool.",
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
            help="Input text. If omitted, stdin is used.",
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

    opt_cmd = subparsers.add_parser(
        "optimize",
        help="Run regression-gated closed-loop optimization over harness_knowledge.json.",
    )
    opt_cmd.add_argument("--apply", action="store_true", help="Persist improved knowledge to harness_knowledge.json.")
    opt_cmd.add_argument("--max-rounds", type=int, default=5, help="Maximum optimization rounds (default: 5).")
    opt_cmd.add_argument("--json", action="store_true", help="Print full optimizer JSON report.")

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
                parsed = json.loads(args_json)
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


def _run_tool_command(args: argparse.Namespace, registry) -> int:
    if args.command == "geocode":
        payload = _read_value_or_stdin(args.value)
        print(registry.invoke("geocode_locations", {"locations": payload}) or "")
        return 0
    if args.command == "reverse":
        payload = _read_value_or_stdin(args.value)
        print(registry.invoke("reverse_geocode_coordinates", {"coordinates": payload}) or "")
        return 0
    if args.command == "dms":
        payload = _read_value_or_stdin(args.value)
        print(registry.invoke("convert_dd_to_dms", {"coordinates": payload}) or "")
        return 0
    if args.command == "distance":
        payload = _read_value_or_stdin(args.value)
        print(registry.invoke("calculate_distance", {"coordinates": payload}) or "")
        return 0
    if args.command == "boundaries":
        print(registry.invoke("fetch_geo_boundaries", {"iso": args.iso, "adm": args.adm}) or "")
        return 0
    if args.command == "run-tool":
        if not registry.has_tool(args.tool_name):
            print(f"Unknown tool: {args.tool_name}", file=sys.stderr)
            return 2
        payload = args.payload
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
        result = registry.invoke(
            args.tool_name,
            tool_args,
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
    client = OpenAICompatibleClient(base_url=cfg.base_url, api_key=cfg.api_key)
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
        if len(history) > 20:
            history = history[-20:]


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "mcp":
        return run_mcp_server(workspace=args.workspace, compact_layers=not args.raw_geojson)

    if args.command == "serve":
        logging.basicConfig(
            level=logging.DEBUG if args.debug else logging.INFO,
            format="%(levelname)s: %(message)s",
        )
        return run_workbench_server(host=args.host, port=args.port, workspace=args.workspace)

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    if args.workspace:
        set_default_store(LayerStore(workspace_dir=args.workspace))

    registry = create_registry()

    if args.command == "list-tools":
        for tool in registry.openai_functions():
            print(f"- {tool['name']}: {tool['description']}")
        return 0

    if args.command == "describe-tool":
        tool = registry.get_tool(args.tool_name)
        if not tool:
            print(f"Unknown tool: {args.tool_name}", file=sys.stderr)
            return 2
        print(
            json.dumps(
                {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "layers":
        store = get_default_store()
        if args.clear:
            cleared = store.clear()
            print(f"Cleared {cleared} layer(s).")
            return 0
        print(json.dumps({"layers": store.list_layers()}, indent=2))
        return 0

    if args.command == "chat":
        return _run_chat_mode(args, registry)

    if args.command == "eval":
        report = run_harness_eval(top_k=args.top_k, registry=registry)
        print(json.dumps(report, indent=2) if args.json else format_eval_summary(report))
        return 0

    if args.command == "optimize":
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

    if args.command in {"geocode", "reverse", "dms", "distance", "boundaries", "run-tool"}:
        return _run_tool_command(args, registry)

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
