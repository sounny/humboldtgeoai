"""Interactive terminal GeoAI agent harness (Humboldt REPL)."""

from __future__ import annotations

import argparse
import importlib.util
import logging
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from humboldt_geoai.agent_harness import HumboldtAgent, OpenAICompatibleClient
from humboldt_geoai.llm_clients import create_llm_client
from humboldt_geoai.doctor import format_report, run_doctor
from humboldt_geoai.geo_cache import ToolResponseCache
from humboldt_geoai.layer_store import LayerStore, get_default_store, set_default_store
from humboldt_geoai.llm_config import (
    PROVIDER_PRESETS,
    missing_api_key_message,
    resolve_api_key,
    resolve_base_url,
    resolve_llm_config,
    resolve_model,
)
from humboldt_geoai.session_store import SessionStore
from humboldt_geoai.tool_registry import create_registry

_DEFAULT_MAX_STEPS = 5
_DEFAULT_MISSION_STEPS = 12
_DEFAULT_TOP_K = 12
_HISTORY_LIMIT = 20


def check_and_install_dependencies() -> None:
    """Check if required dependencies are installed and install them if missing."""
    print("Checking dependencies...")

    requirements_file = "requirements.txt"
    if not os.path.exists(requirements_file):
        print(f"Warning: {requirements_file} not found. Assuming dependencies are installed.")
        return

    missing_packages = []

    from humboldt_geoai.install_requirements import UnsafeRequirementsPath, parse_requirements

    try:
        requirements, rejected = parse_requirements(requirements_file, base_dir=os.getcwd())
    except UnsafeRequirementsPath as exc:
        print(f"Warning: {exc} Assuming dependencies are installed.")
        return
    for rejected_line, _reason in rejected:
        print(f"Warning: ignoring unsafe line in {requirements_file}: {rejected_line!r}")
    for line in requirements:
        package_name = re.split(r"[\s\[;<>=!~]", line, maxsplit=1)[0]
        if not is_package_installed(package_name):
            missing_packages.append(line)

    if missing_packages:
        print(f"Missing packages found: {', '.join(missing_packages)}")
        print("Installing missing dependencies...")

        for package in missing_packages:
            try:
                print(f"Installing {package}...")
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", "--user", "--", package],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                print(f"Successfully installed {package}")
            except subprocess.CalledProcessError as e:
                print(f"Failed to install {package} with --user flag")
                try:
                    print(f"Trying alternative installation for {package}...")
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "pip",
                            "install",
                            "--break-system-packages",
                            "--",
                            package,
                        ],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    print(f"Successfully installed {package}")
                except subprocess.CalledProcessError:
                    if e.stderr:
                        print(f"Error details: {e.stderr}")
                    print("\nAutomatic installation failed. Install manually:")
                    print('  pip install "humboldt-geoai[llm]"')
                    print("  or: pip install -r requirements.txt")
                    sys.exit(1)

        print("All dependencies installed successfully!")
    else:
        print("All dependencies are already installed.")


def is_package_installed(package_name: str) -> bool:
    """Check if a Python package is installed."""
    package_mapping = {
        "openai": "openai",
        "geopy": "geopy",
        "gradio": "gradio",
        "folium": "folium",
        "requests": "requests",
        "numpy": "numpy",
        "shapely": "shapely",
        "pyproj": "pyproj",
    }
    check_name = package_mapping.get(package_name.lower(), package_name)
    try:
        spec = importlib.util.find_spec(check_name)
        return spec is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def _print_repl_help() -> None:
    """Print available Humboldt interactive REPL slash commands."""
    print(
        "Humboldt REPL commands:\n"
        "  /help              Show this command list\n"
        "  /layers            List active @layer handles in the workspace\n"
        "  /inspect <@layer>  Inspect feature count, bbox, and sample attributes\n"
        "  /tools [query]     List all tools or search tools matching query\n"
        "  /mission <goal>    Run an autonomous multi-step GeoAI mission\n"
        "  /doctor            Check environment, dependencies, registry, and LLM config\n"
        "  /save [path.md]    Persist and export the current session as Markdown\n"
        "  /geocode <text>    Geocode locations\n"
        "  /reverse <coords>  Reverse geocode lat,lon pairs\n"
        "  /dms <coords>      Convert decimal degrees to DMS\n"
        "  /distance <coords> Compute haversine distance\n"
        "  exit | quit        Exit the REPL"
    )


def _ensure_session_id(session_store: SessionStore, state: Dict[str, Optional[str]]) -> str:
    """Return active session ID, creating one lazily on first use."""
    if not state.get("session_id"):
        state["session_id"] = session_store.create_session(title="Humboldt REPL")
    return str(state["session_id"])


def _cmd_tools(arg: str, tool_registry: Any, agent: HumboldtAgent) -> None:
    """List all registered tools or search tools matching query."""
    if not arg:
        for tool in tool_registry.openai_functions():
            print(f"- {tool['name']}: {tool['description']}")
        return
    matches = agent.router.select_tools(arg, top_k=_DEFAULT_TOP_K)
    if not matches:
        print(f"No matching tools for '{arg}'.")
        return
    for tool in matches:
        print(f"- {tool.name}: {tool.description}")


def _cmd_save(
    arg: str, store: LayerStore, session_store: SessionStore, state: Dict[str, Optional[str]]
) -> None:
    """Persist and optionally export the active session as Markdown."""
    sid = _ensure_session_id(session_store, state)
    markdown = session_store.export_markdown(sid)
    if arg:
        out_path = Path(arg)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(markdown, encoding="utf-8")
        print(f"Saved session {sid} to {out_path}")
        return
    if store.workspace_dir is not None:
        out_path = store.workspace_dir / "sessions" / f"{sid}.md"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(markdown, encoding="utf-8")
        print(f"Saved session {sid} to {out_path}")
        return
    print(f"Session {sid} active in memory. Pass '/save <path.md>' to export Markdown.")


def _cmd_mission(
    arg: str,
    agent: HumboldtAgent,
    session_store: SessionStore,
    state: Dict[str, Optional[str]],
    max_steps: int,
) -> None:
    """Run an autonomous multi-step GeoAI mission from the REPL."""
    if not arg:
        print("Usage: /mission <goal>")
        return
    sid = _ensure_session_id(session_store, state)
    mission_steps = max(max_steps, _DEFAULT_MISSION_STEPS)
    try:
        turn = agent.run_mission(
            arg,
            max_steps=mission_steps,
            session_store=session_store,
            session_id=sid,
        )
        if turn.session_id:
            state["session_id"] = turn.session_id
        print(turn.report_markdown or turn.reply)
    except (RuntimeError, ValueError, TypeError, LookupError, OSError) as exc:
        print(f"[ERROR] Mission failed: {exc}")


def _handle_slash_command(
    user_input: str,
    *,
    tool_registry: Any,
    agent: HumboldtAgent,
    store: LayerStore,
    session_store: SessionStore,
    state: Dict[str, Optional[str]],
    max_steps: int,
) -> bool:
    """Handle built-in REPL slash commands; return True if input was handled."""
    if not user_input.startswith("/"):
        return False

    cmd, _, arg = user_input.partition(" ")
    arg = arg.strip()

    if cmd == "/help":
        _print_repl_help()
        return True
    if cmd == "/layers":
        print(tool_registry.invoke("list_layers", {}, layer_store=store))
        return True
    if cmd == "/inspect":
        msg = (
            tool_registry.invoke("inspect_layer", {"layer": arg}, layer_store=store)
            if arg
            else "Usage: /inspect <@layer>"
        )
        print(msg)
        return True
    if cmd == "/tools":
        _cmd_tools(arg, tool_registry, agent)
        return True
    if cmd == "/doctor":
        full_mode = arg.lower() == "full"
        print(format_report(run_doctor(offline=not full_mode, skip_mcp=not full_mode)))
        return True
    if cmd == "/save":
        _cmd_save(arg, store, session_store, state)
        return True
    if cmd == "/mission":
        _cmd_mission(arg, agent, session_store, state, max_steps)
        return True

    direct_map = {
        "/geocode": ("geocode_locations", "locations"),
        "/reverse": ("reverse_geocode_coordinates", "coordinates"),
        "/dms": ("convert_dd_to_dms", "coordinates"),
        "/distance": ("calculate_distance", "coordinates"),
    }
    if cmd in direct_map:
        tool_name, field = direct_map[cmd]
        print(tool_registry.invoke(tool_name, {field: arg}, layer_store=store) if arg else f"Usage: {cmd} <input>")
        return True

    print(f"Unknown command: {cmd}. Type /help for available commands.")
    return True


def build_parser() -> argparse.ArgumentParser:
    """Build and return the argument parser for Humboldt."""
    parser = argparse.ArgumentParser(description="Interactive GeoAI agent")
    parser.add_argument(
        "--base-url",
        default=resolve_base_url(),
        help="OpenAI API base URL",
    )
    parser.add_argument(
        "--api-key",
        default=resolve_api_key(),
        help="OpenAI API key",
    )
    parser.add_argument(
        "--model",
        default=resolve_model(),
        help="Model name to use",
    )
    parser.add_argument(
        "--skip-deps",
        action="store_true",
        help="Skip automatic dependency checking and installation",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=int(os.getenv("HUMBOLDT_MAX_STEPS", 3)),
        help="Max consecutive tool calls before stopping (default: 3)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=os.getenv("HUMBOLDT_DEBUG", "0") in ("1", "true", "True"),
        help="Enable debug logging",
    )
    return parser


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Humboldt GeoAI Agent Harness")
    parser.add_argument(
        "--provider",
        choices=["auto", *PROVIDER_PRESETS.keys()],
        default=None,
        help="LLM provider preset (auto detects OpenAI, Gemini, OpenRouter, or Ollama).",
    )
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible API base URL")
    parser.add_argument("--api-key", default=None, help="OpenAI-compatible API key")
    parser.add_argument("--model", default=None, help="Model name to use")
    parser.add_argument(
        "--workspace",
        default=os.getenv("GEOAI_LAYER_DIR") or None,
        help="Directory to persist @layer GeoJSON outputs",
    )
    parser.add_argument(
        "--auto-install",
        action="store_true",
        help="Automatically run pip install for missing requirements.txt packages",
    )
    parser.add_argument(
        "--skip-deps",
        action="store_true",
        help="Skip dependency check (default behavior unless --auto-install is passed)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=int(os.getenv("HUMBOLDT_MAX_STEPS", _DEFAULT_MAX_STEPS)),
        help=f"Max consecutive tool calls per turn (default: {_DEFAULT_MAX_STEPS})",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=os.getenv("HUMBOLDT_DEBUG", "0") in ("1", "true", "True"),
        help="Enable debug logging",
    )
    args = parser.parse_args()

    if args.auto_install and not args.skip_deps:
        check_and_install_dependencies()

    if args.workspace:
        set_default_store(LayerStore(workspace_dir=args.workspace))

    cfg = resolve_llm_config(
        provider=args.provider,
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
    )
    key_problem = missing_api_key_message(cfg)
    if key_problem:
        print(key_problem, file=sys.stderr)
        raise SystemExit(2)
    client = create_llm_client(
        provider=cfg.provider,
        base_url=cfg.base_url,
        api_key=cfg.api_key,
        default_client_cls=OpenAICompatibleClient,
    )

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    system_prompt = (
        "You are Humboldt, an expert GIS, Remote Sensing, and GeoAI Agent named after "
        "Alexander von Humboldt. Always use the provided tools for geospatial tasks and "
        "never guess results. GeoJSON tool outputs are saved automatically to the spatial "
        "layer store under @layer handles (e.g., '@query_osm_features_1', '@last'). "
        "Chain downstream tools by passing those @layer handles instead of copying raw coordinates."
    )

    store = get_default_store()
    ws_str = str(store.workspace_dir) if store.workspace_dir else None
    db_path = str(store.workspace_dir / "tool_cache.sqlite3") if store.workspace_dir else None
    cache = ToolResponseCache(db_path=db_path)
    session_store = SessionStore(workspace_dir=ws_str)
    session_state: Dict[str, Optional[str]] = {"session_id": None}

    history: list[Dict[str, Any]] = []
    tool_registry = create_registry()
    agent = HumboldtAgent(
        registry=tool_registry,
        client=client,
        model=cfg.model,
        layer_store=store,
        cache=cache,
        system_prompt=system_prompt,
    )

    print(
        f"Hi, I'm Humboldt ({len(tool_registry.list_tool_names())} tools | "
        f"provider={cfg.provider} | model={cfg.model}).\n"
        "Commands: /help, /layers, /inspect <@layer>, /tools [query], /mission <goal>, /doctor, /save, or 'exit'."
    )
    if args.debug:
        print(f"[DEBUG] Endpoint: {cfg.base_url}")

    while True:
        try:
            user_input = input("Humboldt> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting Humboldt. Goodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            print("Exiting Humboldt. Goodbye!")
            break

        if _handle_slash_command(
            user_input,
            tool_registry=tool_registry,
            agent=agent,
            store=store,
            session_store=session_store,
            state=session_state,
            max_steps=args.max_steps,
        ):
            continue

        try:
            turn = agent.run_turn(user_input, history=history, max_steps=args.max_steps)
        except Exception as exc:
            print(f"[ERROR] LLM request failed ({cfg.provider} @ {cfg.base_url}): {exc}")
            continue

        sid = _ensure_session_id(session_store, session_state)
        session_store.append_turn(sid, user_input, turn.reply, turn.trace, turn.created_layers)
        print(turn.reply)
        history.extend([{"role": "user", "content": user_input}, {"role": "assistant", "content": turn.reply}])
        if len(history) > _HISTORY_LIMIT:
            history = history[-_HISTORY_LIMIT:]


if __name__ == "__main__":
    main()
