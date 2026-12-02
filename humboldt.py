"""Interactive terminal GeoAI agent harness (Humboldt REPL)."""

from __future__ import annotations

import argparse
import importlib.util
import logging
import os
import subprocess
import sys
from typing import Any, Dict

from layer_store import LayerStore, set_default_store
from llm_config import PROVIDER_PRESETS, resolve_llm_config


def check_and_install_dependencies() -> None:
    """Check if required dependencies are installed and install them if missing."""
    print("Checking dependencies...")

    requirements_file = "requirements.txt"
    if not os.path.exists(requirements_file):
        print(f"Warning: {requirements_file} not found. Assuming dependencies are installed.")
        return

    missing_packages = []

    with open(requirements_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                package_name = (
                    line.split(">=")[0]
                    .split("==")[0]
                    .split("<")[0]
                    .split(">")[0]
                    .strip()
                )
                if not is_package_installed(package_name):
                    missing_packages.append(line)

    if missing_packages:
        print(f"Missing packages found: {', '.join(missing_packages)}")
        print("Installing missing dependencies...")

        for package in missing_packages:
            try:
                print(f"Installing {package}...")
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", "--user", package],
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
                    print('  pip install "geoaiagents[llm]"')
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


def _request_completion(client, model: str, messages: list, tool_registry):
    """Use modern OpenAI `tools` parameter with fallback to legacy `functions`."""
    try:
        return client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tool_registry.openai_tools(),
            tool_choice="auto",
            max_tokens=1200,
        )
    except Exception:
        return client.chat.completions.create(
            model=model,
            messages=messages,
            functions=tool_registry.openai_functions(),
            function_call="auto",
            max_tokens=1200,
        )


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
        default=int(os.getenv("HUMBOLDT_MAX_STEPS", 5)),
        help="Max consecutive tool calls per turn (default: 5)",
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

    try:
        from openai import OpenAI
        from tool_registry import create_registry
    except ImportError as e:
        print(f"Error importing required modules: {e}")
        print('Install LLM dependencies with: pip install "geoaiagents[llm]" (or pip install -r requirements.txt)')
        sys.exit(1)

    if args.workspace:
        set_default_store(LayerStore(workspace_dir=args.workspace))

    cfg = resolve_llm_config(
        provider=args.provider,
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
    )
    client = OpenAI(base_url=cfg.base_url, api_key=cfg.api_key)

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

    messages: list[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    tool_registry = create_registry()

    def run_tool_call(tool_name: str, raw_args: Any) -> str:
        if args.debug:
            print(f"[DEBUG] Requested tool: {tool_name} with args: {raw_args}")
        if not tool_registry.has_tool(tool_name):
            print(f"[WARN] Unknown tool requested: {tool_name}")
            return f"Unknown tool: {tool_name}"
        return tool_registry.invoke(tool_name, raw_args, compact_layers=True) or ""

    print(
        f"Hi, I'm Humboldt ({len(tool_registry.list_tool_names())} tools | provider={cfg.provider} | model={cfg.model}).\n"
        "Commands: /tools, /layers, /geocode, /reverse, /dms, /distance, or 'exit'."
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

        if user_input == "/tools":
            for tool in tool_registry.openai_functions():
                print(f"- {tool['name']}: {tool['description']}")
            continue
        if user_input == "/layers":
            print(tool_registry.invoke("list_layers", {}))
            continue
        if user_input.startswith("/geocode "):
            payload = user_input[len("/geocode ") :]
            print(tool_registry.invoke("geocode_locations", {"locations": payload}))
            continue
        if user_input.startswith("/reverse "):
            payload = user_input[len("/reverse ") :]
            print(tool_registry.invoke("reverse_geocode_coordinates", {"coordinates": payload}))
            continue
        if user_input.startswith("/dms "):
            payload = user_input[len("/dms ") :]
            print(tool_registry.invoke("convert_dd_to_dms", {"coordinates": payload}))
            continue
        if user_input.startswith("/distance "):
            payload = user_input[len("/distance ") :]
            print(tool_registry.invoke("calculate_distance", {"coordinates": payload}))
            continue

        messages.append({"role": "user", "content": user_input})
        if args.debug:
            print("[DEBUG] Sending to LLM (last 2 msgs):", messages[-2:])

        steps = 0
        last_content_printed = False
        while steps <= args.max_steps:
            try:
                response = _request_completion(client, cfg.model, messages, tool_registry)
            except Exception as exc:
                print(f"[ERROR] LLM request failed ({cfg.provider} @ {cfg.base_url}): {exc}")
                break

            message = response.choices[0].message
            if args.debug:
                print("[DEBUG] LLM message:", message)

            tool_calls = getattr(message, "tool_calls", None)
            if tool_calls:
                messages.append(
                    {
                        "role": "assistant",
                        "content": message.content,
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments,
                                },
                            }
                            for tc in tool_calls
                        ],
                    }
                )
                for tc in tool_calls:
                    tool_output = run_tool_call(tc.function.name, tc.function.arguments)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.function.name,
                            "content": tool_output,
                        }
                    )
                steps += 1
                continue

            legacy_call = getattr(message, "function_call", None)
            if legacy_call:
                tool_output = run_tool_call(legacy_call.name, legacy_call.arguments)
                messages.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "function_call": {
                            "name": legacy_call.name,
                            "arguments": legacy_call.arguments,
                        },
                    }
                )
                messages.append({"role": "function", "name": legacy_call.name, "content": tool_output})
                steps += 1
                continue

            if message.content:
                print(message.content)
                messages.append({"role": "assistant", "content": message.content})
                last_content_printed = True
                break

            break

        if steps > args.max_steps and not last_content_printed:
            print("[INFO] Reached maximum tool-call steps. Stopping.")

        if len(messages) > 24:
            messages = [messages[0]] + messages[-23:]


if __name__ == "__main__":
    main()
