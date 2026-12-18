"""Gradio web chat interface for Humboldt GeoAI with per-session state and GeoJSON mapping."""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from humboldt_geoai.layer_store import get_default_store
from humboldt_geoai.llm_config import resolve_llm_config
from humboldt_geoai.tool_registry import DEFAULT_TOOL_COORD_PARSERS, create_registry, parse_tool_args

LLM_CFG = resolve_llm_config()
BASE_URL = LLM_CFG.base_url
API_KEY = LLM_CFG.api_key
MODEL_NAME = LLM_CFG.model

try:
    import folium
except ImportError:  # pragma: no cover - folium is an optional web dependency
    folium = None
MAX_TOOL_STEPS = int(os.getenv("HUMBOLDT_MAX_STEPS", "5"))

DEBUG = os.getenv("HUMBOLDT_DEBUG", "0") in ("1", "true", "True")

SYSTEM_PROMPT = (
    "You are a GeoAI Agent who is an expert GIS and Remote Sensing Analyst, "
    "cartographer, and Geospatial Developer. Your name is Humboldt, in honor "
    "of Alexander von Humboldt, the father of Modern Geography. You must "
    "always use the provided function tools to perform geospatial tasks and "
    "never guess results. When you invoke a tool it will be logged for the "
    "user to see. If the user requests a map marker or location to be shown, "
    "call `geocode_locations` first so the interface can display the point. "
    "Do not claim you are unable to manipulate maps or geospatial data; use "
    "the provided tools and let the interface handle map updates."
)

registry = create_registry()


def infer_location(message: str) -> Optional[str]:
    """Return a location string if message looks like a direct map marker request."""
    m = re.search(
        r"(?:add a point|show|pin|marker|locate)\s+(?:for|at|in)\s+([A-Za-z0-9,.\- ]+)",
        message or "",
        re.IGNORECASE,
    )
    if m:
        return m.group(1).strip().rstrip(".")
    m = re.search(r"\bfor\s+([A-Za-z0-9,.\- ]+)", message or "", re.IGNORECASE)
    if m:
        loc = m.group(1).strip().rstrip(".")
        if loc:
            return loc
    return None


def create_map_html(
    points: Optional[List[Tuple[float, float]]] = None,
    geojson_obj: Optional[Dict[str, Any]] = None,
) -> str:
    """Return HTML for a Folium map rendering coordinate markers and/or GeoJSON layers."""
    if folium is None:
        return ""

    if geojson_obj:
        m = folium.Map(location=[20.0, 0.0], zoom_start=2, tiles="OpenStreetMap")
        layer = folium.GeoJson(
            geojson_obj,
            name="Humboldt Output",
            style_function=lambda _: {
                "color": "#0284c7",
                "weight": 2,
                "fillColor": "#38bdf8",
                "fillOpacity": 0.35,
            },
        ).add_to(m)
        try:
            bounds = layer.get_bounds()
            if bounds and bounds[0] != bounds[1]:
                m.fit_bounds(bounds)
            elif bounds:
                m.location = bounds[0]
                m.zoom_start = 11
        except Exception:
            pass
        return m._repr_html_()

    if not points:
        return ""

    m = folium.Map(location=points[0], zoom_start=4)
    for lat, lon in points:
        folium.Marker([lat, lon]).add_to(m)
    if len(points) > 1:
        try:
            m.fit_bounds(points)
        except Exception:
            pass
    return m._repr_html_()


def parse_table_coordinates(
    table: str, lat_index: int, lon_index: int
) -> List[Tuple[float, float]]:
    """Parse coordinate pairs from a markdown table."""
    coords: List[Tuple[float, float]] = []
    lines = (table or "").splitlines()[2:]
    for line in lines:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) <= max(lat_index, lon_index):
            continue
        try:
            lat = float(cells[lat_index])
            lon = float(cells[lon_index])
        except ValueError:
            continue
        coords.append((lat, lon))
    return coords


def parse_distance_table(table: str) -> List[Tuple[float, float]]:
    """Parse point A/B coordinate pairs from a distance markdown table."""
    coords: List[Tuple[float, float]] = []
    lines = (table or "").splitlines()[2:]
    for line in lines:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 4:
            continue
        try:
            lat1 = float(cells[0])
            lon1 = float(cells[1])
            lat2 = float(cells[2])
            lon2 = float(cells[3])
        except ValueError:
            continue
        coords.extend([(lat1, lon1), (lat2, lon2)])
    return coords


def extract_geojson_output(tool_output: str) -> Optional[Dict[str, Any]]:
    """Return parsed GeoJSON dict if a tool returned raw GeoJSON or a `@layer` handle summary."""
    text = (tool_output or "").strip()
    if not text.startswith("{"):
        return None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    if parsed.get("status") == "stored_in_layer_store" and parsed.get("layer_handle"):
        try:
            return get_default_store().get_layer(str(parsed["layer_handle"]))
        except KeyError:
            return None
    if parsed.get("type") in ("FeatureCollection", "Feature"):
        if parsed.get("type") == "FeatureCollection" and not parsed.get("features"):
            return None
        return parsed
    return None


def extract_map_coords(tool_name: str, table: str) -> List[Tuple[float, float]]:
    parser = DEFAULT_TOOL_COORD_PARSERS.get(tool_name)
    if parser == "distance":
        return parse_distance_table(table)
    if isinstance(parser, tuple):
        return parse_table_coordinates(table, parser[0], parser[1])
    return []


def _render_tool_output_to_map(tool_name: str, tool_output: str) -> str:
    geojson_obj = extract_geojson_output(tool_output)
    if geojson_obj is not None:
        return create_map_html(geojson_obj=geojson_obj)
    coords = extract_map_coords(tool_name, tool_output)
    if coords:
        return create_map_html(points=coords)
    return ""


def _initial_messages() -> List[Dict[str, Any]]:
    return [{"role": "system", "content": SYSTEM_PROMPT}]


def _default_map_html() -> str:
    try:
        return create_map_html(points=[(48.5234, 7.7381)])
    except Exception:
        return ""


def _invoke_tool_call(tool_name: str, raw_arguments: Any) -> str:
    """Invoke a tool from raw LLM arguments, reporting malformed JSON as a tool error message."""
    try:
        parsed_args = parse_tool_args(raw_arguments)
    except ValueError as exc:
        return f"Error running {tool_name}: {exc}"
    return registry.invoke(tool_name, parsed_args, compact_layers=True) or ""


def _request_completion(client, messages: List[Dict[str, Any]]):
    try:
        return client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            tools=registry.openai_tools(),
            tool_choice="auto",
            max_tokens=1000,
        )
    except Exception:
        return client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            functions=registry.openai_functions(),
            function_call="auto",
            max_tokens=1000,
        )


def respond(
    message: str,
    session_messages: Optional[List[Dict[str, Any]]],
    last_map_html: str,
    session_logs: Optional[List[str]],
    upload_file=None,
):
    """Handle a chat message using isolated per-session state."""
    from openai import OpenAI

    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
    messages = list(session_messages) if session_messages else _initial_messages()
    logs = list(session_logs) if session_logs else []

    user_content = message or ""
    if upload_file is not None:
        file_path = getattr(upload_file, "name", upload_file)
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                file_text = f.read(20000)
            user_content = (
                f"{user_content}\n\nUploaded file `{os.path.basename(str(file_path))}`:\n{file_text}"
            )
            logs.append(f"INFO: Loaded uploaded file {os.path.basename(str(file_path))}")
        except Exception as exc:
            logs.append(f"WARN: Failed reading uploaded file: {exc}")

    messages.append({"role": "user", "content": user_content})

    map_html = ""
    latest_data = ""
    reply = ""

    steps = 0
    while steps <= MAX_TOOL_STEPS:
        try:
            response = _request_completion(client, messages)
        except Exception as exc:
            logs.append(f"ERROR: LLM request failed: {exc}")
            reply = f"Unable to reach LLM backend ({BASE_URL}): {exc}"
            break

        msg = response.choices[0].message
        tool_calls = getattr(msg, "tool_calls", None)

        if tool_calls:
            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content,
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
                tool_name = tc.function.name
                logs.append(f"INFO: Invoking {tool_name}...")
                output = _invoke_tool_call(tool_name, tc.function.arguments)
                latest_data = output
                rendered = _render_tool_output_to_map(tool_name, output)
                if rendered:
                    map_html = rendered
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tool_name,
                        "content": output,
                    }
                )
            steps += 1
            continue

        legacy_call = getattr(msg, "function_call", None)
        if legacy_call:
            tool_name = legacy_call.name
            logs.append(f"INFO: Invoking {tool_name}...")
            output = _invoke_tool_call(tool_name, legacy_call.arguments)
            latest_data = output
            rendered = _render_tool_output_to_map(tool_name, output)
            if rendered:
                map_html = rendered
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "function_call": {
                        "name": tool_name,
                        "arguments": legacy_call.arguments,
                    },
                }
            )
            messages.append({"role": "function", "name": tool_name, "content": output})
            steps += 1
            continue

        reply = msg.content or ""
        logs.append("INFO: LLM response received")

        if steps == 0:
            inferred = infer_location(message)
            if inferred:
                logs.append(f"INFO: Auto geocoding inferred location: {inferred}")
                output = registry.invoke("geocode_locations", {"locations": inferred}) or ""
                latest_data = output
                rendered = _render_tool_output_to_map("geocode_locations", output)
                if rendered:
                    map_html = rendered
        break

    if not map_html:
        map_html = last_map_html or _default_map_html()

    if reply:
        messages.append({"role": "assistant", "content": reply})

    if len(messages) > 30:
        messages = [messages[0]] + messages[-29:]

    return reply, map_html, "\n".join(logs[-200:]), latest_data, messages, map_html, logs


def chat(message, history, upload_file, session_messages, last_map_html, session_logs):
    """Wrapper for respond() maintaining per-session Gradio state."""
    reply, map_html, log_text, table, new_messages, new_last_map, new_logs = respond(
        message, session_messages, last_map_html, session_logs, upload_file
    )
    updated_history = list(history or []) + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": reply},
    ]
    return updated_history, map_html, log_text, table, new_messages, new_last_map, new_logs, ""


def reset_session():
    default_map = _default_map_html()
    return [], default_map, "", "", _initial_messages(), default_map, []


def main() -> None:
    import gradio as gr

    logging.basicConfig(
        level=logging.DEBUG if DEBUG else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    initial_map = _default_map_html()
    with gr.Blocks(title="Humboldt GeoAI WebChat") as demo:
        session_messages = gr.State(_initial_messages())
        last_map_state = gr.State(initial_map)
        session_logs = gr.State([])

        with gr.Row():
            with gr.Column(scale=3):
                map_box = gr.HTML(initial_map, label="Map")
                chatbot = gr.Chatbot(type="messages")
                with gr.Row():
                    message = gr.Textbox(label="Message", scale=4)
                    send_btn = gr.Button("Send", variant="primary", scale=1)
                    clear_btn = gr.Button("Clear", scale=1)
            with gr.Column(scale=1):
                with gr.Accordion("Upload & Logs", open=False):
                    upload = gr.File(
                        label="Upload Data",
                        file_types=[".geojson", ".json", ".kml", ".csv"],
                    )
                    log_box = gr.Textbox(label="Logs", lines=10, interactive=False)
                    data_box = gr.Textbox(label="Data Output", lines=10, interactive=False)

        inputs = [message, chatbot, upload, session_messages, last_map_state, session_logs]
        outputs = [
            chatbot,
            map_box,
            log_box,
            data_box,
            session_messages,
            last_map_state,
            session_logs,
            message,
        ]
        send_btn.click(chat, inputs=inputs, outputs=outputs)
        message.submit(chat, inputs=inputs, outputs=outputs)
        clear_btn.click(
            reset_session,
            inputs=[],
            outputs=[
                chatbot,
                map_box,
                log_box,
                data_box,
                session_messages,
                last_map_state,
                session_logs,
            ],
        )
    demo.launch()


if __name__ == "__main__":
    main()
