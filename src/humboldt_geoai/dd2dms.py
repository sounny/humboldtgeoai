"""Decimal Degrees (DD) to Degrees-Minutes-Seconds (DMS) converter."""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Any

from humboldt_geoai.validation import format_invalid_notes, parse_coordinate_pairs


def dd_to_dms_value(dd: float):
    """Convert a decimal degree value to DMS components (signed float degrees, int minutes, float seconds)."""
    sign = -1.0 if math.copysign(1.0, dd) < 0 else 1.0
    abs_dd = abs(dd)
    total_seconds = abs_dd * 3600.0
    deg = int(total_seconds // 3600)
    rem = total_seconds - deg * 3600
    minutes = int(rem // 60)
    seconds = rem - minutes * 60

    # Handle roll-over at seconds >= 59.995 (rounds to 60.00 with 2 decimals)
    if seconds >= 59.995:
        seconds = 0.0
        minutes += 1
    if minutes == 60:
        minutes = 0
        deg += 1

    return float(deg) * sign, minutes, seconds


def format_dms(deg: float, minutes: int, seconds: float, is_lat: bool, *, is_negative: bool | None = None) -> str:
    """Format DMS components into a string with two decimal places for seconds."""
    negative = (math.copysign(1.0, deg) < 0) if is_negative is None else is_negative
    if is_lat:
        direction = "S" if negative else "N"
    else:
        direction = "W" if negative else "E"
    return f"{abs(int(deg))}°{minutes:02d}'{seconds:05.2f}\" {direction}"


def convert_dd_to_dms(coordinates_str: str) -> str:
    """Convert newline- or semicolon-delimited DD lat,lon pairs to a markdown table of DMS."""
    pairs, invalid_entries = parse_coordinate_pairs(coordinates_str)
    rows = []
    for lat_dd, lon_dd in pairs:
        lat_d, lat_m, lat_s = dd_to_dms_value(lat_dd)
        lon_d, lon_m, lon_s = dd_to_dms_value(lon_dd)
        lat_dms = format_dms(lat_d, lat_m, lat_s, True, is_negative=(math.copysign(1.0, lat_dd) < 0))
        lon_dms = format_dms(lon_d, lon_m, lon_s, False, is_negative=(math.copysign(1.0, lon_dd) < 0))
        rows.append((lat_dd, lon_dd, lat_dms, lon_dms))

    table = [
        "| Latitude (DD) | Longitude (DD) | Latitude (DMS) | Longitude (DMS) |",
        "|--------------:|---------------:|---------------|---------------|",
    ]
    for lat_dd, lon_dd, lat_dms, lon_dms in rows:
        table.append(f"| {lat_dd:14.6f} | {lon_dd:15.6f} | {lat_dms:13} | {lon_dms:13} |")
    return "\n".join(table) + format_invalid_notes(invalid_entries)


def main() -> None:
    from openai import OpenAI

    parser = argparse.ArgumentParser(description="DD to DMS converter")
    parser.add_argument(
        "--base-url",
        default=os.getenv("OPENAI_BASE_URL", "http://localhost:5272/v1/"),
        help="OpenAI API base URL",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("OPENAI_API_KEY", "unused"),
        help="OpenAI API key",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("OPENAI_MODEL", "Phi-4-mini-cpu-int4-rtn-block-32-acc-level-4-onnx"),
        help="Model name to use",
    )
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    user_input = input("Enter decimal-degree coordinates (newline or semicolon separated):\n")

    system_prompt = (
        "You are a coordinate converter. The user provides decimal-degree latitude and longitude. "
        "Your job is to call the function to convert them to DMS and return a markdown table."
    )
    messages: Any = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_input},
    ]

    functions: Any = [
        {
            "name": "convert_dd_to_dms",
            "description": "Convert decimal-degree coordinates to DMS table",
            "parameters": {
                "type": "object",
                "properties": {"coordinates": {"type": "string"}},
                "required": ["coordinates"],
            },
        }
    ]

    response = client.chat.completions.create(
        model=args.model,
        messages=messages,
        functions=functions,
        function_call={"name": "convert_dd_to_dms"},
        max_tokens=1000,
        frequency_penalty=1,
    )
    message = response.choices[0].message

    function_call = getattr(message, "function_call", None)
    if function_call:
        fn_args = json.loads(function_call.arguments)
        print(convert_dd_to_dms(fn_args["coordinates"]))
    else:
        print(message.content or convert_dd_to_dms(user_input))


if __name__ == "__main__":
    main()
