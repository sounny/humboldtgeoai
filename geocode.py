"""Geocoding and reverse geocoding tools via OpenStreetMap Nominatim.

Uses `geopy` when available and falls back to direct HTTP calls via `requests`
against the public Nominatim API with compliant rate limiting and User-Agent.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
from typing import Optional, Tuple

import requests

from validation import format_invalid_notes, parse_coordinate_pairs

logger = logging.getLogger(__name__)

NOMINATIM_USER_AGENT = "Humboldt-GeoAI/2.7 (https://github.com/sounny/humboldtgeoai)"
_LAST_NOMINATIM_CALL = 0.0


def _throttle_nominatim(min_delay_seconds: float = 1.0) -> None:
    """Enforce Nominatim's 1 request/second usage policy across calls."""
    global _LAST_NOMINATIM_CALL
    elapsed = time.monotonic() - _LAST_NOMINATIM_CALL
    if _LAST_NOMINATIM_CALL > 0.0 and elapsed < min_delay_seconds:
        time.sleep(min_delay_seconds - elapsed)
    _LAST_NOMINATIM_CALL = time.monotonic()


def _escape_md_cell(value: str) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def get_coordinates(
    location_query: str,
    *,
    timeout: float = 5.0,
    bounding_box: Optional[Tuple[float, float, float, float]] = None,
    language: str = "en",
) -> Tuple[Optional[str], Optional[float], Optional[float]]:
    """Query Nominatim for a single location string.

    Parameters
    ----------
    location_query : str
        Location to geocode.
    timeout : float, optional
        Request timeout in seconds (default 5.0).
    bounding_box : tuple, optional
        Optional viewbox ``(west, south, east, north)`` to bound the search.
    language : str, optional
        Preferred language for results (default ``"en"``).

    Returns
    -------
    tuple
        ``(matched_address, latitude, longitude)`` if found, else ``(None, None, None)``.
    """
    query = (location_query or "").strip()
    if not query:
        return None, None, None

    _throttle_nominatim(1.0)

    try:
        from geopy.geocoders import Nominatim  # type: ignore

        geolocator = Nominatim(user_agent=NOMINATIM_USER_AGENT, timeout=timeout)
        location = geolocator.geocode(
            query,
            language=language,
            viewbox=bounding_box,
            bounded=bool(bounding_box),
        )
        if location:
            return location.address, float(location.latitude), float(location.longitude)
        return None, None, None
    except ImportError:
        logger.debug("geopy is not installed; using the direct Nominatim REST fallback")
    except Exception:
        return None, None, None

    # Direct Nominatim REST fallback when geopy is not installed
    params = {
        "q": query,
        "format": "json",
        "limit": 1,
        "accept-language": language,
    }
    if bounding_box and len(bounding_box) == 4:
        west, south, east, north = bounding_box
        params["viewbox"] = f"{west},{north},{east},{south}"
        params["bounded"] = 1

    try:
        resp = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params=params,
            headers={"User-Agent": NOMINATIM_USER_AGENT, "Accept": "application/json"},
            timeout=timeout,
        )
        resp.raise_for_status()
        results = resp.json()
        if results:
            hit = results[0]
            return hit.get("display_name"), float(hit["lat"]), float(hit["lon"])
    except Exception:
        return None, None, None
    return None, None, None


def parse_locations(locations_str: str) -> list[str]:
    """Split a string of locations (newline or semicolon delimited) into a list."""
    return [line.strip() for line in re.split(r"\n|;", locations_str or "") if line.strip()]


def _reverse_single(lat: float, lon: float, *, timeout: float = 5.0, language: str = "en") -> str:
    _throttle_nominatim(1.0)

    try:
        from geopy.geocoders import Nominatim  # type: ignore

        geolocator = Nominatim(user_agent=NOMINATIM_USER_AGENT, timeout=timeout)
        location = geolocator.reverse((lat, lon), language=language)
        return location.address if location else "Not found"
    except ImportError:
        logger.debug("geopy is not installed; using the direct Nominatim REST fallback")
    except Exception:
        return "Not found"

    try:
        resp = requests.get(
            "https://nominatim.openstreetmap.org/reverse",
            params={
                "lat": lat,
                "lon": lon,
                "format": "json",
                "accept-language": language,
            },
            headers={"User-Agent": NOMINATIM_USER_AGENT, "Accept": "application/json"},
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return data.get("display_name") or "Not found"
    except Exception:
        return "Not found"


def reverse_geocode_coordinates(
    coordinates_str: str, *, timeout: float = 5.0, language: str = "en"
) -> str:
    """Reverse geocode lat/lon pairs to the nearest address."""
    pairs, invalid_entries = parse_coordinate_pairs(coordinates_str)
    rows = []
    for lat, lon in pairs:
        address = _reverse_single(lat, lon, timeout=timeout, language=language)
        rows.append((lat, lon, address))

    table = [
        "| Latitude | Longitude | Address |",
        "|---------:|----------:|---------|",
    ]
    for lat, lon, addr in rows:
        table.append(f"| {lat} | {lon} | {_escape_md_cell(addr)} |")
    return "\n".join(table) + format_invalid_notes(invalid_entries)


def geocode_locations(locations_str: str) -> str:
    """Geocode multiple locations and return a markdown-formatted table."""
    locations = parse_locations(locations_str)
    rows = []
    for loc in locations:
        address, lat, lon = get_coordinates(loc)
        addr_disp = _escape_md_cell(address) if address else "Not found"
        lat_disp = "" if lat is None else f"{lat:.6f}"
        lon_disp = "" if lon is None else f"{lon:.6f}"
        rows.append((_escape_md_cell(loc), addr_disp, lat_disp, lon_disp))

    table = [
        "| Input | Matched Address | Latitude | Longitude |",
        "|-------|-----------------|----------|-----------|",
    ]
    for inp, addr, lat_disp, lon_disp in rows:
        table.append(f"| {inp} | {addr} | {lat_disp} | {lon_disp} |")
    return "\n".join(table)


def main() -> None:
    """CLI entry point for LLM-driven geocoder."""
    from openai import OpenAI

    parser = argparse.ArgumentParser(description="LLM-driven geocoder")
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
    user_input = input(
        "Hello! I am a Geocoding Agent. Give me your locations and I will provide you with "
        "Longitude and Latitude Coordinates. Separate multiple locations with a semicolon.\n"
    )

    system_prompt = (
        "You are a geocoder. The user will give you addresses, places, "
        "and locations. Your job is to convert them to longitude and latitude, "
        "and provide a table with the original input and coordinates."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_input},
    ]

    functions = [
        {
            "name": "geocode_locations",
            "description": "Geocode a list of locations and return a markdown table",
            "parameters": {
                "type": "object",
                "properties": {
                    "locations": {
                        "type": "string",
                        "description": "Newline- or semicolon-delimited list of locations.",
                    }
                },
                "required": ["locations"],
            },
        }
    ]

    try:
        response = client.chat.completions.create(
            model=args.model,
            messages=messages,
            functions=functions,
            function_call="auto",
            max_tokens=1000,
            frequency_penalty=1,
        )
        message = response.choices[0].message

        if getattr(message, "function_call", None):
            fn_args = json.loads(message.function_call.arguments)
            table = geocode_locations(fn_args["locations"])
            messages.append({"role": "assistant", "content": None, "function_call": message.function_call})
            messages.append({"role": "function", "name": message.function_call.name, "content": table})
            second_resp = client.chat.completions.create(
                model=args.model,
                messages=messages,
                max_tokens=1000,
                frequency_penalty=1,
            )
            print(second_resp.choices[0].message.content)
            print("\nDatum: WGS84 (coordinates shown in Decimal Degrees).")
            return
    except Exception as exc:
        print(f"Error communicating with provider: {exc}")
        print("Falling back to local geocoding...")

    table = geocode_locations(user_input)
    print(table)
    print("\nDatum: WGS84 (coordinates shown in Decimal Degrees).")


if __name__ == "__main__":
    main()
