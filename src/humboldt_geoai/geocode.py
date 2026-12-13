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
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import requests

from humboldt_geoai.validation import format_invalid_notes, parse_coordinate_pairs

logger = logging.getLogger(__name__)

NOMINATIM_USER_AGENT = "Humboldt-GeoAI/2.7 (https://github.com/sounny/humboldtgeoai)"
DEFAULT_MAX_WORKERS = 4
_CACHE_MAX_ENTRIES = 512


class RateLimiter:
    """Thread-safe limiter that hands out one request slot every ``interval`` seconds.

    Slots are reserved under a lock and slept off outside it, so any number of threads share one
    schedule and the spacing between request starts never drops below ``interval``.
    """

    def __init__(
        self,
        interval: float = 1.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.interval = interval
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def acquire(self, interval: Optional[float] = None) -> None:
        step = self.interval if interval is None else interval
        with self._lock:
            now = self._clock()
            slot = max(now, self._next_slot)
            self._next_slot = slot + step
        delay = slot - now
        if delay > 0:
            self._sleep(delay)


_NOMINATIM_LIMITER = RateLimiter(1.0)


def _throttle_nominatim(min_delay_seconds: float = 1.0) -> None:
    """Block until the shared limiter grants a slot (Nominatim allows 1 request/second)."""
    _NOMINATIM_LIMITER.acquire(min_delay_seconds)


@dataclass(frozen=True)
class GeocodeResult:
    """Outcome of one lookup. ``error`` is set when the provider failed (as opposed to no match)."""

    address: Optional[str]
    latitude: Optional[float]
    longitude: Optional[float]
    error: Optional[str] = None


_CACHE: "OrderedDict[tuple, GeocodeResult]" = OrderedDict()
_CACHE_LOCK = threading.Lock()


def clear_geocode_cache() -> None:
    """Forget every cached successful lookup."""
    with _CACHE_LOCK:
        _CACHE.clear()


def _cache_get(key: tuple) -> Optional[GeocodeResult]:
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
        if hit is not None:
            _CACHE.move_to_end(key)
        return hit


def _cache_put(key: tuple, result: GeocodeResult) -> None:
    with _CACHE_LOCK:
        _CACHE[key] = result
        _CACHE.move_to_end(key)
        while len(_CACHE) > _CACHE_MAX_ENTRIES:
            _CACHE.popitem(last=False)


def _escape_md_cell(value: str) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _nominatim_search(
    query: str,
    *,
    timeout: float = 5.0,
    bounding_box: Optional[Tuple[float, float, float, float]] = None,
    language: str = "en",
) -> GeocodeResult:
    """Run one Nominatim search (geopy when installed, REST otherwise). Not rate limited."""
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
            return GeocodeResult(location.address, float(location.latitude), float(location.longitude))
        return GeocodeResult(None, None, None)
    except ImportError:
        logger.debug("geopy is not installed; using the direct Nominatim REST fallback")
    except Exception as exc:
        return GeocodeResult(None, None, None, error=f"{type(exc).__name__}: {exc}")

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
            return GeocodeResult(hit.get("display_name"), float(hit["lat"]), float(hit["lon"]))
    except Exception as exc:
        return GeocodeResult(None, None, None, error=f"{type(exc).__name__}: {exc}")
    return GeocodeResult(None, None, None)


def lookup_location(
    location_query: str,
    *,
    timeout: float = 5.0,
    bounding_box: Optional[Tuple[float, float, float, float]] = None,
    language: str = "en",
) -> GeocodeResult:
    """Geocode one string, using the in-process cache and the shared Nominatim rate limiter.

    Cache hits return immediately without taking a rate-limit slot. Only successful matches are
    cached, so a transient provider error is retried on the next call.
    """
    query = (location_query or "").strip()
    if not query:
        return GeocodeResult(None, None, None)

    try:
        key: Optional[tuple] = (query.casefold(), language, tuple(bounding_box) if bounding_box else None)
        hash(key)
    except TypeError:
        key = None
    if key is not None:
        cached = _cache_get(key)
        if cached is not None:
            return cached

    _throttle_nominatim(1.0)
    result = _nominatim_search(
        query, timeout=timeout, bounding_box=bounding_box, language=language
    )
    if key is not None and result.error is None and result.latitude is not None:
        _cache_put(key, result)
    return result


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
        Use :func:`lookup_location` to tell "no match" apart from a provider error.
    """
    result = lookup_location(
        location_query, timeout=timeout, bounding_box=bounding_box, language=language
    )
    return result.address, result.latitude, result.longitude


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
    except (requests.RequestException, ValueError, AttributeError):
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


def geocode_locations(locations_str: str, *, max_workers: int = DEFAULT_MAX_WORKERS) -> str:
    """Geocode multiple locations and return a markdown-formatted table.

    Rows keep the input order. Lookups run on a small thread pool, but every network request goes
    through the shared 1 request/second Nominatim limiter, so concurrency only overlaps cache hits
    and waiting. Duplicate inputs are looked up once. A failed lookup becomes an ``Error: ...`` row
    with empty coordinates; other rows are unaffected and no coordinates are ever invented.
    """
    locations = parse_locations(locations_str)
    unique = list(dict.fromkeys(locations))

    def run(loc: str) -> GeocodeResult:
        try:
            return lookup_location(loc)
        except Exception as exc:
            return GeocodeResult(None, None, None, error=f"{type(exc).__name__}: {exc}")

    workers = max(1, min(int(max_workers), len(unique) or 1))
    if workers == 1:
        results: Dict[str, GeocodeResult] = {loc: run(loc) for loc in unique}
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="geocode") as pool:
            results = dict(zip(unique, pool.map(run, unique)))

    rows = []
    for loc in locations:
        res = results[loc]
        if res.error:
            addr_disp = f"Error: {_escape_md_cell(res.error)}"
        else:
            addr_disp = _escape_md_cell(res.address) if res.address else "Not found"
        lat_disp = "" if res.latitude is None else f"{res.latitude:.6f}"
        lon_disp = "" if res.longitude is None else f"{res.longitude:.6f}"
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
