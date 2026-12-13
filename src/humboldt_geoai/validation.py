"""Shared validation, GeoJSON parsing, and geodesic utility helpers.

Centralizes coordinate validation, GeoJSON loading, UTM zone detection,
and great-circle math so all GeoAI tools share consistent bounds checks
and error handling.
"""

from __future__ import annotations

import json
import math
import os
import re
from typing import Any, Dict, List, Sequence, Tuple, Union


def is_valid_lat_lon(lat: float, lon: float) -> bool:
    """Return True if the coordinates fall within WGS84 bounds."""
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return False
    return -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0


def detect_utm_epsg(lat: float, lon: float) -> int:
    """Return the WGS84 UTM EPSG code (32601-32660 / 32701-32760) for a coordinate."""
    if not is_valid_lat_lon(lat, lon):
        raise ValueError(
            f"Coordinates ({lat}, {lon}) out of WGS84 bounds (-90<=lat<=90, -180<=lon<=180)."
        )
    zone = int(math.floor((lon + 180.0) / 6.0)) + 1
    zone = max(1, min(60, zone))
    return (32600 + zone) if lat >= 0 else (32700 + zone)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance in kilometers on mean WGS84 sphere."""
    radius_km = 6371.0088
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(delta_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0) ** 2
    )
    a = max(0.0, min(1.0, a))
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return radius_km * c


def load_geojson_input(data: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Parse a GeoJSON string, `@layer` handle, file path, or dict into a GeoJSON object.

    Raises ValueError with a clear message if the input is empty, invalid JSON,
    unknown layer handle, not a JSON object, or refers to a non-existent file.
    """
    if isinstance(data, dict):
        return data
    if not isinstance(data, str) or not data.strip():
        raise ValueError("GeoJSON input is empty.")
    text = data.strip()
    if text.startswith("@"):
        from humboldt_geoai.layer_store import get_default_store

        try:
            return get_default_store().get_layer(text)
        except KeyError as exc:
            raise ValueError(str(exc)) from exc
    if text.startswith("{") or text.startswith("["):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid GeoJSON JSON: {exc}") from exc
    else:
        if not os.path.isfile(text):
            raise ValueError(
                f"GeoJSON input is neither valid JSON nor an existing file path: '{text[:120]}'"
            )
        try:
            with open(text, "r", encoding="utf-8") as f:
                parsed = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Failed to read GeoJSON file '{text}': {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError("GeoJSON root must be a JSON object (FeatureCollection, Feature, or Geometry).")
    return parsed


def parse_coordinate_pairs(text: str) -> Tuple[List[Tuple[float, float]], List[Tuple[str, str]]]:
    """Parse newline- or semicolon-delimited coordinates into numeric pairs.

    Returns a tuple of (valid_pairs, invalid_entries). `invalid_entries` is a
    list of (raw_text, reason) tuples for display to the user.
    """
    pairs: List[Tuple[float, float]] = []
    invalid: List[Tuple[str, str]] = []
    lines = [line.strip() for line in re.split(r"\n|;", text or "") if line.strip()]
    for line in lines:
        parts = re.split(r"[,\s]+", line)
        if len(parts) < 2:
            invalid.append((line, "Missing latitude/longitude pair"))
            continue
        try:
            lat = float(parts[0])
            lon = float(parts[1])
        except ValueError:
            invalid.append((line, "Not a number"))
            continue
        if not is_valid_lat_lon(lat, lon):
            invalid.append((line, "Out of range (-90 <= lat <= 90, -180 <= lon <= 180)"))
            continue
        pairs.append((lat, lon))
    return pairs, invalid


def format_invalid_notes(invalid_entries: Sequence[Tuple[str, str]]) -> str:
    """Render invalid coordinate notes as a markdown bullet list."""
    if not invalid_entries:
        return ""
    lines = ["", "_Skipped invalid inputs:_"]
    for raw, reason in invalid_entries:
        lines.append(f"- `{raw}` ({reason})")
    return "\n".join(lines)
