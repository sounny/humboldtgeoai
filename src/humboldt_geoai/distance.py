"""Distance calculation utilities for coordinate pairs."""

from __future__ import annotations

import re
from typing import List, Tuple

from humboldt_geoai.validation import format_invalid_notes, haversine_km, is_valid_lat_lon


def _parse_distance_pairs(
    text: str,
) -> Tuple[List[Tuple[float, float, float, float]], List[Tuple[str, str]]]:
    pairs: List[Tuple[float, float, float, float]] = []
    invalid: List[Tuple[str, str]] = []
    lines = [line.strip() for line in re.split(r"\n|;", text or "") if line.strip()]
    for line in lines:
        parts = re.split(r"[,\s]+", line)
        if len(parts) < 4:
            invalid.append((line, "Expected lat1, lon1, lat2, lon2"))
            continue
        try:
            lat1, lon1, lat2, lon2 = map(float, parts[:4])
        except ValueError:
            invalid.append((line, "Not a number"))
            continue
        if not is_valid_lat_lon(lat1, lon1):
            invalid.append((line, "Point A out of range (-90 <= lat <= 90, -180 <= lon <= 180)"))
            continue
        if not is_valid_lat_lon(lat2, lon2):
            invalid.append((line, "Point B out of range (-90 <= lat <= 90, -180 <= lon <= 180)"))
            continue
        pairs.append((lat1, lon1, lat2, lon2))
    return pairs, invalid


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    return haversine_km(lat1, lon1, lat2, lon2)


def calculate_distance(coordinates: str) -> str:
    """Calculate great-circle distances between coordinate pairs.

    Input format: newline or semicolon separated lat1,lon1,lat2,lon2.
    """
    pairs, invalid = _parse_distance_pairs(coordinates)
    if not pairs:
        return "No valid coordinate pairs provided." + format_invalid_notes(invalid)
    lines: List[str] = [
        "| Point A Lat | Point A Lon | Point B Lat | Point B Lon | Distance (km) | Distance (mi) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for lat1, lon1, lat2, lon2 in pairs:
        distance_km = haversine_km(lat1, lon1, lat2, lon2)
        distance_mi = distance_km * 0.621371
        lines.append(
            f"| {lat1:.6f} | {lon1:.6f} | {lat2:.6f} | {lon2:.6f} | {distance_km:.2f} | {distance_mi:.2f} |"
        )
    return "\n".join(lines) + format_invalid_notes(invalid)


def main() -> None:
    user_input = input(
        "Enter coordinate pairs as lat1,lon1,lat2,lon2 (newline or semicolon separated):\n"
    )
    print(calculate_distance(user_input))


if __name__ == "__main__":
    main()
