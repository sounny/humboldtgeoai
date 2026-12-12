"""Spatial file loaders (GeoJSON, KML, CSV) and geoBoundaries fetcher."""

from __future__ import annotations

import csv
import io
import json
import xml.etree.ElementTree as ET
from typing import List, Tuple

import requests

from validation import is_valid_lat_lon


def _table(coords: List[Tuple[float, float]]) -> str:
    lines = ["| Latitude | Longitude |", "|---------:|----------:|"]
    for lat, lon in coords:
        lines.append(f"| {lat} | {lon} |")
    return "\n".join(lines)


def load_geojson(geojson: str) -> str:
    """Parse GeoJSON text or `@layer` handle and return a markdown table of coordinate pairs."""
    coords: List[Tuple[float, float]] = []
    try:
        from validation import load_geojson_input

        data = load_geojson_input(geojson)
    except Exception as exc:
        return f"Error parsing GeoJSON: {exc}\n\n" + _table(coords)

    def extract(obj) -> None:
        if isinstance(obj, dict):
            gtype = obj.get("type")
            if gtype == "Point":
                c = obj.get("coordinates", [])
                if len(c) >= 2 and isinstance(c[0], (int, float)) and isinstance(c[1], (int, float)):
                    lon, lat = float(c[0]), float(c[1])
                    if is_valid_lat_lon(lat, lon):
                        coords.append((lat, lon))
            elif gtype == "FeatureCollection":
                for feat in obj.get("features", []):
                    if isinstance(feat, dict):
                        extract(feat.get("geometry"))
            elif gtype == "Feature":
                extract(obj.get("geometry"))
            elif "coordinates" in obj:
                extract(obj.get("coordinates"))
            elif "geometries" in obj:
                for geom in obj.get("geometries", []):
                    extract(geom)
        elif isinstance(obj, list):
            if (
                len(obj) >= 2
                and isinstance(obj[0], (int, float))
                and isinstance(obj[1], (int, float))
            ):
                lon, lat = float(obj[0]), float(obj[1])
                if is_valid_lat_lon(lat, lon):
                    coords.append((lat, lon))
            else:
                for item in obj:
                    extract(item)

    extract(data)
    return _table(coords)


def load_kml(kml: str) -> str:
    """Parse KML text (any KML namespace or no namespace) and return a coordinate table."""
    coords: List[Tuple[float, float]] = []
    try:
        root = ET.fromstring(kml)
    except Exception as exc:
        return f"Error parsing KML: {exc}\n\n" + _table(coords)

    for elem in root.iter():
        local_name = elem.tag.split("}", 1)[-1].lower()
        if local_name == "coordinates" and elem.text:
            for item in elem.text.strip().split():
                parts = item.split(",")
                if len(parts) >= 2:
                    try:
                        lon = float(parts[0])
                        lat = float(parts[1])
                    except ValueError:
                        continue
                    if is_valid_lat_lon(lat, lon):
                        coords.append((lat, lon))
    return _table(coords)


def load_csv(csv_text: str) -> str:
    """Parse CSV text with latitude/longitude columns and return a coordinate table."""
    coords: List[Tuple[float, float]] = []
    if not (csv_text or "").lstrip("\ufeff").strip():
        return _table(coords)

    reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff").strip()))
    if not reader.fieldnames:
        return _table(coords)

    lat_field = None
    lon_field = None
    for name in reader.fieldnames:
        if name is None:
            continue
        lname = name.strip().lower()
        if lname in ("lat", "latitude", "y") and lat_field is None:
            lat_field = name
        if lname in ("lon", "lng", "long", "longitude", "x") and lon_field is None:
            lon_field = name
    if not lat_field or not lon_field:
        return "Error parsing CSV: could not find latitude/longitude columns.\n\n" + _table(coords)

    for row in reader:
        try:
            lat = float((row.get(lat_field) or "").strip())
            lon = float((row.get(lon_field) or "").strip())
        except ValueError:
            continue
        if is_valid_lat_lon(lat, lon):
            coords.append((lat, lon))
    return _table(coords)


def fetch_geo_boundaries(iso: str, adm: str = "ADM0", timeout: float = 15.0) -> str:
    """Download simplified political boundaries from geoBoundaries and return a table."""
    iso_clean = (iso or "").strip().upper()
    adm_clean = (adm or "ADM0").strip().upper()
    if len(iso_clean) != 3 or not iso_clean.isalpha():
        return f"Error: invalid ISO 3166-1 alpha-3 code '{iso}'."

    url = f"https://www.geoboundaries.org/api/current/gbOpen/{iso_clean}/{adm_clean}/"
    try:
        info = requests.get(url, timeout=timeout)
        info.raise_for_status()
        data = info.json()
        g_url = data.get("simplifiedGeometryGeoJSON") or data.get("gjDownloadURL")
        if not g_url:
            return f"Error: geoBoundaries returned no GeoJSON download URL for {iso_clean}/{adm_clean}."
        geo = requests.get(g_url, timeout=timeout)
        geo.raise_for_status()
    except Exception as exc:
        return f"Error fetching geoBoundaries for {iso_clean}/{adm_clean}: {exc}"
    return load_geojson(geo.text)
