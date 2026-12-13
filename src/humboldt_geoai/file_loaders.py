"""Spatial file loaders (GeoJSON, KML, CSV) and geoBoundaries fetcher."""

from __future__ import annotations

import csv
import io
from typing import List, Tuple
from xml.parsers import expat

import requests

from humboldt_geoai.validation import is_valid_lat_lon


def _table(coords: List[Tuple[float, float]]) -> str:
    lines = ["| Latitude | Longitude |", "|---------:|----------:|"]
    for lat, lon in coords:
        lines.append(f"| {lat} | {lon} |")
    return "\n".join(lines)


MAX_GEOJSON_DEPTH = 64


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _skip_note(null_geometries: int, invalid_positions: int) -> str:
    parts = []
    if null_geometries:
        parts.append(f"{null_geometries} feature(s) with null geometry")
    if invalid_positions:
        parts.append(f"{invalid_positions} invalid position(s)")
    return f"\n\n_Skipped: {', '.join(parts)}._" if parts else ""


def load_geojson(geojson: str) -> str:
    """Parse GeoJSON text or `@layer` handle and return a markdown table of coordinate pairs.

    Every position of every geometry becomes one row: a ``MultiPoint`` is exploded into one row per
    point, ``GeometryCollection`` members are visited recursively, and line/polygon vertices are
    listed in order. Features with a null or missing geometry are counted, not listed, and invalid
    positions (non-numeric, boolean or out of WGS84 range) are skipped; both counts are reported in
    a trailing ``_Skipped: ..._`` note. Nesting deeper than ``MAX_GEOJSON_DEPTH`` is an error.
    """
    coords: List[Tuple[float, float]] = []
    try:
        from humboldt_geoai.validation import load_geojson_input

        data = load_geojson_input(geojson)
    except Exception as exc:
        return f"Error parsing GeoJSON: {exc}\n\n" + _table(coords)

    null_geometries = 0
    invalid_positions = 0
    stack: List[Tuple[object, int]] = [(data, 0)]
    while stack:
        obj, depth = stack.pop()
        if depth > MAX_GEOJSON_DEPTH:
            return (
                f"Error parsing GeoJSON: nesting deeper than {MAX_GEOJSON_DEPTH} levels.\n\n"
                + _table([])
            )
        children: List[object] = []
        if isinstance(obj, dict):
            gtype = obj.get("type")
            if gtype == "FeatureCollection":
                for feat in obj.get("features") or []:
                    if isinstance(feat, dict) and feat.get("geometry") is None:
                        null_geometries += 1
                    elif isinstance(feat, dict):
                        children.append(feat.get("geometry"))
            elif gtype == "Feature":
                if obj.get("geometry") is None:
                    null_geometries += 1
                else:
                    children.append(obj.get("geometry"))
            elif gtype == "GeometryCollection" or "geometries" in obj:
                children.extend(obj.get("geometries") or [])
            elif "coordinates" in obj:
                children.append(obj.get("coordinates"))
        elif isinstance(obj, list):
            if len(obj) >= 2 and not isinstance(obj[0], (list, dict)):
                if _is_number(obj[0]) and _is_number(obj[1]):
                    lon, lat = float(obj[0]), float(obj[1])
                    if is_valid_lat_lon(lat, lon):
                        coords.append((lat, lon))
                    else:
                        invalid_positions += 1
                else:
                    invalid_positions += 1
            else:
                children.extend(obj)
        for child in reversed(children):
            stack.append((child, depth + 1))

    return _table(coords) + _skip_note(null_geometries, invalid_positions)


MAX_KML_CHARS = 10_000_000


class UnsafeKMLError(ValueError):
    """Raised for KML that carries a DTD, entity declarations, or exceeds the size cap."""


def _kml_coordinate_texts(kml: str) -> List[str]:
    """Return the text of every `<coordinates>` element, in any namespace, without a DTD or entity expansion."""
    if len(kml) > MAX_KML_CHARS:
        raise UnsafeKMLError(f"KML input is too large ({len(kml)} characters; limit {MAX_KML_CHARS}).")

    def _reject_dtd(*_args: object) -> None:
        raise UnsafeKMLError("KML containing a DOCTYPE or entity declaration is not allowed.")

    texts: List[str] = []
    chunks: List[str] = []
    state = {"depth": 0}

    def _start(name: str, _attrs: object) -> None:
        if name.rsplit(":", 1)[-1].lower() == "coordinates":
            state["depth"] += 1
            if state["depth"] == 1:
                chunks.clear()

    def _end(name: str) -> None:
        if name.rsplit(":", 1)[-1].lower() == "coordinates":
            state["depth"] -= 1
            if state["depth"] == 0:
                texts.append("".join(chunks))

    def _text(data: str) -> None:
        if state["depth"] > 0:
            chunks.append(data)

    parser = expat.ParserCreate()
    parser.StartDoctypeDeclHandler = _reject_dtd
    parser.EntityDeclHandler = _reject_dtd
    parser.ExternalEntityRefHandler = _reject_dtd
    parser.StartElementHandler = _start
    parser.EndElementHandler = _end
    parser.CharacterDataHandler = _text
    try:
        parser.Parse(kml, True)
    except expat.ExpatError as exc:
        raise ValueError(str(exc)) from exc
    return texts


def load_kml(kml: str) -> str:
    """Parse KML text (any KML namespace or no namespace) and return a coordinate table.

    DOCTYPE and entity declarations are rejected (XXE and entity-expansion defence) and input is capped at
    `MAX_KML_CHARS` characters.
    """
    coords: List[Tuple[float, float]] = []
    try:
        coordinate_texts = _kml_coordinate_texts(kml)
    except Exception as exc:
        return f"Error parsing KML: {exc}\n\n" + _table(coords)

    for text in coordinate_texts:
        for item in text.strip().split():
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
