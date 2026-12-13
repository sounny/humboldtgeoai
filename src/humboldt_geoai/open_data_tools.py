"""Keyless Open Data Feeds & Spatiotemporal Trajectory Toolbox.

Adds six real-data geospatial tools with zero API keys required:
- query_inaturalist_observations: Live iNaturalist v1 citizen-science observations (Point layer).
- query_country_profile: World Bank Country API v2 metadata & capital Point layer.
- query_fema_disaster_declarations: OpenFEMA v2 disaster declaration records.
- query_usgs_point_elevation: USGS National Map 3DEP Point Query Service (US).
- calculate_line_sinuosity_metrics: Offline geodesic sinuosity, vertex count, and segment metrics.
- spatiotemporal_dbscan: Offline space-time ST-DBSCAN clustering on GeoJSON + timestamp fields.
"""

from __future__ import annotations

import functools
import json
import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
from shapely.geometry import shape

from humboldt_geoai.tool_common import (
    error_json as _error,
    features_of as _features_of,
    haversine_matrix_km as _haversine_matrix_km,
    round_or_none as _round,
)
from humboldt_geoai.validation import haversine_km, is_valid_lat_lon, load_geojson_input

__all__ = [
    "query_inaturalist_observations",
    "query_country_profile",
    "query_fema_disaster_declarations",
    "query_usgs_point_elevation",
    "calculate_line_sinuosity_metrics",
    "spatiotemporal_dbscan",
    "register_tools",
]

USER_AGENT = "Humboldt-GeoAI/0.8 (https://github.com/sounny/humboldtgeoai)"
FETCH_ERRORS = (requests.RequestException, ValueError)

INAT_OBS_URL = "https://api.inaturalist.org/v1/observations"
INAT_DEFAULT_RADIUS_KM = 10.0
INAT_MAX_RADIUS_KM = 500.0
INAT_DEFAULT_LIMIT = 50
INAT_MAX_LIMIT = 200

WB_COUNTRY_URL = "https://api.worldbank.org/v2/country"
WB_MIN_CODE_LEN = 2
WB_MAX_CODE_LEN = 3
WB_PAGE_LIMIT = 400
WB_RESPONSE_ITEMS = 2
WB_MAX_CANDIDATES = 8

FEMA_DECLARATIONS_URL = "https://www.fema.gov/api/open/v2/DisasterDeclarationsSummaries"
FEMA_STATE_LEN = 2
FEMA_DEFAULT_LIMIT = 25
FEMA_MAX_LIMIT = 1000

USGS_EPQS_URL = "https://epqs.nationalmap.gov/v1/json"
USGS_NODATA_CUTOFF = -999999.0
USGS_VALID_UNITS = {"meters": "Meters", "feet": "Feet"}
USGS_WKID = 4326

METERS_PER_KM = 1000.0
SECONDS_PER_HOUR = 3600.0
EPOCH_MS_CUTOFF = 100_000_000_000.0
ROUND_DIGITS = 6
MIN_LINE_COORDS = 2
MIN_ISO_MATCH = 1
DEFAULT_TIMEOUT = 20.0
NOISE_CLUSTER_ID = -1


class OpenDataToolError(Exception):
    """Raised when an upstream open-data API returns an invalid or error payload."""


def _fetch_json(url: str, params: Optional[Dict[str, Any]], timeout: float) -> Any:
    """HTTP GET returning parsed JSON; raises requests.RequestException or ValueError."""
    resp = requests.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def _to_float(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _clamp_int(value: Any, low: int, high: int, default: int) -> int:
    if isinstance(value, bool) or value is None:
        return default
    try:
        num = int(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, num))


# --- 1. iNaturalist live biodiversity observations ---

def _inat_point(record: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    geojson = record.get("geojson")
    if isinstance(geojson, dict) and geojson.get("type") == "Point":
        coords = geojson.get("coordinates") or []
        if len(coords) >= MIN_LINE_COORDS:
            lon, lat = _to_float(coords[0]), _to_float(coords[1])
            if lon is not None and lat is not None and is_valid_lat_lon(lat, lon):
                return lon, lat
    loc = record.get("location")
    if isinstance(loc, str) and "," in loc:
        parts = loc.split(",", 1)
        lat, lon = _to_float(parts[0]), _to_float(parts[1])
        if lat is not None and lon is not None and is_valid_lat_lon(lat, lon):
            return lon, lat
    return None


def _inat_feature(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    pt = _inat_point(record)
    if pt is None:
        return None
    taxon = record.get("taxon") or {}
    props = {
        "observation_id": record.get("id"),
        "species": taxon.get("name") or record.get("species_guess"),
        "common_name": taxon.get("preferred_common_name"),
        "iconic_taxon": taxon.get("iconic_taxon_name"),
        "observed_on": record.get("observed_on"),
        "quality_grade": record.get("quality_grade"),
        "place_guess": record.get("place_guess"),
        "uri": record.get("uri"),
    }
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": [pt[0], pt[1]]}, "properties": props}


def query_inaturalist_observations(
    latitude: float,
    longitude: float,
    radius_km: float = INAT_DEFAULT_RADIUS_KM,
    taxon_name: Optional[str] = None,
    limit: int = INAT_DEFAULT_LIMIT,
    timeout_seconds: float = DEFAULT_TIMEOUT,
) -> str:
    """Query live iNaturalist v1 citizen-science species observations around a point."""
    lat_f, lon_f = _to_float(latitude), _to_float(longitude)
    if lat_f is None or lon_f is None or not is_valid_lat_lon(lat_f, lon_f):
        return _error("latitude and longitude must be finite coordinates within WGS84 bounds.")
    radius_f = _to_float(radius_km)
    if radius_f is None or not (0.0 < radius_f <= INAT_MAX_RADIUS_KM):
        return _error(f"radius_km must be between 0 and {INAT_MAX_RADIUS_KM}.")
    per_page = _clamp_int(limit, 1, INAT_MAX_LIMIT, INAT_DEFAULT_LIMIT)
    params: Dict[str, Any] = {
        "lat": lat_f,
        "lng": lon_f,
        "radius": radius_f,
        "per_page": per_page,
        "geo": "true",
        "order_by": "observed_on",
    }
    if taxon_name and str(taxon_name).strip():
        params["taxon_name"] = str(taxon_name).strip()
    try:
        payload = _fetch_json(INAT_OBS_URL, params, timeout_seconds)
    except FETCH_ERRORS as exc:
        return _error(f"iNaturalist API request failed: {exc}")
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        return _error("iNaturalist API returned an unexpected payload shape.")
    features = [f for f in (_inat_feature(r) for r in payload["results"] if isinstance(r, dict)) if f]
    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": features,
            "properties": {
                "operation": "query_inaturalist_observations",
                "data_source": "iNaturalist API v1 (https://api.inaturalist.org/v1/observations)",
                "total_matching_records": payload.get("total_results"),
                "returned_count": len(features),
                "radius_km": radius_f,
                "taxon_name": params.get("taxon_name"),
            },
        },
        indent=2,
    )


# --- 2. World Bank Country Profile ---

def _is_wb_aggregate(row: Dict[str, Any]) -> bool:
    region = row.get("region")
    region_name = region.get("value") if isinstance(region, dict) else None
    if region_name == "Aggregates":
        return True
    cap = str(row.get("capitalCity") or "").strip()
    lon = _to_float(row.get("longitude"))
    lat = _to_float(row.get("latitude"))
    return not cap and (lon is None or lat is None)


def _is_exact_wb_match(row: Dict[str, Any], needle: str) -> bool:
    for field in ("name", "id", "iso2Code"):
        if str(row.get(field) or "").strip().lower() == needle:
            return True
    return False


def _match_wb_country(rows: List[Dict[str, Any]], query: str) -> Dict[str, Any]:
    needle = query.strip().lower()
    candidates = [r for r in rows if isinstance(r, dict) and not _is_wb_aggregate(r)]
    exact = [r for r in candidates if _is_exact_wb_match(r, needle)]
    if len(exact) == MIN_ISO_MATCH:
        return exact[0]
    partial = [r for r in candidates if needle in str(r.get("name") or "").lower()]
    if not partial:
        raise OpenDataToolError(f"No country matched '{query}'.")
    if len(partial) > MIN_ISO_MATCH:
        names = [f"{r.get('name')} ({r.get('id')})" for r in partial[:WB_MAX_CANDIDATES]]
        raise OpenDataToolError(f"Multiple countries matched '{query}': {', '.join(names)}.")
    return partial[0]


def _extract_wb_rows(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, list) and payload and isinstance(payload[0], dict) and "message" in payload[0]:
        msgs = payload[0].get("message") or []
        detail = msgs[0].get("value") if msgs and isinstance(msgs[0], dict) else "World Bank country lookup error."
        raise OpenDataToolError(str(detail))
    if not isinstance(payload, list) or len(payload) < WB_RESPONSE_ITEMS or not isinstance(payload[1], list):
        raise OpenDataToolError("World Bank Country API returned an unexpected payload.")
    return [r for r in payload[1] if isinstance(r, dict)]


def _format_country_profile(row: Dict[str, Any]) -> Dict[str, Any]:
    region = row.get("region") or {}
    admin_region = row.get("adminregion") or {}
    income = row.get("incomeLevel") or {}
    lending = row.get("lendingType") or {}
    lon = _to_float(row.get("longitude"))
    lat = _to_float(row.get("latitude"))
    profile = {
        "iso3": row.get("id"),
        "iso2": row.get("iso2Code"),
        "name": row.get("name"),
        "region": region.get("value") if isinstance(region, dict) else None,
        "admin_region": (admin_region.get("value") or None) if isinstance(admin_region, dict) else None,
        "income_level": income.get("value") if isinstance(income, dict) else None,
        "lending_type": lending.get("value") if isinstance(lending, dict) else None,
        "capital_city": row.get("capitalCity") or None,
    }
    cap_features: List[Dict[str, Any]] = []
    if lon is not None and lat is not None and is_valid_lat_lon(lat, lon):
        cap_features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": {
                    "capital_city": profile["capital_city"],
                    "country": profile["name"],
                    "iso3": profile["iso3"],
                    "iso2": profile["iso2"],
                    "income_level": profile["income_level"],
                },
            }
        )
    return {
        "operation": "query_country_profile",
        "data_source": "World Bank Country API v2 (https://api.worldbank.org/v2/country)",
        "profile": profile,
        "capital": {
            "type": "FeatureCollection",
            "features": cap_features,
            "properties": {"country": profile["name"], "capital_city": profile["capital_city"]},
        },
    }


def query_country_profile(country: str, timeout_seconds: float = DEFAULT_TIMEOUT) -> str:
    """Look up World Bank country metadata (region, income level, capital) and capital Point layer."""
    text = str(country or "").strip()
    if not text:
        return _error("country must be a non-empty country name or 2/3-letter ISO code.")
    is_iso = text.isalpha() and WB_MIN_CODE_LEN <= len(text) <= WB_MAX_CODE_LEN
    try:
        if is_iso:
            payload = _fetch_json(f"{WB_COUNTRY_URL}/{text.upper()}", {"format": "json"}, timeout_seconds)
            rows = _extract_wb_rows(payload)
            if not rows:
                raise OpenDataToolError(f"No country found for ISO code '{text}'.")
            selected = rows[0]
        else:
            payload = _fetch_json(WB_COUNTRY_URL, {"per_page": WB_PAGE_LIMIT, "format": "json"}, timeout_seconds)
            rows = _extract_wb_rows(payload)
            selected = _match_wb_country(rows, text)
        return json.dumps(_format_country_profile(selected), indent=2)
    except (*FETCH_ERRORS, OpenDataToolError) as exc:
        return _error(f"World Bank Country API lookup failed: {exc}")


# --- 3. OpenFEMA Disaster Declarations ---

def query_fema_disaster_declarations(
    state: str,
    limit: int = FEMA_DEFAULT_LIMIT,
    incident_type: Optional[str] = None,
    timeout_seconds: float = DEFAULT_TIMEOUT,
) -> str:
    """Query OpenFEMA v2 Disaster Declarations Summaries for a US state/territory."""
    st = str(state or "").strip().upper()
    if len(st) != FEMA_STATE_LEN or not st.isalpha():
        return _error("state must be a 2-letter US state or territory postal code (e.g. 'TX', 'LA').")
    top = _clamp_int(limit, 1, FEMA_MAX_LIMIT, FEMA_DEFAULT_LIMIT)
    odata_filter = f"state eq '{st}'"
    inc_clean = str(incident_type or "").strip()
    if inc_clean:
        safe_inc = inc_clean.replace("'", "''")
        odata_filter = f"{odata_filter} and incidentType eq '{safe_inc}'"
    params: Dict[str, Any] = {
        "$filter": odata_filter,
        "$orderby": "declarationDate desc",
        "$top": top,
    }
    try:
        payload = _fetch_json(FEMA_DECLARATIONS_URL, params, timeout_seconds)
    except FETCH_ERRORS as exc:
        return _error(f"OpenFEMA request failed: {exc}")
    if not isinstance(payload, dict) or not isinstance(payload.get("DisasterDeclarationsSummaries"), list):
        return _error("OpenFEMA returned an unexpected payload shape.")
    rows = payload["DisasterDeclarationsSummaries"]
    records = [
        {
            "fema_declaration_string": r.get("femaDeclarationString"),
            "disaster_number": r.get("disasterNumber"),
            "state": r.get("state"),
            "declaration_type": r.get("declarationType"),
            "declaration_date": r.get("declarationDate"),
            "fy_declared": r.get("fyDeclared"),
            "incident_type": r.get("incidentType"),
            "declaration_title": r.get("declarationTitle"),
            "designated_area": r.get("designatedArea"),
            "incident_begin_date": r.get("incidentBeginDate"),
            "incident_end_date": r.get("incidentEndDate"),
            "region": r.get("region"),
        }
        for r in rows
        if isinstance(r, dict)
    ]
    return json.dumps(
        {
            "operation": "query_fema_disaster_declarations",
            "data_source": "OpenFEMA DisasterDeclarationsSummaries v2",
            "state": st,
            "incident_type": inc_clean or None,
            "record_count": len(records),
            "records": records,
        },
        indent=2,
    )


# --- 4. USGS 3DEP Point Elevation ---

def query_usgs_point_elevation(
    latitude: float,
    longitude: float,
    units: str = "Meters",
    timeout_seconds: float = DEFAULT_TIMEOUT,
) -> str:
    """Query USGS National Map 3DEP Elevation Point Query Service (US territories)."""
    lat_f, lon_f = _to_float(latitude), _to_float(longitude)
    if lat_f is None or lon_f is None or not is_valid_lat_lon(lat_f, lon_f):
        return _error("latitude and longitude must be finite WGS84 coordinates.")
    unit_key = str(units or "Meters").strip().lower()
    norm_units = USGS_VALID_UNITS.get(unit_key)
    if norm_units is None:
        return _error("units must be 'Meters' or 'Feet'.")
    params = {"x": lon_f, "y": lat_f, "units": norm_units, "wkid": USGS_WKID}
    try:
        payload = _fetch_json(USGS_EPQS_URL, params, timeout_seconds)
    except FETCH_ERRORS as exc:
        return _error(f"USGS EPQS request failed: {exc}")
    if not isinstance(payload, dict):
        return _error("USGS EPQS returned an unexpected payload.")
    elev = _to_float(payload.get("value"))
    if elev is None or elev <= USGS_NODATA_CUTOFF:
        return _error(f"No USGS 3DEP elevation available at ({lat_f}, {lon_f}); EPQS covers US territories only.")
    return json.dumps(
        {
            "operation": "query_usgs_point_elevation",
            "data_source": "USGS National Map Elevation Point Query Service (https://epqs.nationalmap.gov/v1/json)",
            "latitude": lat_f,
            "longitude": lon_f,
            "elevation": _round(elev, ROUND_DIGITS),
            "units": norm_units,
            "raster_id": payload.get("rasterId"),
            "resolution_m": payload.get("resolution"),
        },
        indent=2,
    )


# --- 5. Offline Line Sinuosity Metrics ---

def _coords_sinuosity(coords: List[List[float]]) -> Dict[str, Any]:
    if len(coords) < MIN_LINE_COORDS:
        return {
            "geodesic_length_km": 0.0,
            "geodesic_length_m": 0.0,
            "straight_line_distance_km": 0.0,
            "sinuosity_ratio": None,
            "vertex_count": len(coords),
            "segment_count": 0,
            "mean_segment_length_km": 0.0,
        }
    total_km = 0.0
    for idx in range(len(coords) - 1):
        lon1, lat1 = float(coords[idx][0]), float(coords[idx][1])
        lon2, lat2 = float(coords[idx + 1][0]), float(coords[idx + 1][1])
        total_km += haversine_km(lat1, lon1, lat2, lon2)
    straight_km = haversine_km(float(coords[0][1]), float(coords[0][0]), float(coords[-1][1]), float(coords[-1][0]))
    sinuosity = (total_km / straight_km) if straight_km > 0.0 else None
    segments = len(coords) - 1
    return {
        "geodesic_length_km": _round(total_km, ROUND_DIGITS),
        "geodesic_length_m": _round(total_km * METERS_PER_KM, ROUND_DIGITS),
        "straight_line_distance_km": _round(straight_km, ROUND_DIGITS),
        "sinuosity_ratio": _round(sinuosity, ROUND_DIGITS) if sinuosity is not None else None,
        "vertex_count": len(coords),
        "segment_count": segments,
        "mean_segment_length_km": _round(total_km / segments, ROUND_DIGITS) if segments else 0.0,
    }


def _line_feature_metrics(geom: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    gtype = geom.get("type")
    raw_coords = geom.get("coordinates")
    if gtype == "LineString" and isinstance(raw_coords, list):
        return _coords_sinuosity(raw_coords)
    if gtype == "MultiLineString" and isinstance(raw_coords, list) and raw_coords:
        parts = [_coords_sinuosity(part) for part in raw_coords if isinstance(part, list) and part]
        if not parts:
            return None
        total_km = sum(float(p["geodesic_length_km"] or 0.0) for p in parts)
        straight_km = sum(float(p["straight_line_distance_km"] or 0.0) for p in parts)
        vertices = sum(int(p["vertex_count"]) for p in parts)
        segments = sum(int(p["segment_count"]) for p in parts)
        sinuosity = (total_km / straight_km) if straight_km > 0.0 else None
        return {
            "geodesic_length_km": _round(total_km, ROUND_DIGITS),
            "geodesic_length_m": _round(total_km * METERS_PER_KM, ROUND_DIGITS),
            "straight_line_distance_km": _round(straight_km, ROUND_DIGITS),
            "sinuosity_ratio": _round(sinuosity, ROUND_DIGITS) if sinuosity is not None else None,
            "vertex_count": vertices,
            "segment_count": segments,
            "mean_segment_length_km": _round(total_km / segments, ROUND_DIGITS) if segments else 0.0,
        }
    return None


def calculate_line_sinuosity_metrics(geojson: Any) -> str:
    """Compute geodesic length, endpoint distance, sinuosity ratio, and vertex metrics for LineStrings."""
    try:
        parsed = load_geojson_input(geojson)
    except ValueError as exc:
        return _error(str(exc))
    out_features: List[Dict[str, Any]] = []
    ratios: List[float] = []
    for feat in _features_of(parsed):
        geom = feat.get("geometry")
        if not isinstance(geom, dict):
            continue
        metrics = _line_feature_metrics(geom)
        if metrics is None:
            continue
        props = dict(feat.get("properties") or {})
        props.update(metrics)
        if metrics["sinuosity_ratio"] is not None:
            ratios.append(float(metrics["sinuosity_ratio"]))
        out_features.append({"type": "Feature", "geometry": geom, "properties": props})
    if not out_features:
        return _error("No LineString or MultiLineString features found in GeoJSON input.")
    mean_sin = sum(ratios) / len(ratios) if ratios else None
    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": out_features,
            "properties": {
                "operation": "calculate_line_sinuosity_metrics",
                "feature_count": len(out_features),
                "mean_sinuosity_ratio": _round(mean_sin, ROUND_DIGITS) if mean_sin is not None else None,
                "total_geodesic_length_km": _round(
                    sum(float(f["properties"]["geodesic_length_km"] or 0.0) for f in out_features), ROUND_DIGITS
                ),
            },
        },
        indent=2,
    )


# --- 6. Offline Spatiotemporal DBSCAN (ST-DBSCAN) ---

def _parse_timestamp_hours(raw: Any) -> Optional[Tuple[float, str]]:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val):
            return None
        secs = val / METERS_PER_KM if abs(val) > EPOCH_MS_CUTOFF else val
        dt = datetime.fromtimestamp(secs, tz=timezone.utc)
        return secs / SECONDS_PER_HOUR, dt.isoformat()
    text = str(raw).strip()
    if not text:
        return None
    normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt_utc = dt.astimezone(timezone.utc)
    return dt_utc.timestamp() / SECONDS_PER_HOUR, dt_utc.isoformat()


def _feature_lon_lat(feat: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    geom = feat.get("geometry")
    if not isinstance(geom, dict):
        return None
    if geom.get("type") == "Point":
        coords = geom.get("coordinates") or []
        if len(coords) >= MIN_LINE_COORDS:
            lon, lat = _to_float(coords[0]), _to_float(coords[1])
            if lon is not None and lat is not None:
                return lon, lat
    try:
        centroid = shape(geom).centroid
        return float(centroid.x), float(centroid.y)
    except (ValueError, TypeError):
        return None


def _run_dbscan_adjacency(adj: np.ndarray, min_samples: int) -> Tuple[List[int], List[bool]]:
    n = adj.shape[0]
    labels = [NOISE_CLUSTER_ID] * n
    is_core = [bool(int(adj[i].sum()) >= min_samples) for i in range(n)]
    visited = [False] * n
    cluster_id = 0
    for idx in range(n):
        if visited[idx] or not is_core[idx]:
            visited[idx] = True
            continue
        visited[idx] = True
        labels[idx] = cluster_id
        queue = [j for j in range(n) if adj[idx, j] and j != idx]
        while queue:
            cur = queue.pop()
            if not visited[cur]:
                visited[cur] = True
                if is_core[cur]:
                    queue.extend(j for j in range(n) if adj[cur, j] and not visited[j])
            if labels[cur] == NOISE_CLUSTER_ID:
                labels[cur] = cluster_id
        cluster_id += 1
    return labels, is_core


def _summarize_st_clusters(
    records: List[Tuple[Dict[str, Any], float, float, float, str]],
    labels: List[int],
) -> List[Dict[str, Any]]:
    grouped: Dict[int, List[int]] = {}
    for idx, cid in enumerate(labels):
        if cid != NOISE_CLUSTER_ID:
            grouped.setdefault(cid, []).append(idx)
    summaries: List[Dict[str, Any]] = []
    for cid in sorted(grouped):
        idxs = grouped[cid]
        lons = [records[i][1] for i in idxs]
        lats = [records[i][2] for i in idxs]
        hrs = [records[i][3] for i in idxs]
        isos = [records[i][4] for i in idxs]
        summaries.append(
            {
                "cluster_id": cid,
                "point_count": len(idxs),
                "start_utc": min(isos),
                "end_utc": max(isos),
                "duration_hours": _round(max(hrs) - min(hrs), ROUND_DIGITS),
                "centroid_lon": _round(sum(lons) / len(lons), ROUND_DIGITS),
                "centroid_lat": _round(sum(lats) / len(lats), ROUND_DIGITS),
            }
        )
    return summaries


def _extract_st_records(
    parsed: Dict[str, Any], tfield: str
) -> List[Tuple[Dict[str, Any], float, float, float, str]]:
    records: List[Tuple[Dict[str, Any], float, float, float, str]] = []
    for feat in _features_of(parsed):
        pt = _feature_lon_lat(feat)
        ts = _parse_timestamp_hours((feat.get("properties") or {}).get(tfield))
        if pt is not None and ts is not None:
            records.append((feat, pt[0], pt[1], ts[0], ts[1]))
    return records


def spatiotemporal_dbscan(
    geojson: Any,
    time_field: str,
    eps_km: float = 1.0,
    eps_hours: float = 24.0,
    min_samples: int = 3,
) -> str:
    """Cluster GeoJSON features using joint haversine spatial distance and timestamp proximity."""
    eps_km_f, eps_hr_f = _to_float(eps_km), _to_float(eps_hours)
    if eps_km_f is None or eps_km_f <= 0.0 or eps_hr_f is None or eps_hr_f <= 0.0:
        return _error("eps_km and eps_hours must be positive numbers.")
    min_pts = _clamp_int(min_samples, 1, 10000, 3)
    tfield = str(time_field or "").strip()
    if not tfield:
        return _error("time_field must be a non-empty property name.")
    try:
        parsed = load_geojson_input(geojson)
    except ValueError as exc:
        return _error(str(exc))

    records = _extract_st_records(parsed, tfield)
    if not records:
        return _error(f"No features contained both valid geometry and parseable '{tfield}' timestamps.")

    coords = np.array([[r[1], r[2]] for r in records], dtype=float)
    hours = np.array([r[3] for r in records], dtype=float)
    adj = (_haversine_matrix_km(coords, coords) <= eps_km_f) & (np.abs(hours[:, None] - hours[None, :]) <= eps_hr_f)
    labels, is_core = _run_dbscan_adjacency(adj, min_pts)

    out_features: List[Dict[str, Any]] = []
    for idx, (feat, _lon, _lat, _hr, iso_utc) in enumerate(records):
        props = dict(feat.get("properties") or {})
        props["cluster_id"] = labels[idx]
        props["is_core"] = is_core[idx]
        props["timestamp_utc"] = iso_utc
        out_features.append({"type": "Feature", "geometry": feat.get("geometry"), "properties": props})

    summaries = _summarize_st_clusters(records, labels)
    noise_count = sum(1 for cid in labels if cid == NOISE_CLUSTER_ID)
    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": out_features,
            "properties": {
                "operation": "spatiotemporal_dbscan",
                "time_field": tfield,
                "eps_km": eps_km_f,
                "eps_hours": eps_hr_f,
                "min_samples": min_pts,
                "feature_count": len(out_features),
                "cluster_count": len(summaries),
                "noise_count": noise_count,
                "clusters": summaries,
            },
        },
        indent=2,
    )


# --- Registry wiring ---

def _prop(kind: str, description: str) -> Dict[str, Any]:
    return {"type": kind, "description": description}


_LAT = _prop("number", "Latitude in decimal degrees (WGS84).")
_LON = _prop("number", "Longitude in decimal degrees (WGS84).")
_CASTS = {"integer": int, "number": float, "boolean": bool, "string": str, "array": list}


def _dispatch(func: Any, properties: Dict[str, Any], required: List[str], args: Dict[str, Any]) -> str:
    missing = [name for name in required if args.get(name) is None]
    if missing:
        return _error(f"Missing required argument(s): {', '.join(missing)}.")
    try:
        kwargs = {}
        for key, val in args.items():
            if key not in properties or val is None:
                continue
            ptype = properties[key].get("type")
            kwargs[key] = _CASTS[ptype](val) if ptype in _CASTS else val
    except (TypeError, ValueError) as exc:
        return _error(f"Invalid argument value: {exc}")
    return func(**kwargs)


def _tool_specs() -> List[Tuple[str, Any, str, Dict[str, Any], List[str]]]:
    return [
        (
            "query_inaturalist_observations",
            query_inaturalist_observations,
            "Search live iNaturalist citizen-science species observations within radius_km of (latitude, longitude).",
            {
                "latitude": _LAT,
                "longitude": _LON,
                "radius_km": _prop("number", "Search radius in kilometers (0-500, default 10)."),
                "taxon_name": _prop("string", "Optional scientific or common taxon filter."),
                "limit": _prop("integer", "Maximum observations to return (1-200, default 50)."),
            },
            ["latitude", "longitude"],
        ),
        (
            "query_country_profile",
            query_country_profile,
            "Fetch World Bank country metadata (region, income level, capital) and capital Point layer.",
            {"country": _prop("string", "Country name or 2/3-letter ISO code (e.g. 'Morocco' or 'MAR').")},
            ["country"],
        ),
        (
            "query_fema_disaster_declarations",
            query_fema_disaster_declarations,
            "Query OpenFEMA v2 disaster declarations for a US state/territory.",
            {
                "state": _prop("string", "2-letter US state or territory code (e.g. 'TX')."),
                "limit": _prop("integer", "Maximum declarations to return (1-1000, default 25)."),
                "incident_type": _prop("string", "Optional incident type filter (e.g. 'Fire', 'Flood')."),
            },
            ["state"],
        ),
        (
            "query_usgs_point_elevation",
            query_usgs_point_elevation,
            "Query USGS National Map 3DEP point elevation (US territories) at (latitude, longitude).",
            {
                "latitude": _LAT,
                "longitude": _LON,
                "units": {"type": "string", "enum": ["Meters", "Feet"], "description": "Elevation unit (Meters/Feet)."},
            },
            ["latitude", "longitude"],
        ),
        (
            "calculate_line_sinuosity_metrics",
            calculate_line_sinuosity_metrics,
            "Compute geodesic length, endpoint distance, sinuosity ratio, and vertex metrics for LineStrings.",
            {"geojson": _prop("string", "GeoJSON FeatureCollection/Feature, file path, or @layer handle.")},
            ["geojson"],
        ),
        (
            "spatiotemporal_dbscan",
            spatiotemporal_dbscan,
            "Run ST-DBSCAN clustering on GeoJSON features using haversine distance and timestamp proximity.",
            {
                "geojson": _prop("string", "GeoJSON FeatureCollection/Feature, file path, or @layer handle."),
                "time_field": _prop("string", "Feature property name containing ISO-8601 or epoch timestamps."),
                "eps_km": _prop("number", "Spatial neighborhood radius in kilometers (default 1.0)."),
                "eps_hours": _prop("number", "Temporal neighborhood window in hours (default 24.0)."),
                "min_samples": _prop("integer", "Minimum points required to form a cluster (default 3)."),
            },
            ["geojson", "time_field"],
        ),
    ]


def register_tools(registry: Any) -> None:
    """Register the 6 keyless open-data and trajectory analysis tools on a ToolRegistry."""
    for name, func, description, properties, required in _tool_specs():
        schema = {"type": "object", "properties": properties, "required": required}
        handler = functools.partial(_dispatch, func, properties, required)
        registry.register_tool(name=name, description=description, parameters=schema, handler=handler)
