"""Live Environment & Climate Toolbox, US agency tools.

Keyless live US services:
- query_nws_alerts: NOAA/NWS active weather alerts with real forecast-zone polygons attached.
- query_usgs_streamgauges: USGS Water Services latest instantaneous values for stream gauges.
- query_tide_predictions: NOAA CO-OPS high/low tide predictions for the nearest station.

Shares its HTTP and validation helpers with ``live_environment_tools`` (which registers these tools too).
Upstream failures or unexpected payload shapes return an explicit JSON error; values are never fabricated.
"""

from __future__ import annotations

import html
import math
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from humboldt_geoai.live_environment_tools import (
    _UPSTREAM_ERRORS,
    BBOX_LENGTH,
    DEFAULT_TIMEOUT,
    HOURS_PER_DAY,
    HTTP_NOT_FOUND,
    ROUND_DIGITS,
    LiveServiceError,
    _clamp_int,
    _dump,
    _error,
    _fail,
    _fetch_json,
    _is_number,
    _opt_float,
    _prop,
    _register,
    _timeout,
    _validate_bbox,
    _validate_point,
)
from humboldt_geoai.validation import haversine_km

NWS_ALERTS_URL = "https://api.weather.gov/alerts/active"
NWS_ZONE_PREFIX = "https://api.weather.gov/zones/"
NWS_ACCEPT = "application/geo+json"
NWS_DEFAULT_LIMIT, NWS_MAX_LIMIT, NWS_MAX_ZONE_FETCHES = 50, 500, 30
NWS_TEXT_MAX, NWS_ZONE_DECIMALS = 1500, 3
NWS_SEVERITY_RANK = {"Extreme": 0, "Severe": 1, "Moderate": 2, "Minor": 3, "Unknown": 4}
NWS_AREA_CODES = frozenset(
    "AL AK AS AZ AR CA CO CT DE DC FL GA GU HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY "
    "NC ND MP OH OK OR PA PR RI SC SD TN TX UT VT VI VA WA WV WI WY "
    "AM AN GM LC LE LH LM LO LS PH PK PM PS PZ SL".split()
)
NWS_FIELDS = {
    "alert_id": "id", "event": "event", "headline": "headline", "severity": "severity", "certainty": "certainty",
    "urgency": "urgency", "status": "status", "message_type": "messageType", "area_desc": "areaDesc",
    "sender_name": "senderName", "sent": "sent", "effective": "effective", "onset": "onset", "expires": "expires",
    "ends": "ends", "description": "description", "instruction": "instruction",
}

USGS_IV_URL = "https://waterservices.usgs.gov/nwis/iv/"
USGS_MAX_BBOX_AREA_DEG2, USGS_NO_DATA = 25.0, -999999.0
USGS_DEFAULT_LIMIT, USGS_MAX_LIMIT = 500, 2000
USGS_PARAMETER_PATTERN = re.compile(r"^\d{5}$")

TIDE_STATIONS_URL = "https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations.json"
TIDE_DATA_URL = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
TIDE_DEFAULT_MAX_DISTANCE_KM, TIDE_MAX_DISTANCE_KM, TIDE_MAX_DAYS = 100.0, 500.0, 31


# --- 3. NWS alerts ---
def _build_alert_query(lat: Any, lon: Any, state: Any, severity: Any) -> Tuple[Optional[dict], Optional[str]]:
    """Build api.weather.gov alert query parameters from tool arguments."""
    point, err = _validate_point(lat, lon, required=False)
    code = str(state or "").strip().upper()
    tokens = [t.strip().capitalize() for t in str(severity or "").split(",") if t.strip()]
    if err:
        return None, err
    if point and code:
        return None, "Provide either lat/lon or state, not both."
    if code and code not in NWS_AREA_CODES:
        return None, f"state must be a US state/territory/marine area code such as TX, got '{state}'."
    if severity and (not tokens or any(t not in NWS_SEVERITY_RANK for t in tokens)):
        return None, f"severity must be one or more of {', '.join(NWS_SEVERITY_RANK)} (comma separated)."
    params: Dict[str, Any] = {"status": "actual"}
    params.update({"point": f"{point[0]:.4f},{point[1]:.4f}"} if point else {})
    params.update({"area": code} if code else {})
    params.update({"severity": ",".join(tokens)} if tokens else {})
    return params, None


def _select_alerts(payload: Any, limit: int) -> List[dict]:
    """Alert features sorted by severity (most severe first), truncated to the limit."""
    unknown = len(NWS_SEVERITY_RANK)
    features = payload["features"]
    return sorted(features, key=lambda f: NWS_SEVERITY_RANK.get(f["properties"].get("severity"), unknown))[:limit]


def _alert_zone_urls(feature: dict) -> List[str]:
    zones = feature["properties"].get("affectedZones") or []
    return [z for z in zones if isinstance(z, str) and z.startswith(NWS_ZONE_PREFIX)]


def _zone_urls_needing_geometry(selected: Sequence[dict], max_zones: int) -> List[str]:
    """Ordered unique zone URLs for polygon-less alerts, all-or-nothing per alert within a fetch budget."""
    urls: List[str] = []
    for feature in (f for f in selected if not f.get("geometry")):
        zones = _alert_zone_urls(feature)
        extra = [z for z in zones if z not in urls]
        if zones and len(urls) + len(extra) <= max_zones:
            urls.extend(extra)
    return urls


def _fetch_zone_geometries(urls: Sequence[str], timeout: float) -> Tuple[Dict[str, dict], List[str]]:
    """Fetch real forecast-zone polygons from api.weather.gov; returns (geometries, failures)."""
    geoms: Dict[str, dict] = {}
    failures: List[str] = []
    for url in urls:
        try:
            geom = _fetch_json(url, None, timeout, NWS_ACCEPT)["geometry"]
        except _UPSTREAM_ERRORS as exc:
            failures.append(f"{url}: {type(exc).__name__}: {exc}")
            continue
        if geom and geom["coordinates"]:
            geoms[url] = geom
        else:
            failures.append(f"{url}: zone has no geometry")
    return geoms, failures


def _round_coords(node: Any) -> Any:
    """Round nested GeoJSON coordinates to NWS_ZONE_DECIMALS (about 100 m)."""
    if node and isinstance(node[0], (int, float)):
        return [round(float(c), NWS_ZONE_DECIMALS) for c in node]
    return [_round_coords(child) for child in node]


def _merge_zone_geometries(geometries: Sequence[dict]) -> Optional[dict]:
    """Merge Polygon/MultiPolygon zone geometries into one rounded MultiPolygon."""
    polygons: List[Any] = []
    for geom in geometries:
        polygons.extend([geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"])
    return {"type": "MultiPolygon", "coordinates": _round_coords(polygons)} if polygons else None


def _resolve_alert_geometry(feature: dict, zone_geoms: Dict[str, dict]) -> Tuple[Optional[dict], str]:
    """(geometry, source): the alert polygon, else its fully resolved forecast zones, else (None, 'none')."""
    if feature.get("geometry"):
        return feature["geometry"], "alert_polygon"
    zones = _alert_zone_urls(feature)
    resolved = zones and all(z in zone_geoms for z in zones)
    merged = _merge_zone_geometries([zone_geoms[z] for z in zones]) if resolved else None
    return (merged, "nws_forecast_zones") if merged else (None, "none")


def _alert_properties(feature: dict, source: str) -> Dict[str, Any]:
    p = feature["properties"]
    props = {out: p.get(src) for out, src in NWS_FIELDS.items()}
    for key in ("description", "instruction"):
        props[key] = props[key][:NWS_TEXT_MAX] if isinstance(props[key], str) else None
    return {**props, "ugc_zones": (p.get("geocode") or {}).get("UGC"), "geometry_source": source}


def _build_alert_collection(
    selected: Sequence[dict], zone_geoms: Dict[str, dict], failures: Sequence[str], meta: Dict[str, Any]
) -> Dict[str, Any]:
    """FeatureCollection of alerts; alerts with no obtainable geometry are listed in the properties."""
    features: List[dict] = []
    without: List[dict] = []
    for feature in selected:
        geometry, source = _resolve_alert_geometry(feature, zone_geoms)
        props = _alert_properties(feature, source)
        if geometry is None:
            without.append({k: props[k] for k in ("alert_id", "event", "headline", "severity", "area_desc")})
        else:
            features.append({"type": "Feature", "geometry": geometry, "properties": props})
    return {
        "type": "FeatureCollection",
        "features": features,
        "properties": {
            "operation": "query_nws_alerts",
            "data_source": f"NOAA/NWS api.weather.gov active alerts (United States only), {NWS_ALERTS_URL}",
            **meta,
            "alert_count": len(selected),
            "feature_count": len(features),
            "alerts_without_geometry": without,
            "zone_fetch_failures": list(failures),
        },
    }


def query_nws_alerts(
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    state: Optional[str] = None,
    severity: Optional[str] = None,
    limit: int = NWS_DEFAULT_LIMIT,
    attach_zone_geometry: bool = True,
    timeout_seconds: float = DEFAULT_TIMEOUT,
) -> str:
    """Active NOAA/NWS weather alerts for a US point, a US state/area, or nationwide (US only).

    Data source: NOAA National Weather Service api.weather.gov (United States and territories only, no key).
    Most alerts carry no polygon, so their real forecast-zone polygons are attached when possible.
    ArcGIS Equivalent: Living Atlas -> NWS Watches, Warnings and Advisories.
    """
    params, err = _build_alert_query(lat, lon, state, severity)
    if err or params is None:
        return _error(err or "invalid request")
    wait = _timeout(timeout_seconds)
    try:
        payload = _fetch_json(NWS_ALERTS_URL, params, wait, NWS_ACCEPT)
        selected = _select_alerts(payload, _clamp_int(limit, 1, NWS_MAX_LIMIT))
        urls = _zone_urls_needing_geometry(selected, NWS_MAX_ZONE_FETCHES) if attach_zone_geometry else []
        zone_geoms, failures = _fetch_zone_geometries(urls, wait)
        meta = {"query": {k: v for k, v in params.items() if k != "status"}, "feed_title": payload.get("title"),
                "feed_updated": payload.get("updated"), "total_matching_alerts": len(payload["features"])}
        return _dump(_build_alert_collection(selected, zone_geoms, failures, meta))
    except _UPSTREAM_ERRORS as exc:
        return _fail("NWS alerts", exc)


# --- 4. USGS stream gauges ---
def _validate_usgs(bbox: Any, parameter_code: Any) -> Tuple[Optional[dict], Optional[str]]:
    """Validate the USGS bbox (max 25 square degrees) and parameter code."""
    err = _validate_bbox(bbox)
    if err:
        return None, err
    min_lon, min_lat, max_lon, max_lat = (round(float(v), ROUND_DIGITS) for v in bbox)
    area, code = (max_lon - min_lon) * (max_lat - min_lat), str(parameter_code or "00060").strip()
    if area > USGS_MAX_BBOX_AREA_DEG2:
        return None, (f"bbox covers {area:.2f} square degrees; USGS Water Services allows at most "
                      f"{USGS_MAX_BBOX_AREA_DEG2:.0f}. Use a smaller bbox.")
    if not USGS_PARAMETER_PATTERN.match(code):
        return None, "parameter_code must be a 5-digit USGS code such as 00060 (discharge) or 00065 (gage height)."
    return {"bbox": f"{min_lon},{min_lat},{max_lon},{max_lat}", "parameter_code": code, "area_deg2": area}, None


def _fetch_usgs(info: dict, timeout: float) -> Any:
    """Fetch latest instantaneous values; a 404 from USGS means no sites matched and yields None."""
    params = {"format": "json", "bBox": info["bbox"], "parameterCd": info["parameter_code"], "siteStatus": "active"}
    try:
        return _fetch_json(USGS_IV_URL, params, timeout)
    except LiveServiceError as exc:
        if exc.status_code == HTTP_NOT_FOUND:
            return None
        raise


def _clean_usgs_value(text: Any, no_data: Any = None) -> Optional[float]:
    """Parse a USGS value string; the no-data sentinel and unparsable values become None."""
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    sentinels = [USGS_NO_DATA] + ([float(no_data)] if _is_number(no_data) else [])
    return None if math.isnan(value) or any(math.isclose(value, s) for s in sentinels) else value


def _to_utc_iso(text: Any) -> Optional[str]:
    try:
        stamp = datetime.fromisoformat(str(text))
    except ValueError:
        return None
    return stamp.astimezone(timezone.utc).isoformat(timespec="seconds") if stamp.tzinfo else None


def _usgs_record(series: dict) -> Dict[str, Any]:
    """Convert one USGS timeSeries entry into a flat gauge record."""
    source, var = series["sourceInfo"], series["variable"]
    geo, readings = source["geoLocation"]["geogLocation"], series["values"][0]["value"]
    latest = readings[-1] if readings else {}
    props = {
        "site_number": source["siteCode"][0]["value"],
        "site_name": source.get("siteName"),
        "parameter_code": var["variableCode"][0]["value"],
        "parameter_name": html.unescape(var.get("variableName") or "") or None,
        "parameter_description": var.get("variableDescription"),
        "unit": var["unit"]["unitCode"],
        "value": _clean_usgs_value(latest.get("value"), var.get("noDataValue")),
        "timestamp_local": latest.get("dateTime"),
        "timestamp_utc": _to_utc_iso(latest.get("dateTime")),
        "qualifiers": latest.get("qualifiers"),
    }
    return {"lat": float(geo["latitude"]), "lon": float(geo["longitude"]), "props": props}


def _build_usgs_collection(payload: Any, info: dict, limit: int) -> Dict[str, Any]:
    """Point FeatureCollection with one feature per gauge (the freshest series wins when a site has several)."""
    best: Dict[str, dict] = {}
    counts: Dict[str, int] = {}
    for series in ([] if payload is None else payload["value"]["timeSeries"]):
        record = _usgs_record(series)
        site = record["props"]["site_number"]
        counts[site] = counts.get(site, 0) + 1
        if site not in best or (record["props"]["timestamp_utc"] or "") > (best[site]["props"]["timestamp_utc"] or ""):
            best[site] = record
    features = []
    for site, rec in list(best.items())[:limit]:
        rec["props"]["series_count"] = counts[site]
        geometry = {"type": "Point", "coordinates": [rec["lon"], rec["lat"]]}
        features.append({"type": "Feature", "geometry": geometry, "properties": rec["props"]})
    values = [f["properties"]["value"] for f in features if f["properties"]["value"] is not None]
    return {
        "type": "FeatureCollection",
        "features": features,
        "properties": {
            "operation": "query_usgs_streamgauges",
            "data_source": f"USGS Water Services Instantaneous Values, {USGS_IV_URL}",
            "bbox": info["bbox"],
            "bbox_area_deg2": round(info["area_deg2"], ROUND_DIGITS),
            "parameter_code": info["parameter_code"],
            "gauge_count": len(best),
            "feature_count": len(features),
            "null_value_count": len(features) - len(values),
            "value_min": min(values) if values else None,
            "value_max": max(values) if values else None,
            "no_data_handling": f"USGS no-data sentinel ({USGS_NO_DATA:.0f}) is returned as null.",
        },
    }


def query_usgs_streamgauges(
    bbox: List[float],
    parameter_code: str = "00060",
    limit: int = USGS_DEFAULT_LIMIT,
    timeout_seconds: float = DEFAULT_TIMEOUT,
) -> str:
    """Latest USGS stream gauge readings (discharge, gage height, ...) inside a bounding box (US only).

    Data source: USGS Water Services instantaneous values (bBox limited to 25 square degrees), no key.
    ArcGIS Equivalent: Living Atlas -> USGS Stream Gauges / Current Water Conditions.
    """
    info, err = _validate_usgs(bbox, parameter_code)
    if err or info is None:
        return _error(err or "invalid request")
    try:
        payload = _fetch_usgs(info, _timeout(timeout_seconds))
        return _dump(_build_usgs_collection(payload, info, _clamp_int(limit, 1, USGS_MAX_LIMIT)))
    except _UPSTREAM_ERRORS as exc:
        return _fail("USGS Water Services", exc)


# --- 5. NOAA CO-OPS tide predictions ---
def _nearest_tide_station(stations: Sequence[dict], lat: float, lon: float) -> Tuple[Optional[dict], Optional[float]]:
    """Nearest station by haversine distance: (station, km), or (None, None) if there are none."""
    located = [s for s in stations if _is_number(s.get("lat")) and _is_number(s.get("lng"))]
    scored = [(haversine_km(lat, lon, float(s["lat"]), float(s["lng"])), s) for s in located]
    if not scored:
        return None, None
    dist, station = min(scored, key=lambda pair: pair[0])
    return station, dist


def _fetch_tide_predictions(station_id: str, begin: str, days: int, timeout: float) -> Any:
    params = {"product": "predictions", "interval": "hilo", "datum": "MLLW", "time_zone": "gmt", "units": "metric",
              "format": "json", "station": station_id, "begin_date": begin, "range": days * HOURS_PER_DAY,
              "application": "Humboldt-GeoAI"}
    return _fetch_json(TIDE_DATA_URL, params, timeout)


def _parse_tide_predictions(payload: Any, station: dict, distance_km: float, begin: str) -> Dict[str, Any]:
    """Turn a CO-OPS predictions payload into the tool output with a high/low event list."""
    if isinstance(payload.get("error"), dict):
        raise LiveServiceError(str(payload["error"].get("message") or "CO-OPS returned an error"))
    names = {"H": "high", "L": "low"}
    events = [{"time_utc": datetime.strptime(r["t"], "%Y-%m-%d %H:%M").strftime("%Y-%m-%dT%H:%M:00Z"),
               "type": names.get(r["type"], r["type"]), "height_m": float(r["v"])} for r in payload["predictions"]]
    highs = [e["height_m"] for e in events if e["type"] == "high"]
    lows = [e["height_m"] for e in events if e["type"] == "low"]
    return {
        "operation": "query_tide_predictions",
        "data_source": f"NOAA CO-OPS Tides and Currents (metadata API + datagetter), {TIDE_DATA_URL}",
        "station": {"id": station.get("id"), "name": station.get("name"), "state": station.get("state"),
                    "lat": station.get("lat"), "lon": station.get("lng"),
                    "station_type": "harmonic" if station.get("type") == "R" else "subordinate"},
        "distance_km": round(distance_km, 2),
        "begin_date": begin,
        "datum": "MLLW",
        "time_zone": "GMT",
        "units": "metres above MLLW",
        "event_count": len(events),
        "highest_high_m": max(highs) if highs else None,
        "lowest_low_m": min(lows) if lows else None,
        "events": events,
    }


def query_tide_predictions(
    lat: float,
    lon: float,
    days: int = 2,
    max_distance_km: float = TIDE_DEFAULT_MAX_DISTANCE_KM,
    timeout_seconds: float = DEFAULT_TIMEOUT,
) -> str:
    """High/low tide predictions from the nearest NOAA CO-OPS station (US coasts and territories).

    Data source: NOAA CO-OPS Tides and Currents; refuses when the nearest station is farther than max_distance_km.
    ArcGIS Equivalent: Living Atlas -> NOAA Tide Stations and Predictions.
    """
    point, err = _validate_point(lat, lon)
    if err or point is None:
        return _error(err or "invalid request")
    try:
        day_count = _clamp_int(days, 1, TIDE_MAX_DAYS)
        limit_km = max(1.0, min(TIDE_MAX_DISTANCE_KM, float(max_distance_km)))
    except (TypeError, ValueError):
        return _error("days must be an integer and max_distance_km a number.")
    wait, begin = _timeout(timeout_seconds), datetime.now(tz=timezone.utc).strftime("%Y%m%d")
    try:
        stations = _fetch_json(TIDE_STATIONS_URL, {"type": "tidepredictions"}, wait)["stations"]
        station, dist = _nearest_tide_station(stations, point[0], point[1])
        if station is None or dist is None:
            return _error("No CO-OPS tide prediction stations were returned.")
        if dist > limit_km:
            return _error(f"Nearest CO-OPS tide station '{station.get('name')}' ({station.get('id')}) is {dist:.1f} km "
                          f"away, beyond max_distance_km={limit_km:.0f}. NOAA predictions cover US waters only.")
        payload = _fetch_tide_predictions(str(station["id"]), begin, day_count, wait)
        return _dump(_parse_tide_predictions(payload, station, dist, begin))
    except _UPSTREAM_ERRORS as exc:
        return _fail("NOAA CO-OPS", exc)


def register_us_tools(registry: Any) -> None:
    """Register the US agency tools (NWS alerts, USGS gauges, CO-OPS tides) with a ToolRegistry.

    Data source: NOAA/NWS, USGS Water Services and NOAA CO-OPS live services.
    """
    point = {"lat": _prop("number", "Latitude in decimal degrees (-90..90)."),
             "lon": _prop("number", "Longitude in decimal degrees (-180..180).")}
    maybe = {"lat": _prop("number", "Latitude (use together with lon)."),
             "lon": _prop("number", "Longitude (use together with lat).")}
    bbox = {"type": "array", "items": {"type": "number"}, "minItems": BBOX_LENGTH, "maxItems": BBOX_LENGTH,
            "description": "[min_lon, min_lat, max_lon, max_lat], at most 25 square degrees."}
    _register(
        registry, "query_nws_alerts",
        "Active NOAA/NWS weather alerts (United States and territories ONLY) for a point or a US state, as polygons "
        "(forecast-zone geometry is attached when the alert has none).",
        {**maybe, "state": _prop("string", "Two-letter US state or territory code such as TX."),
         "severity": _prop("string", "Extreme, Severe, Moderate, Minor (comma separated)."),
         "limit": _prop("integer", "Maximum alerts returned, most severe first (default 50).")},
        [],
        lambda a: query_nws_alerts(_opt_float(a, "lat"), _opt_float(a, "lon"), a.get("state"), a.get("severity"),
                                   int(a.get("limit") or NWS_DEFAULT_LIMIT)),
    )
    _register(
        registry, "query_usgs_streamgauges",
        "Latest USGS stream gauge readings (default discharge 00060; 00065 is gage height) inside a bounding box of "
        "at most 25 square degrees (United States only), as Point features.",
        {"bbox": bbox, "parameter_code": _prop("string", "5-digit USGS parameter code (default 00060)."),
         "limit": _prop("integer", "Maximum gauges returned (default 500).")},
        ["bbox"],
        lambda a: query_usgs_streamgauges([float(v) for v in a["bbox"]], str(a.get("parameter_code") or "00060"),
                                          int(a.get("limit") or USGS_DEFAULT_LIMIT)),
    )
    _register(
        registry, "query_tide_predictions",
        "High/low tide predictions (metres above MLLW, GMT) from the nearest NOAA CO-OPS station to a US coastal "
        "point. Refuses if the nearest station is farther than max_distance_km.",
        {**point, "days": _prop("integer", "Days of predictions starting today UTC (1..31, default 2)."),
         "max_distance_km": _prop("number", "Maximum station distance in km (default 100).")},
        ["lat", "lon"],
        lambda a: query_tide_predictions(float(a["lat"]), float(a["lon"]), int(a.get("days") or 2),
                                         float(a.get("max_distance_km") or TIDE_DEFAULT_MAX_DISTANCE_KM)),
    )


__all__ = ["query_nws_alerts", "query_tide_predictions", "query_usgs_streamgauges", "register_us_tools"]


__all__ = [
    "query_nws_alerts",
    "query_tide_predictions",
    "query_usgs_streamgauges",
    "register_us_tools",
]
