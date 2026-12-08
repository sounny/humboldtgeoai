"""Live Environment & Climate Toolbox: seven keyless live services.

Open-Meteo ERA5 history and marine waves, NASA POWER climatology, NOAA/NWS alerts (US), USGS stream gauges (US),
NOAA CO-OPS tide predictions (US) and NOAA SWPC Kp/aurora. Each tool splits into a ``_fetch_*`` HTTP layer and
pure ``_parse_*``/``_build_*`` functions. Upstream failures or unexpected payload shapes return an explicit JSON
error; values are never fabricated.
"""

from __future__ import annotations

import json
import math
import re
from datetime import date, datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import requests

from validation import haversine_km, is_valid_lat_lon

USER_AGENT = "Humboldt-GeoAI/0.7 (https://github.com/sounny/humboldtgeoai)"

HTTP_ERROR_MIN, HTTP_NOT_FOUND, ERROR_TEXT_MAX = 400, 404, 300
DEFAULT_TIMEOUT, MIN_TIMEOUT, MAX_TIMEOUT = 30.0, 1.0, 120.0
HOURS_PER_DAY, FULL_CIRCLE_DEG, LON_WRAP_DEG, KM_PER_DEGREE = 24, 360.0, 180.0, 111.0
BBOX_LENGTH, ROUND_DIGITS = 4, 4
NAME_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_]{1,60}$")

HISTORICAL_URL = "https://archive-api.open-meteo.com/v1/archive"
HISTORICAL_MIN_DATE = date(1940, 1, 1)
MAX_HISTORICAL_DAYS, MAX_VARIABLES = 3660, 15
HISTORICAL_DEFAULT_VARIABLES = (
    "temperature_2m_max temperature_2m_min temperature_2m_mean precipitation_sum "
    "wind_speed_10m_max shortwave_radiation_sum"
).split()

POWER_URL = "https://power.larc.nasa.gov/api/temporal/climatology/point"
POWER_COMMUNITIES = frozenset({"RE", "AG", "SB"})
POWER_DEFAULT_PARAMETERS = ["ALLSKY_SFC_SW_DWN", "T2M", "PRECTOTCORR", "WS10M"]
POWER_FILL_DEFAULT = -999.0
POWER_MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()

MARINE_URL = "https://marine-api.open-meteo.com/v1/marine"
MARINE_MAX_DAYS = 16
MARINE_VARIABLES = (
    "wave_height wave_period wave_direction wind_wave_height swell_wave_height sea_surface_temperature"
).split()

SWPC_KP_URL = "https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json"
SWPC_KP_FORECAST_URL = "https://services.swpc.noaa.gov/products/noaa-planetary-k-index-forecast.json"
SWPC_OVATION_URL = "https://services.swpc.noaa.gov/json/ovation_aurora_latest.json"
KP_HISTORY_ROWS, AURORA_VISIBLE_THRESHOLD_PCT = 24, 10
AURORA_RADIUS_KM, AURORA_MAX_CELL_DISTANCE_KM, AURORA_BAND_MARGIN_DEG = 500.0, 200.0, 2.0


class LiveServiceError(RuntimeError):
    """Raised when an upstream service reports an error."""

    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


# Network failures, upstream error payloads, and upstream payloads whose shape changed.
_UPSTREAM_ERRORS = (requests.RequestException, ValueError, LiveServiceError, KeyError, TypeError, IndexError)


def _dump(obj: Any) -> str:
    return json.dumps(obj, indent=2)


def _error(message: str) -> str:
    return json.dumps({"error": message}, indent=2)


def _fail(service: str, exc: Exception) -> str:
    return _error(f"{service} request failed or returned an unexpected payload ({type(exc).__name__}: {exc}).")


def _timeout(value: Any) -> float:
    try:
        return max(MIN_TIMEOUT, min(MAX_TIMEOUT, float(value)))
    except (TypeError, ValueError):
        return DEFAULT_TIMEOUT


def _clamp_int(value: Any, low: int, high: int) -> int:
    return max(low, min(high, int(value)))


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and not math.isnan(value)


def _validate_point(lat: Any, lon: Any, required: bool = True) -> Tuple[Optional[Tuple[float, float]], Optional[str]]:
    """Return ((lat, lon), None) for a valid WGS84 point or (None, error); both-or-neither when optional."""
    if not required and lat is None and lon is None:
        return None, None
    try:
        lat_f, lon_f = float(lat), float(lon)
    except (TypeError, ValueError):
        return None, "lat and lon must be numbers" + ("." if required else " and provided together.")
    if not is_valid_lat_lon(lat_f, lon_f):
        return None, "lat/lon out of WGS84 bounds (-90..90, -180..180)."
    return (lat_f, lon_f), None


def _validate_bbox(bbox: Any) -> Optional[str]:
    """Validate [min_lon, min_lat, max_lon, max_lat]; returns an error message or None."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != BBOX_LENGTH:
        return "bbox must be [min_lon, min_lat, max_lon, max_lat]."
    try:
        min_lon, min_lat, max_lon, max_lat = (float(v) for v in bbox)
    except (TypeError, ValueError):
        return "bbox values must be numbers."
    if not (is_valid_lat_lon(min_lat, min_lon) and is_valid_lat_lon(max_lat, max_lon)):
        return "bbox coordinates out of WGS84 bounds."
    if min_lon >= max_lon or min_lat >= max_lat:
        return "bbox must satisfy min_lon < max_lon and min_lat < max_lat."
    return None


def _error_text(resp: requests.Response) -> str:
    try:
        body = resp.json()
    except ValueError:
        return resp.reason or "no details returned"
    if isinstance(body, dict):
        for key in ("reason", "detail", "title"):
            if isinstance(body.get(key), str):
                return body[key][:ERROR_TEXT_MAX]
        items = body.get("messages") or [e.get("message") for e in body.get("parameterErrors", [])]
        if items:
            return "; ".join(str(m) for m in items)[:ERROR_TEXT_MAX]
    return str(body)[:ERROR_TEXT_MAX]


def _fetch_json(url: str, params: Optional[dict], timeout: float, accept: Optional[str] = None) -> Any:
    """HTTP GET returning parsed JSON; raises LiveServiceError (with status code) on HTTP errors."""
    headers = {"User-Agent": USER_AGENT, **({"Accept": accept} if accept else {})}
    resp = requests.get(url, params=params, headers=headers, timeout=timeout)
    if resp.status_code >= HTTP_ERROR_MIN:
        raise LiveServiceError(f"HTTP {resp.status_code}: {_error_text(resp)}", resp.status_code)
    return resp.json()


def _names(
    values: Any, defaults: List[str], label: str, upper: bool = False
) -> Tuple[Optional[List[str]], Optional[str]]:
    """Normalize a list or comma separated string of API names; returns (names, error)."""
    raw = (values.split(",") if isinstance(values, str) else list(values)) if values else defaults
    names = list(dict.fromkeys(str(v).strip().upper() if upper else str(v).strip() for v in raw if str(v).strip()))
    if not names or len(names) > MAX_VARIABLES or not all(NAME_PATTERN.match(n) for n in names):
        return None, f"{label} must be 1 to {MAX_VARIABLES} names made of letters, digits and underscores."
    return names, None


def _series_stats(times: Sequence[str], values: Sequence[Any], summable: bool) -> Dict[str, Any]:
    """Min/max/mean (and sum) with the dates of the extremes for a series that may contain nulls."""
    pairs = [(t, float(v)) for t, v in zip(times, values) if _is_number(v)]
    keys = ["min", "max", "mean", "date_of_min", "date_of_max"] + (["sum"] if summable else [])
    stats: Dict[str, Any] = {"count": len(pairs), "null_count": len(values) - len(pairs), **dict.fromkeys(keys)}
    if pairs:
        low, high, total = min(pairs, key=lambda p: p[1]), max(pairs, key=lambda p: p[1]), sum(v for _, v in pairs)
        stats.update(min=round(low[1], ROUND_DIGITS), max=round(high[1], ROUND_DIGITS), date_of_min=low[0])
        stats.update(mean=round(total / len(pairs), ROUND_DIGITS), date_of_max=high[0])
        if summable:
            stats["sum"] = round(total, ROUND_DIGITS)
    return stats


# --- 1. Historical weather (Open-Meteo ERA5 archive) ---
def _validate_historical(
    lat: Any, lon: Any, start_date: Any, end_date: Any, variables: Any, today: Optional[date] = None
) -> Tuple[Optional[dict], Optional[str]]:
    """Validate historical weather arguments; returns (request_info, error)."""
    point, err = _validate_point(lat, lon)
    names, name_err = _names(variables, HISTORICAL_DEFAULT_VARIABLES, "variables")
    if err or point is None:
        return None, err
    pattern = re.compile(r"\d{4}-\d{2}-\d{2}")
    if not all(isinstance(d, str) and pattern.fullmatch(d.strip()) for d in (start_date, end_date)):
        return None, "start_date and end_date must be ISO dates YYYY-MM-DD."
    try:
        start, end = date.fromisoformat(start_date.strip()), date.fromisoformat(end_date.strip())
    except ValueError:
        return None, "start_date and end_date must be valid calendar dates."
    today, days = today or datetime.now(tz=timezone.utc).date(), (end - start).days + 1
    if start < HISTORICAL_MIN_DATE:
        return None, f"start_date must be on or after {HISTORICAL_MIN_DATE.isoformat()} (ERA5 coverage)."
    if end > today:
        return None, f"end_date must not be in the future (today UTC is {today.isoformat()})."
    if start > end:
        return None, "start_date must be on or before end_date."
    if days > MAX_HISTORICAL_DAYS:
        return None, f"Date range is {days} days; the maximum is {MAX_HISTORICAL_DAYS} days per request."
    if name_err or names is None:
        return None, name_err
    return {"lat": point[0], "lon": point[1], "start": start, "end": end, "variables": names}, None


def _fetch_historical(info: dict, timeout: float) -> Any:
    params = {"latitude": info["lat"], "longitude": info["lon"], "start_date": info["start"].isoformat(),
              "end_date": info["end"].isoformat(), "daily": ",".join(info["variables"]), "timezone": "UTC"}
    return _fetch_json(HISTORICAL_URL, params, timeout)


def _parse_historical(payload: Any, info: dict) -> Dict[str, Any]:
    """Turn an Open-Meteo archive payload into the tool output with per-variable statistics."""
    daily, units, names = payload["daily"], payload.get("daily_units", {}), info["variables"]
    times = daily["time"]
    return {
        "operation": "query_historical_weather",
        "data_source": f"Open-Meteo Historical Weather API (ERA5 reanalysis), {HISTORICAL_URL}",
        "location": {"requested_lat": info["lat"], "requested_lon": info["lon"], "grid_lat": payload.get("latitude"),
                     "grid_lon": payload.get("longitude"), "elevation_m": payload.get("elevation")},
        "period": {"start": info["start"].isoformat(), "end": info["end"].isoformat(), "days": len(times)},
        "timezone": payload.get("timezone"),
        "units": {n: units.get(n) for n in names},
        "daily": {"time": times, **{n: daily[n] for n in names}},
        "summary": {n: {"unit": units.get(n), **_series_stats(times, daily[n], n.endswith("_sum"))} for n in names},
        "notes": "ERA5 reanalysis has a latency of a few days; the most recent days may be null.",
    }


def query_historical_weather(
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
    variables: Optional[List[str]] = None,
    timeout_seconds: float = DEFAULT_TIMEOUT,
) -> str:
    """Daily historical weather (ERA5 reanalysis) for a point with per-variable summary statistics.

    Data source: Open-Meteo Historical Weather API (ERA5), global, 1940 to a few days ago, no API key.
    ArcGIS Equivalent: Living Atlas -> ERA5 climate reanalysis time series.
    """
    info, err = _validate_historical(lat, lon, start_date, end_date, variables)
    if err or info is None:
        return _error(err or "invalid request")
    try:
        return _dump(_parse_historical(_fetch_historical(info, _timeout(timeout_seconds)), info))
    except _UPSTREAM_ERRORS as exc:
        return _fail("Open-Meteo historical weather", exc)


# --- 2. NASA POWER climatology ---
def _validate_power(lat: Any, lon: Any, parameters: Any, community: Any) -> Tuple[Optional[dict], Optional[str]]:
    """Validate NASA POWER climatology arguments."""
    point, err = _validate_point(lat, lon)
    names, name_err = _names(parameters, POWER_DEFAULT_PARAMETERS, "parameters", upper=True)
    comm = str(community or "RE").upper()
    if err or point is None:
        return None, err
    if name_err or names is None:
        return None, name_err
    if comm not in POWER_COMMUNITIES:
        return None, f"community must be one of {', '.join(sorted(POWER_COMMUNITIES))}."
    return {"lat": point[0], "lon": point[1], "parameters": names, "community": comm}, None


def _fetch_power(info: dict, timeout: float) -> Any:
    params = {"parameters": ",".join(info["parameters"]), "community": info["community"],
              "latitude": info["lat"], "longitude": info["lon"], "format": "JSON"}
    return _fetch_json(POWER_URL, params, timeout)


def _clean_fill(value: Any, fill_value: float) -> Optional[float]:
    """Map the POWER fill value (-999) and non-numeric entries to None."""
    return float(value) if _is_number(value) and not math.isclose(value, fill_value) else None


def _parse_power(payload: Any, info: dict) -> Dict[str, Any]:
    """Convert a POWER climatology payload to monthly/annual dicts with the fill value mapped to null."""
    block, header, meta = payload["properties"]["parameter"], payload["header"], payload.get("parameters", {})
    fill = float(header.get("fill_value", POWER_FILL_DEFAULT))
    present = [n for n in info["parameters"] if n in block]
    monthly = {n: {m: _clean_fill(block[n].get(m), fill) for m in POWER_MONTHS} for n in present}
    annual = {n: _clean_fill(block[n].get("ANN"), fill) for n in present}
    lon, lat, *elev = payload["geometry"]["coordinates"]
    nulls = sum(v is None for s in monthly.values() for v in s.values()) + sum(v is None for v in annual.values())
    return {
        "operation": "query_nasa_power_climatology",
        "data_source": f"NASA POWER Climatology API, {POWER_URL}",
        "community": info["community"],
        "location": {"requested_lat": info["lat"], "requested_lon": info["lon"], "grid_lat": lat, "grid_lon": lon,
                     "elevation_m": elev[0] if elev else None},
        "period": header.get("range"),
        "sources": header.get("sources"),
        "units": {n: meta.get(n, {}).get("units") for n in present},
        "long_names": {n: meta.get(n, {}).get("longname") for n in present},
        "monthly": monthly,
        "annual": annual,
        "fill_value": fill,
        "fill_value_handling": "Values equal to the POWER fill value are returned as null, never as numbers.",
        "null_value_count": nulls,
        "missing_parameters": [n for n in info["parameters"] if n not in block],
        "messages": payload.get("messages"),
    }


def query_nasa_power_climatology(
    lat: float,
    lon: float,
    parameters: Optional[List[str]] = None,
    community: str = "RE",
    timeout_seconds: float = DEFAULT_TIMEOUT,
) -> str:
    """Monthly and annual NASA POWER climatology (solar, temperature, rainfall, wind) for a point.

    Data source: NASA POWER Climatology API (MERRA-2 and CERES derived 25-year normals), no API key.
    ArcGIS Equivalent: Living Atlas -> NASA POWER climatology / solar resource layers.
    """
    info, err = _validate_power(lat, lon, parameters, community)
    if err or info is None:
        return _error(err or "invalid request")
    try:
        return _dump(_parse_power(_fetch_power(info, _timeout(timeout_seconds)), info))
    except _UPSTREAM_ERRORS as exc:
        return _fail("NASA POWER", exc)


# --- 6. Marine conditions (Open-Meteo Marine) ---
def _fetch_marine(lat: float, lon: float, days: int, timeout: float) -> Any:
    joined = ",".join(MARINE_VARIABLES)
    params = {"latitude": lat, "longitude": lon, "hourly": joined, "current": joined, "forecast_days": days,
              "timezone": "UTC"}
    return _fetch_json(MARINE_URL, params, timeout)


def _marine_day_block(day: str, times: Sequence[str], hourly: Dict[str, Any], units: Dict[str, Any]) -> Dict[str, Any]:
    """Max/mean of every non-directional marine variable for one UTC date (null when no data)."""
    block: Dict[str, Any] = {}
    for name in (n for n in MARINE_VARIABLES if n != "wave_direction"):
        vals = [float(v) for t, v in zip(times, hourly[name]) if t.startswith(day) and _is_number(v)]
        block[name] = {"max": round(max(vals), ROUND_DIGITS), "mean": round(sum(vals) / len(vals), ROUND_DIGITS),
                       "unit": units.get(name)} if vals else None
    return {"date": day, "variables": block}


def _parse_marine(payload: Any, lat: float, lon: float) -> Dict[str, Any]:
    """Turn an Open-Meteo Marine payload into daily summaries plus current values; errors over land."""
    hourly, current = payload["hourly"], payload.get("current") or {}
    if not (any(_is_number(v) for v in hourly["wave_height"]) or _is_number(current.get("wave_height"))):
        raise LiveServiceError(
            f"No marine data for ({lat}, {lon}): the point appears to be on land or outside the ocean wave model "
            f"(nearest grid cell {payload.get('latitude')}, {payload.get('longitude')}). Use an ocean or coastal point."
        )
    units, times = payload.get("hourly_units", {}), hourly["time"]
    return {
        "operation": "query_marine_conditions",
        "data_source": f"Open-Meteo Marine API (global wave model), {MARINE_URL}",
        "location": {"requested_lat": lat, "requested_lon": lon, "grid_lat": payload.get("latitude"),
                     "grid_lon": payload.get("longitude")},
        "timezone": payload.get("timezone"),
        "current": {"time": current.get("time"), "values": {n: current.get(n) for n in MARINE_VARIABLES},
                    "units": {n: payload.get("current_units", {}).get(n) for n in MARINE_VARIABLES}},
        "daily": [_marine_day_block(d, times, hourly, units) for d in dict.fromkeys(t[:10] for t in times)],
        "hours_covered": len(times),
    }


def query_marine_conditions(lat: float, lon: float, days: int = 3, timeout_seconds: float = DEFAULT_TIMEOUT) -> str:
    """Ocean wave, swell and sea surface temperature conditions with daily summaries for a marine point.

    Data source: Open-Meteo Marine API (global wave model, no key); returns an error for land points.
    ArcGIS Equivalent: Living Atlas -> Marine weather and wave forecast layers.
    """
    point, err = _validate_point(lat, lon)
    if err or point is None:
        return _error(err or "invalid request")
    try:
        payload = _fetch_marine(point[0], point[1], _clamp_int(days, 1, MARINE_MAX_DAYS), _timeout(timeout_seconds))
        return _dump(_parse_marine(payload, point[0], point[1]))
    except _UPSTREAM_ERRORS as exc:
        return _fail("Open-Meteo marine", exc)


# --- 7. Space weather and aurora (NOAA SWPC) ---
def _parse_kp(kp_rows: Sequence[dict], forecast_rows: Sequence[dict]) -> Dict[str, Any]:
    """Latest observed Kp, recent history and the estimated/predicted outlook."""
    history = [{"time_utc": r["time_tag"], "kp": float(r["Kp"]), "a_running": r.get("a_running")}
               for r in kp_rows[-KP_HISTORY_ROWS:]]
    scales = {r["time_tag"]: r.get("noaa_scale") for r in forecast_rows}
    outlook = [{"time_utc": r["time_tag"], "kp": float(r["kp"]), "status": r.get("observed"),
                "noaa_g_scale": r.get("noaa_scale")} for r in forecast_rows if r.get("observed") != "observed"]
    latest = {**history[-1], "noaa_g_scale": scales.get(history[-1]["time_utc"])}
    return {"latest_observed": latest, "history": history, "outlook": outlook}


def _cell_lon(cell: Sequence[float]) -> float:
    """Longitude of an OVATION cell converted from 0..359 to -180..180."""
    lon = float(cell[0])
    return lon - FULL_CIRCLE_DEG if lon > LON_WRAP_DEG else lon


def _cell_dict(cell: Sequence[float]) -> Dict[str, Any]:
    return {"lon": _cell_lon(cell), "lat": float(cell[1]), "probability_pct": cell[2]}


def _aurora_global_summary(cells: Sequence[Sequence[float]]) -> Dict[str, Any]:
    """Global OVATION summary: most probable cell and count of cells at or above the visibility threshold."""
    return {
        "cell_count": len(cells),
        "max_probability_cell": _cell_dict(max(cells, key=lambda c: c[2])),
        "cells_at_or_above_threshold": sum(1 for c in cells if c[2] >= AURORA_VISIBLE_THRESHOLD_PCT),
        "threshold_pct": AURORA_VISIBLE_THRESHOLD_PCT,
    }


def _aurora_point_summary(
    cells: Sequence[Sequence[float]], lat: float, lon: float, radius_km: float = AURORA_RADIUS_KM
) -> Dict[str, Any]:
    """Aurora probability at the nearest OVATION cell and the maximum within radius_km of the point."""
    band = max(radius_km / KM_PER_DEGREE, AURORA_BAND_MARGIN_DEG) + 1.0
    scored = [(haversine_km(lat, lon, float(c[1]), _cell_lon(c)), c) for c in cells if abs(float(c[1]) - lat) <= band]
    near_km, near = min(scored, key=lambda s: s[0]) if scored else (None, None)
    if near is None or near_km is None or near_km > AURORA_MAX_CELL_DISTANCE_KM:
        raise LiveServiceError("No OVATION aurora grid cell was found near the requested point.")
    inside = [s for s in scored if s[0] <= radius_km]
    peak_km, peak = max(inside, key=lambda s: s[1][2]) if inside else (None, None)
    return {
        "query": {"lat": lat, "lon": lon, "radius_km": radius_km},
        "nearest_cell": {**_cell_dict(near), "distance_km": round(near_km, 1)},
        "max_within_radius": {**_cell_dict(peak), "distance_km": round(peak_km, 1)} if peak is not None else None,
    }


def _build_space_weather(
    kp_rows: Any, forecast_rows: Any, ovation: Dict[str, Any], point: Optional[Tuple[float, float]]
) -> Dict[str, Any]:
    """Assemble the space weather and aurora output from the three SWPC payloads."""
    cells = ovation["coordinates"]
    aurora: Dict[str, Any] = {
        "model": "OVATION aurora nowcast",
        "observation_time": ovation.get("Observation Time"),
        "forecast_time": ovation.get("Forecast Time"),
        "data_format": ovation.get("Data Format"),
        "global": _aurora_global_summary(cells),
    }
    if point:
        aurora["point"] = _aurora_point_summary(cells, point[0], point[1])
    return {
        "operation": "query_space_weather_aurora",
        "data_source": "NOAA Space Weather Prediction Center (services.swpc.noaa.gov): Kp index and OVATION aurora",
        "kp": _parse_kp(kp_rows, forecast_rows),
        "aurora": aurora,
    }


def query_space_weather_aurora(
    lat: Optional[float] = None, lon: Optional[float] = None, timeout_seconds: float = DEFAULT_TIMEOUT
) -> str:
    """Planetary Kp index (observed and 3-day outlook) and OVATION aurora probability, optionally at a point.

    Data source: NOAA Space Weather Prediction Center open JSON products, global, no key.
    ArcGIS Equivalent: Living Atlas -> NOAA SWPC Aurora Forecast.
    """
    point, err = _validate_point(lat, lon, required=False)
    if err:
        return _error(err)
    wait = _timeout(timeout_seconds)
    try:
        kp_rows = _fetch_json(SWPC_KP_URL, None, wait)
        forecast_rows = _fetch_json(SWPC_KP_FORECAST_URL, None, wait)
        ovation = _fetch_json(SWPC_OVATION_URL, None, wait)
        return _dump(_build_space_weather(kp_rows, forecast_rows, ovation, point))
    except _UPSTREAM_ERRORS as exc:
        return _fail("NOAA SWPC", exc)


# --- Registry integration ---
def _opt_float(args: Dict[str, Any], key: str) -> Optional[float]:
    return None if args.get(key) is None else float(args[key])


def _prop(kind: str, description: str) -> Dict[str, Any]:
    return {"type": kind, "description": description}


def _register(registry: Any, name: str, description: str, props: dict, required: List[str], handler: Callable) -> None:
    parameters = {"type": "object", "properties": props, "required": required}
    registry.register_tool(name=name, description=description, parameters=parameters, handler=handler)


def register_tools(registry: Any) -> None:
    """Register the live environment and climate tools with a ToolRegistry.

    Data source: Open-Meteo, NASA POWER, NOAA/NWS, USGS Water Services, NOAA CO-OPS and NOAA SWPC live services.
    """
    point = {"lat": _prop("number", "Latitude in decimal degrees (-90..90)."),
             "lon": _prop("number", "Longitude in decimal degrees (-180..180).")}
    maybe = {"lat": _prop("number", "Latitude (use together with lon)."),
             "lon": _prop("number", "Longitude (use together with lat).")}
    names = {"type": "array", "items": {"type": "string"}}
    bbox = {"type": "array", "items": {"type": "number"}, "minItems": BBOX_LENGTH, "maxItems": BBOX_LENGTH,
            "description": "[min_lon, min_lat, max_lon, max_lat], at most 25 square degrees."}
    _register(
        registry, "query_historical_weather",
        "Daily historical weather for a point from the Open-Meteo ERA5 archive (1940 to a few days ago): temperature, "
        "precipitation, wind, solar radiation, with min/max/mean/sum and date-of-max statistics.",
        {**point, "start_date": _prop("string", "Start date YYYY-MM-DD."),
         "end_date": _prop("string", "End date YYYY-MM-DD (not in the future)."),
         "variables": {**names, "description": "Daily variables, e.g. temperature_2m_max, precipitation_sum."}},
        ["lat", "lon", "start_date", "end_date"],
        lambda a: query_historical_weather(float(a["lat"]), float(a["lon"]), str(a["start_date"]),
                                           str(a["end_date"]), a.get("variables")),
    )
    _register(
        registry, "query_nasa_power_climatology",
        "Monthly and annual NASA POWER climatology for a point (solar irradiance ALLSKY_SFC_SW_DWN, temperature T2M, "
        "rainfall PRECTOTCORR, wind WS10M). Fill values are returned as null.",
        {**point, "parameters": {**names, "description": "POWER parameter codes (default four core parameters)."},
         "community": _prop("string", "POWER community: RE (renewable energy), AG or SB.")},
        ["lat", "lon"],
        lambda a: query_nasa_power_climatology(float(a["lat"]), float(a["lon"]), a.get("parameters"),
                                               str(a.get("community") or "RE")),
    )
    _register(
        registry, "query_marine_conditions",
        "Ocean wave height, period, direction, swell and sea surface temperature for a marine point from Open-Meteo "
        "Marine: current values plus daily max/mean. Errors for land points.",
        {**point, "days": _prop("integer", "Forecast days (1..16, default 3).")},
        ["lat", "lon"],
        lambda a: query_marine_conditions(float(a["lat"]), float(a["lon"]), int(a.get("days") or 3)),
    )
    _register(
        registry, "query_space_weather_aurora",
        "NOAA SWPC planetary Kp index (latest, history, 3-day outlook) and OVATION aurora nowcast; with lat/lon "
        "returns the aurora probability at the nearest cell and the maximum within 500 km.",
        maybe,
        [],
        lambda a: query_space_weather_aurora(_opt_float(a, "lat"), _opt_float(a, "lon")),
    )
    from live_environment_us_tools import register_us_tools

    register_us_tools(registry)


__all__ = [
    "LiveServiceError",
    "query_historical_weather",
    "query_marine_conditions",
    "query_nasa_power_climatology",
    "query_space_weather_aurora",
    "register_tools",
]
