"""Live Orbital Tracking, Astronomical Ephemeris & OpenStreetMap Urban Morphology Toolbox.

- query_iss_position_and_passes: Live ISS position, velocity, visibility, geodesic footprint & observer slant/elev.
- query_sun_moon_ephemeris: Offline exact solar twilight & lunar phase/illumination ephemeris.
- query_overpass_landuse_summary: Live OpenStreetMap Overpass urban morphology summary around a point.

Upstream failures return explicit JSON errors; nothing is fabricated.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import requests
from pyproj import Geod

from humboldt_geoai.tool_common import error_json as _err, round_or_none as _clean
from humboldt_geoai.validation import is_valid_lat_lon

__all__ = [
    "query_iss_position_and_passes",
    "query_sun_moon_ephemeris",
    "query_overpass_landuse_summary",
    "register_tools",
]

USER_AGENT = "Humboldt-GeoAI/0.8 (https://github.com/sounny/humboldtgeoai)"
ISS_API_URL = "https://api.wheretheiss.at/v1/satellites/25544"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
OVERPASS_FALLBACK_URL = "https://overpass.openstreetmap.fr/api/interpreter"

_EARTH_RADIUS_KM = 6371.0088
_FOOTPRINT_VERTS = 48
_MIN_RADIUS_M = 50
_MAX_RADIUS_M = 3000
_DEFAULT_RADIUS_M = 250
_DEFAULT_TIMEOUT = 15.0
_MAX_TIMEOUT = 45.0
_HALF = 0.5
_FULL_CIRCLE_DEG = 360.0
_SUN_REF_JD = 2451545.0
_SYNODIC_MONTH_DAYS = 29.530588853
_NEW_MOON_REF_JD = 2451550.09765
_EPOCH_UNIX_JD = 2440587.5
_SECONDS_PER_DAY = 86400.0
_PHASE_STEP = 8.0
_MAX_OVERPASS_ELS = 2500
_SOLAR_ZENITH_SUNRISE = 90.833
_SOLAR_ZENITH_CIVIL = 96.0
_SOLAR_ZENITH_NAUTICAL = 102.0
_SOLAR_ZENITH_ASTRO = 108.0
_KM_PER_AU = 149597870.7


# ---------------------------------------------------------------------------
# 1. Live ISS Tracking
# ---------------------------------------------------------------------------


def _fetch_iss(timeout: float) -> Dict[str, Any]:
    resp = requests.get(ISS_API_URL, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def _observer_geometry(
    obs_lat: float, obs_lon: float, sat_lat: float, sat_lon: float, sat_alt_km: float
) -> Dict[str, Any]:
    geod = Geod(ellps="WGS84")
    az, _, ground_m = geod.inv(obs_lon, obs_lat, sat_lon, sat_lat)
    ground_km = ground_m / 1000.0
    psi = ground_km / _EARTH_RADIUS_KM
    r_sat = _EARTH_RADIUS_KM + sat_alt_km
    slant_km = math.sqrt(_EARTH_RADIUS_KM**2 + r_sat**2 - 2.0 * _EARTH_RADIUS_KM * r_sat * math.cos(psi))
    sin_el = (r_sat * math.cos(psi) - _EARTH_RADIUS_KM) / max(slant_km, 1e-9)
    elev_deg = math.degrees(math.asin(max(-1.0, min(1.0, sin_el))))
    return {
        "observer_lat": obs_lat,
        "observer_lon": obs_lon,
        "ground_distance_km": _clean(ground_km, 2),
        "slant_range_km": _clean(slant_km, 2),
        "azimuth_deg": _clean(az % _FULL_CIRCLE_DEG, 2),
        "elevation_angle_deg": _clean(elev_deg, 2),
        "visible_above_horizon": elev_deg > 0.0,
    }


def _footprint_ring(lat: float, lon: float, radius_km: float) -> List[List[float]]:
    geod = Geod(ellps="WGS84")
    ring = []
    for i in range(_FOOTPRINT_VERTS):
        az = i * (_FULL_CIRCLE_DEG / _FOOTPRINT_VERTS)
        lon_p, lat_p, _ = geod.fwd(lon, lat, az, radius_km * 1000.0)
        ring.append([round(lon_p, 4), round(lat_p, 4)])
    ring.append(ring[0])
    return ring


def _build_iss_collection(payload: Dict[str, Any], observer: Optional[Tuple[float, float]]) -> Dict[str, Any]:
    lat = float(payload["latitude"])
    lon = float(payload["longitude"])
    alt_km = float(payload["altitude"])
    vel_kmh = float(payload["velocity"])
    footprint_diam_km = float(payload["footprint"])
    ts = int(payload["timestamp"])
    iso_time = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="seconds")

    pt_props: Dict[str, Any] = {
        "feature_role": "iss_subsatellite_point",
        "name": payload.get("name", "iss").upper(),
        "norad_id": payload.get("id", 25544),
        "timestamp_utc": iso_time,
        "altitude_km": _clean(alt_km, 3),
        "velocity_kmh": _clean(vel_kmh, 2),
        "visibility": payload.get("visibility"),
        "footprint_diameter_km": _clean(footprint_diam_km, 2),
        "solar_lat": _clean(float(payload["solar_lat"]), 4),
        "solar_lon": _clean(float(payload["solar_lon"]), 4),
    }
    if observer is not None:
        pt_props["observer_pass"] = _observer_geometry(observer[0], observer[1], lat, lon, alt_km)

    ring = _footprint_ring(lat, lon, footprint_diam_km * _HALF)
    pt_geom = {"type": "Point", "coordinates": [round(lon, 6), round(lat, 6)]}
    features = [
        {"type": "Feature", "geometry": pt_geom, "properties": pt_props},
        {
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {
                "feature_role": "iss_visibility_footprint",
                "radius_km": _clean(footprint_diam_km * _HALF, 2),
                "timestamp_utc": iso_time,
            },
        },
    ]
    return {
        "type": "FeatureCollection",
        "features": features,
        "properties": {
            "operation": "query_iss_position_and_passes",
            "data_source": f"Where The ISS At? API ({ISS_API_URL})",
            "timestamp_utc": iso_time,
            "feature_count": len(features),
        },
    }


def query_iss_position_and_passes(
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    timeout_seconds: float = _DEFAULT_TIMEOUT,
) -> str:
    """Query live International Space Station telemetry, ground footprint, and observer slant/elevation.

    Data source: Where The ISS At? REST API (NORAD 25544), no API key.
    """
    observer: Optional[Tuple[float, float]] = None
    if (lat is None) != (lon is None):
        return _err("Provide both lat and lon together, or omit both.")
    if lat is not None and lon is not None:
        lat_f, lon_f = float(lat), float(lon)
        if not is_valid_lat_lon(lat_f, lon_f):
            return _err("lat/lon out of WGS84 bounds.")
        observer = (lat_f, lon_f)

    timeout = max(2.0, min(_MAX_TIMEOUT, float(timeout_seconds)))
    try:
        payload = _fetch_iss(timeout)
        return json.dumps(_build_iss_collection(payload, observer), indent=2)
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        return _err(f"ISS telemetry request failed: {exc}")


# ---------------------------------------------------------------------------
# 2. Offline Solar & Lunar Ephemeris
# ---------------------------------------------------------------------------


def _solar_angles_for_dt(lat: float, lon: float, dt_utc: datetime) -> Dict[str, Any]:
    jd = dt_utc.timestamp() / _SECONDS_PER_DAY + _EPOCH_UNIX_JD
    n = jd - _SUN_REF_JD
    mean_lon = (280.460 + 0.9856474 * n) % _FULL_CIRCLE_DEG
    g_rad = math.radians((357.528 + 0.9856003 * n) % _FULL_CIRCLE_DEG)
    ecl_lon = math.radians((mean_lon + 1.915 * math.sin(g_rad) + 0.020 * math.sin(2.0 * g_rad)) % _FULL_CIRCLE_DEG)
    obliq = math.radians(23.439 - 0.0000004 * n)

    dec = math.asin(math.sin(obliq) * math.sin(ecl_lon))
    ra = math.atan2(math.cos(obliq) * math.sin(ecl_lon), math.cos(ecl_lon))
    gmst = (280.46061837 + 360.98564736629 * n) % _FULL_CIRCLE_DEG
    hour_angle = math.radians((gmst + lon - math.degrees(ra)) % _FULL_CIRCLE_DEG)
    lat_rad = math.radians(lat)

    sin_alt = math.sin(lat_rad) * math.sin(dec) + math.cos(lat_rad) * math.cos(dec) * math.cos(hour_angle)
    alt = math.degrees(math.asin(max(-1.0, min(1.0, sin_alt))))
    y = -math.sin(hour_angle)
    x = math.tan(dec) * math.cos(lat_rad) - math.sin(lat_rad) * math.cos(hour_angle)
    az = (math.degrees(math.atan2(y, x)) + _FULL_CIRCLE_DEG) % _FULL_CIRCLE_DEG
    dist_au = 1.00014 - 0.01671 * math.cos(g_rad) - 0.00014 * math.cos(2.0 * g_rad)
    eq_time_min = 4.0 * ((mean_lon - math.degrees(ra) + 180.0) % _FULL_CIRCLE_DEG - 180.0)
    return {
        "jd": jd,
        "declination_deg": math.degrees(dec),
        "altitude_deg": alt,
        "azimuth_deg": az,
        "earth_sun_distance_au": dist_au,
        "eq_time_min": eq_time_min,
    }


def _twilight_times(lat: float, lon: float, day_utc: datetime, dec_deg: float, eq_time_min: float) -> Dict[str, Any]:
    lat_r = math.radians(lat)
    dec_r = math.radians(dec_deg)
    noon_min = 720.0 - 4.0 * lon - eq_time_min
    noon_dt = day_utc + timedelta(minutes=noon_min)
    events: Dict[str, Any] = {"solar_noon_utc": noon_dt.isoformat(timespec="seconds")}

    horizons = (
        ("sunrise_utc", "sunset_utc", _SOLAR_ZENITH_SUNRISE),
        ("civil_dawn_utc", "civil_dusk_utc", _SOLAR_ZENITH_CIVIL),
        ("nautical_dawn_utc", "nautical_dusk_utc", _SOLAR_ZENITH_NAUTICAL),
        ("astronomical_dawn_utc", "astronomical_dusk_utc", _SOLAR_ZENITH_ASTRO),
    )
    for rise_k, set_k, zenith in horizons:
        cos_ha = (math.cos(math.radians(zenith)) - math.sin(lat_r) * math.sin(dec_r)) / max(
            math.cos(lat_r) * math.cos(dec_r), 1e-9
        )
        if cos_ha > 1.0 or cos_ha < -1.0:
            events[rise_k] = None
            events[set_k] = None
        else:
            ha_min = 4.0 * math.degrees(math.acos(cos_ha))
            events[rise_k] = (day_utc + timedelta(minutes=noon_min - ha_min)).isoformat(timespec="seconds")
            events[set_k] = (day_utc + timedelta(minutes=noon_min + ha_min)).isoformat(timespec="seconds")
    return events


def _lunar_phase_info(jd: float) -> Dict[str, Any]:
    age_days = (jd - _NEW_MOON_REF_JD) % _SYNODIC_MONTH_DAYS
    phase_frac = age_days / _SYNODIC_MONTH_DAYS
    phase_angle_deg = phase_frac * _FULL_CIRCLE_DEG
    illum = _HALF * (1.0 - math.cos(math.radians(phase_angle_deg)))
    names = (
        "New Moon", "Waxing Crescent", "First Quarter", "Waxing Gibbous",
        "Full Moon", "Waning Gibbous", "Last Quarter", "Waning Crescent",
    )
    idx = int((phase_frac * _PHASE_STEP + _HALF) % _PHASE_STEP)
    return {
        "lunar_age_days": _clean(age_days, 2),
        "lunar_cycle_fraction": _clean(phase_frac, 4),
        "illumination_fraction": _clean(illum, 4),
        "phase_name": names[idx],
    }


def query_sun_moon_ephemeris(
    lat: float,
    lon: float,
    date_utc: Optional[str] = None,
) -> str:
    """Compute offline solar position, sunrise/sunset/twilight, and lunar phase ephemeris.

    ArcGIS Equivalent: Spatial Analyst -> Solar & Astronomical Ephemeris (zero network).
    """
    lat_f, lon_f = float(lat), float(lon)
    if not is_valid_lat_lon(lat_f, lon_f):
        return _err("lat/lon out of WGS84 bounds.")
    if date_utc:
        try:
            raw = date_utc.strip().replace("Z", "+00:00")
            dt = datetime.fromisoformat(raw)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            dt = dt.astimezone(timezone.utc)
        except ValueError as exc:
            return _err(f"Invalid date_utc '{date_utc}': {exc}")
    else:
        dt = datetime.now(tz=timezone.utc)

    day_start = datetime(dt.year, dt.month, dt.day, tzinfo=timezone.utc)
    solar = _solar_angles_for_dt(lat_f, lon_f, dt)
    twilight = _twilight_times(lat_f, lon_f, day_start, solar["declination_deg"], solar["eq_time_min"])
    lunar = _lunar_phase_info(solar["jd"])
    return json.dumps(
        {
            "operation": "query_sun_moon_ephemeris",
            "timestamp_utc": dt.isoformat(timespec="seconds"),
            "location": {"lat": lat_f, "lon": lon_f},
            "solar": {
                "altitude_deg": _clean(solar["altitude_deg"], 4),
                "azimuth_deg": _clean(solar["azimuth_deg"], 4),
                "declination_deg": _clean(solar["declination_deg"], 4),
                "earth_sun_distance_au": _clean(solar["earth_sun_distance_au"], 6),
                **twilight,
            },
            "lunar": lunar,
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# 3. Live OpenStreetMap Urban Morphology Summary
# ---------------------------------------------------------------------------


def _fetch_overpass_summary(lat: float, lon: float, radius_m: int, timeout: float) -> Dict[str, Any]:
    query = (
        f"[out:json][timeout:{int(timeout)}];\n"
        "(\n"
        f'  way["building"](around:{radius_m},{lat},{lon});\n'
        f'  way["highway"](around:{radius_m},{lat},{lon});\n'
        f'  way["leisure"="park"](around:{radius_m},{lat},{lon});\n'
        f'  way["natural"="water"](around:{radius_m},{lat},{lon});\n'
        f'  node["railway"~"tram_stop|station|subway_entrance"](around:{radius_m},{lat},{lon});\n'
        f'  node["amenity"](around:{radius_m},{lat},{lon});\n'
        ");\n"
        f"out tags {_MAX_OVERPASS_ELS};"
    )
    last_exc: Optional[Exception] = None
    for endpoint in (OVERPASS_URL, OVERPASS_FALLBACK_URL):
        try:
            resp = requests.post(
                endpoint, data={"data": query}, headers={"User-Agent": USER_AGENT}, timeout=timeout
            )
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict) and isinstance(data.get("elements"), list):
                return data
            last_exc = ValueError(f"Unexpected JSON payload from {endpoint}")
        except (requests.RequestException, ValueError) as exc:
            last_exc = exc
    raise last_exc if last_exc is not None else ValueError("Overpass request failed")


def _classify_osm_element(tags: Dict[str, Any], counts: Dict[str, int], amenities: Dict[str, int]) -> None:
    if "building" in tags:
        counts["buildings"] += 1
    if "highway" in tags:
        counts["roads_and_paths"] += 1
    if tags.get("leisure") == "park":
        counts["parks"] += 1
    if tags.get("natural") == "water":
        counts["water_features"] += 1
    if "railway" in tags:
        counts["transit_nodes"] += 1
    if "amenity" in tags:
        counts["amenities"] += 1
        am_val = str(tags["amenity"])
        amenities[am_val] = amenities.get(am_val, 0) + 1


def _parse_overpass_summary(payload: Dict[str, Any], lat: float, lon: float, radius_m: int) -> Dict[str, Any]:
    elements = payload.get("elements")
    if not isinstance(elements, list):
        raise ValueError("Unexpected Overpass response (missing 'elements' array).")
    counts = {"buildings": 0, "roads_and_paths": 0, "parks": 0, "water_features": 0, "transit_nodes": 0, "amenities": 0}
    amenities: Dict[str, int] = {}
    for el in elements:
        tags = el.get("tags") or {}
        if isinstance(tags, dict):
            _classify_osm_element(tags, counts, amenities)

    area_km2 = math.pi * (radius_m / 1000.0) ** 2
    top_amenities = sorted(amenities.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    return {
        "operation": "query_overpass_landuse_summary",
        "data_source": f"OpenStreetMap Overpass API ({OVERPASS_URL})",
        "center": {"lat": lat, "lon": lon},
        "radius_m": radius_m,
        "search_area_km2": _clean(area_km2, 4),
        "total_elements_returned": len(elements),
        "truncated_at_limit": len(elements) >= _MAX_OVERPASS_ELS,
        "counts": counts,
        "building_density_per_km2": _clean(counts["buildings"] / max(area_km2, 1e-9), 2),
        "top_amenities": [{"amenity": k, "count": v} for k, v in top_amenities],
    }


def query_overpass_landuse_summary(
    lat: float,
    lon: float,
    radius_m: int = _DEFAULT_RADIUS_M,
    timeout_seconds: float = _DEFAULT_TIMEOUT,
) -> str:
    """Summarize real OpenStreetMap urban morphology (buildings, roads, parks, water, transit, amenities).

    Data source: OpenStreetMap Overpass API (no API key).
    """
    lat_f, lon_f = float(lat), float(lon)
    if not is_valid_lat_lon(lat_f, lon_f):
        return _err("lat/lon out of WGS84 bounds.")
    rad = max(_MIN_RADIUS_M, min(_MAX_RADIUS_M, int(radius_m)))
    timeout = max(5.0, min(_MAX_TIMEOUT, float(timeout_seconds)))
    try:
        payload = _fetch_overpass_summary(lat_f, lon_f, rad, timeout)
        return json.dumps(_parse_overpass_summary(payload, lat_f, lon_f, rad), indent=2)
    except (requests.RequestException, ValueError) as exc:
        return _err(f"Overpass urban morphology request failed: {exc}")


def register_tools(registry: Any) -> None:
    """Register live ISS tracking, solar/lunar ephemeris, and OSM urban morphology tools."""
    registry.register_tool(
        name="query_iss_position_and_passes",
        description=(
            "Live International Space Station position, velocity, ground footprint polygon, "
            "and observer slant/elevation"
        ),
        parameters={
            "type": "object",
            "properties": {
                "lat": {"type": "number", "description": "Optional observer latitude (-90..90)"},
                "lon": {"type": "number", "description": "Optional observer longitude (-180..180)"},
            },
            "required": [],
        },
        handler=lambda args: query_iss_position_and_passes(
            float(args["lat"]) if args.get("lat") is not None else None,
            float(args["lon"]) if args.get("lon") is not None else None,
        ),
    )
    registry.register_tool(
        name="query_sun_moon_ephemeris",
        description="Offline exact solar altitude/azimuth, sunrise/sunset/twilight times, and lunar phase/illumination",
        parameters={
            "type": "object",
            "properties": {
                "lat": {"type": "number", "description": "Latitude (-90..90)"},
                "lon": {"type": "number", "description": "Longitude (-180..180)"},
                "date_utc": {"type": "string", "description": "Optional ISO UTC timestamp (default current UTC)"},
            },
            "required": ["lat", "lon"],
        },
        handler=lambda args: query_sun_moon_ephemeris(
            float(args.get("lat", 0.0)),
            float(args.get("lon", 0.0)),
            args.get("date_utc"),
        ),
    )
    registry.register_tool(
        name="query_overpass_landuse_summary",
        description=(
            "Live OpenStreetMap Overpass urban morphology summary (buildings, roads, parks, water, "
            "transit, amenities)"
        ),
        parameters={
            "type": "object",
            "properties": {
                "lat": {"type": "number", "description": "Center latitude (-90..90)"},
                "lon": {"type": "number", "description": "Center longitude (-180..180)"},
                "radius_m": {
                    "type": "integer",
                    "default": _DEFAULT_RADIUS_M,
                    "description": "Radius in meters (50-3000)",
                },
            },
            "required": ["lat", "lon"],
        },
        handler=lambda args: query_overpass_landuse_summary(
            float(args.get("lat", 0.0)),
            float(args.get("lon", 0.0)),
            int(args.get("radius_m", _DEFAULT_RADIUS_M)),
        ),
    )
