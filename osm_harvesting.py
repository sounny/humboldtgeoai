"""OpenArcGIS Open Data Harvesting & Environmental Grid Toolbox.

Harvests real-world open geospatial data without paid API keys:
- query_osm_features: Live Overpass API query for OpenStreetMap features.
- query_climate_weather_grid: Live Open-Meteo spatial climate & weather time-series.

Never fabricates synthetic POIs or fake climate records on network failure.
"""

from __future__ import annotations

import json
import re
from typing import List, Optional

import requests
from shapely.geometry import Point, mapping

from validation import is_valid_lat_lon

_SAFE_OSM_TOKEN = re.compile(r"^[A-Za-z0-9_:\- ]+$")


def _safe_mean(values: list) -> Optional[float]:
    nums = [float(v) for v in values if v is not None]
    return round(sum(nums) / len(nums), 1) if nums else None


def _safe_sum(values: list) -> float:
    nums = [float(v) for v in values if v is not None]
    return round(sum(nums), 1) if nums else 0.0


def _safe_max(values: list) -> Optional[float]:
    nums = [float(v) for v in values if v is not None]
    return round(max(nums), 1) if nums else None


def query_osm_features(
    amenity_or_tag: str = "hospital",
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    radius_meters: float = 3000.0,
    bbox: Optional[List[float]] = None,
    limit: int = 50,
    timeout_seconds: float = 15.0,
) -> str:
    """ArcGIS Equivalent: ArcGIS Living Atlas / Query Feature Service.

    Queries live OpenStreetMap Overpass API for real-world infrastructure and features
    (e.g., 'hospital', 'school', 'pharmacy', 'leisure=park', 'highway=bus_stop')
    within a radius around (lat, lon) or a bounding box [min_lon, min_lat, max_lon, max_lat].
    """
    if bbox is not None:
        if len(bbox) != 4:
            return json.dumps({"error": "bbox must be [min_lon, min_lat, max_lon, max_lat]."})
        min_lon, min_lat, max_lon, max_lat = map(float, bbox)
        if not (is_valid_lat_lon(min_lat, min_lon) and is_valid_lat_lon(max_lat, max_lon)):
            return json.dumps({"error": "bbox coordinates out of WGS84 bounds."})
        spatial_filter = f"({min_lat},{min_lon},{max_lat},{max_lon})"
    elif lat is not None and lon is not None:
        if not is_valid_lat_lon(float(lat), float(lon)):
            return json.dumps({"error": "lat/lon coordinates out of WGS84 bounds."})
        if radius_meters <= 0:
            return json.dumps({"error": "radius_meters must be positive."})
        spatial_filter = f"(around:{int(radius_meters)},{float(lat)},{float(lon)})"
    else:
        return json.dumps({"error": "Either (lat, lon) or bbox must be provided."})

    raw_tag = (amenity_or_tag or "").strip()
    if not raw_tag:
        return json.dumps({"error": "amenity_or_tag must be non-empty."})

    if "=" in raw_tag:
        k, v = (part.strip() for part in raw_tag.split("=", 1))
    else:
        k, v = "amenity", raw_tag

    if not (_SAFE_OSM_TOKEN.match(k) and _SAFE_OSM_TOKEN.match(v)):
        return json.dumps(
            {"error": f"Invalid characters in OSM tag filter '{amenity_or_tag}'."}
        )

    limit = max(1, min(500, int(limit)))
    tag_filter = f'["{k}"="{v}"]'

    overpass_ql = f"""
    [out:json][timeout:15];
    (
      node{tag_filter}{spatial_filter};
      way{tag_filter}{spatial_filter};
    );
    out center {limit};
    """

    overpass_endpoints = [
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
    ]

    elements = []
    endpoint_used = None
    attempt_errors = []

    for endpoint in overpass_endpoints:
        try:
            resp = requests.post(
                endpoint,
                data={"data": overpass_ql},
                headers={"User-Agent": "Humboldt-GeoAI/2.7"},
                timeout=timeout_seconds,
            )
            resp.raise_for_status()
            data = resp.json()
            elements = data.get("elements", [])
            endpoint_used = endpoint
            break
        except Exception as exc:
            attempt_errors.append(f"{endpoint}: {exc}")

    if endpoint_used is None:
        return json.dumps(
            {
                "error": "All OpenStreetMap Overpass API endpoints failed.",
                "details": attempt_errors,
            },
            indent=2,
        )

    features = []
    for el in elements:
        el_lat = el.get("lat") if el.get("lat") is not None else (el.get("center") or {}).get("lat")
        el_lon = el.get("lon") if el.get("lon") is not None else (el.get("center") or {}).get("lon")
        if el_lat is None or el_lon is None:
            continue

        props = dict(el.get("tags") or {})
        props["osm_id"] = el.get("id")
        props["osm_type"] = el.get("type")

        features.append(
            {
                "type": "Feature",
                "geometry": mapping(Point(float(el_lon), float(el_lat))),
                "properties": props,
            }
        )

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": features,
            "properties": {
                "operation": "query_osm_features",
                "data_source": endpoint_used,
                "amenity_or_tag": f"{k}={v}",
                "feature_count": len(features),
                "search_radius_meters": radius_meters if bbox is None else None,
            },
        },
        indent=2,
    )


def query_climate_weather_grid(
    lat: float,
    lon: float,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    forecast_days: int = 7,
    timeout_seconds: float = 10.0,
) -> str:
    """ArcGIS Equivalent: Spatial Analyst / Multidimensional Climate Analysis.

    Queries live Open-Meteo spatial weather & climate grids (temperature, precipitation,
    wind, solar radiation) with zero API keys required. Returns a clear JSON error on
    network/API failure (never returns fabricated weather records).
    """
    if not is_valid_lat_lon(lat, lon):
        return json.dumps({"error": "lat/lon coordinates out of WGS84 bounds."})

    params: dict = {
        "latitude": lat,
        "longitude": lon,
        "daily": [
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum",
            "windspeed_10m_max",
            "shortwave_radiation_sum",
        ],
        "timezone": "auto",
    }

    if start_date and end_date:
        url = "https://archive-api.open-meteo.com/v1/archive"
        params["start_date"] = start_date
        params["end_date"] = end_date
        mode = "historical_archive"
    else:
        url = "https://api.open-meteo.com/v1/forecast"
        params["forecast_days"] = max(1, min(16, int(forecast_days)))
        mode = "forecast"

    try:
        resp = requests.get(
            url,
            params=params,
            headers={"User-Agent": "Humboldt-GeoAI/2.7"},
            timeout=timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        return json.dumps(
            {
                "error": f"Open-Meteo API request failed: {exc}",
                "endpoint": url,
            },
            indent=2,
        )

    daily_dict = data.get("daily")
    if not isinstance(daily_dict, dict) or not daily_dict.get("time"):
        return json.dumps(
            {
                "error": "Open-Meteo response did not contain daily weather records.",
                "api_reason": data.get("reason"),
            },
            indent=2,
        )

    times = daily_dict.get("time", [])
    t_max = daily_dict.get("temperature_2m_max", [])
    t_min = daily_dict.get("temperature_2m_min", [])
    precip = daily_dict.get("precipitation_sum", [])
    wind = daily_dict.get("windspeed_10m_max", [])
    solar = daily_dict.get("shortwave_radiation_sum", [])

    summary = {
        "location": {"latitude": lat, "longitude": lon},
        "timezone": data.get("timezone"),
        "mode": mode,
        "period_days": len(times),
        "mean_high_celsius": _safe_mean(t_max),
        "mean_low_celsius": _safe_mean(t_min),
        "total_precipitation_mm": _safe_sum(precip),
        "max_wind_speed_kmh": _safe_max(wind),
        "daily_records": [
            {
                "date": times[i],
                "temp_max_c": t_max[i] if i < len(t_max) else None,
                "temp_min_c": t_min[i] if i < len(t_min) else None,
                "precip_mm": precip[i] if i < len(precip) else None,
                "wind_max_kmh": wind[i] if i < len(wind) else None,
                "shortwave_radiation_mj_m2": solar[i] if i < len(solar) else None,
            }
            for i in range(len(times))
        ],
    }

    return json.dumps(
        {
            "operation": "query_climate_weather_grid",
            "data_source": "Open-Meteo (open public grid)",
            "summary": summary,
        },
        indent=2,
    )
