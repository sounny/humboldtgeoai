"""OpenArcGIS Open Data Harvesting & Environmental Grid Toolbox.

Harvests real-world open geospatial data without paid API keys:
- query_osm_features: Live Overpass API query for OpenStreetMap features.
- query_climate_weather_grid: Live Open-Meteo spatial climate & weather time-series.
- query_air_quality: Live Open-Meteo Copernicus CAMS European/US AQI, PM2.5/PM10, NO2, O3, dust, UV.
- query_watershed_flood_discharge: Live Open-Meteo GloFAS watershed river discharge (m^3/s).

Never fabricates synthetic POIs, air quality, flood, or climate records on network failure.
"""

from __future__ import annotations

import json
import re
from typing import List, Optional

import requests
from shapely.geometry import Point, mapping

from humboldt_geoai.validation import is_valid_lat_lon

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


def _eaqi_category(eaqi: Optional[float]) -> Optional[str]:
    if eaqi is None:
        return None
    if eaqi <= 20:
        return "Good"
    if eaqi <= 40:
        return "Fair"
    if eaqi <= 60:
        return "Moderate"
    if eaqi <= 80:
        return "Poor"
    if eaqi <= 100:
        return "Very Poor"
    return "Extremely Poor"


def query_air_quality(
    lat: float,
    lon: float,
    forecast_days: int = 3,
    timeout_seconds: float = 10.0,
) -> str:
    """Query live Open-Meteo Copernicus CAMS air quality (PM2.5, PM10, NO2, O3, SO2, CO, dust, UV, AQI).

    Evaluates WHO 24-hour guideline thresholds and summarizes hourly forecast peaks.
    Never returns synthetic air quality values on failure.
    """
    if not is_valid_lat_lon(lat, lon):
        return json.dumps({"error": "lat/lon coordinates out of WGS84 bounds."})

    fdays = max(1, min(5, int(forecast_days)))
    url = "https://air-quality-api.open-meteo.com/v1/air-quality"
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": (
            "pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone,dust,uv_index,european_aqi,us_aqi"
        ),
        "hourly": "pm2_5,pm10,nitrogen_dioxide,ozone,european_aqi,us_aqi",
        "forecast_days": fdays,
        "timezone": "auto",
    }

    try:
        resp = requests.get(
            url,
            params=params,
            headers={"User-Agent": "Humboldt-GeoAI/0.5"},
            timeout=timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        return json.dumps(
            {"error": f"Open-Meteo Air Quality API request failed: {exc}", "endpoint": url},
            indent=2,
        )

    current = data.get("current")
    if not isinstance(current, dict) or "time" not in current:
        return json.dumps({"error": "Open-Meteo Air Quality response missing 'current' payload."})

    pm25 = current.get("pm2_5")
    pm10 = current.get("pm10")
    no2 = current.get("nitrogen_dioxide")
    eaqi = current.get("european_aqi")

    hourly = data.get("hourly") or {}
    h_times = hourly.get("time") or []
    h_pm25 = hourly.get("pm2_5") or []
    h_eaqi = hourly.get("european_aqi") or []

    who_exceedances = []
    if isinstance(pm25, (int, float)) and pm25 > 15.0:
        who_exceedances.append(f"PM2.5 ({pm25} > 15 ug/m3 WHO 24h guideline)")
    if isinstance(pm10, (int, float)) and pm10 > 45.0:
        who_exceedances.append(f"PM10 ({pm10} > 45 ug/m3 WHO 24h guideline)")
    if isinstance(no2, (int, float)) and no2 > 25.0:
        who_exceedances.append(f"NO2 ({no2} > 25 ug/m3 WHO 24h guideline)")

    return json.dumps(
        {
            "operation": "query_air_quality",
            "data_source": "Open-Meteo Air Quality API (Copernicus CAMS)",
            "location": {"latitude": lat, "longitude": lon, "timezone": data.get("timezone")},
            "current": current,
            "current_units": data.get("current_units"),
            "european_aqi_category": _eaqi_category(float(eaqi) if isinstance(eaqi, (int, float)) else None),
            "who_24h_exceedances": who_exceedances,
            "forecast_summary": {
                "forecast_days": fdays,
                "hourly_steps": len(h_times),
                "peak_european_aqi": _safe_max(h_eaqi),
                "peak_pm2_5": _safe_max(h_pm25),
                "mean_pm2_5": _safe_mean(h_pm25),
            },
        },
        indent=2,
    )


def query_watershed_flood_discharge(
    lat: float,
    lon: float,
    past_days: int = 7,
    forecast_days: int = 7,
    timeout_seconds: float = 10.0,
) -> str:
    """Query live Open-Meteo GloFAS hydrological river discharge (m3/s) for a watershed point.

    Returns daily observed/reanalysis & ensemble forecast river discharge statistics.
    Never returns synthetic hydrology records on failure.
    """
    if not is_valid_lat_lon(lat, lon):
        return json.dumps({"error": "lat/lon coordinates out of WGS84 bounds."})

    p_days = max(0, min(92, int(past_days)))
    f_days = max(1, min(210, int(forecast_days)))
    url = "https://flood-api.open-meteo.com/v1/flood"
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": "river_discharge,river_discharge_mean,river_discharge_median,river_discharge_max,river_discharge_min",
        "past_days": p_days,
        "forecast_days": f_days,
    }

    try:
        resp = requests.get(
            url,
            params=params,
            headers={"User-Agent": "Humboldt-GeoAI/0.5"},
            timeout=timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        return json.dumps(
            {"error": f"Open-Meteo Flood API request failed: {exc}", "endpoint": url},
            indent=2,
        )

    daily = data.get("daily")
    if not isinstance(daily, dict) or not daily.get("time"):
        return json.dumps(
            {
                "error": "Open-Meteo Flood response did not contain daily discharge records.",
                "api_reason": data.get("reason"),
            },
            indent=2,
        )

    times = daily.get("time", [])
    q_det = daily.get("river_discharge", [])
    q_mean = daily.get("river_discharge_mean", [])
    q_med = daily.get("river_discharge_median", [])
    q_max = daily.get("river_discharge_max", [])
    q_min = daily.get("river_discharge_min", [])

    records = []
    valid_q = []
    peak_val = None
    peak_date = None
    for i, dt in enumerate(times):
        val = q_det[i] if i < len(q_det) else None
        if isinstance(val, (int, float)):
            valid_q.append((float(val), dt))
            if peak_val is None or float(val) > peak_val:
                peak_val = float(val)
                peak_date = dt
        records.append(
            {
                "date": dt,
                "river_discharge_m3s": val,
                "ensemble_mean_m3s": q_mean[i] if i < len(q_mean) else None,
                "ensemble_median_m3s": q_med[i] if i < len(q_med) else None,
                "ensemble_max_m3s": q_max[i] if i < len(q_max) else None,
                "ensemble_min_m3s": q_min[i] if i < len(q_min) else None,
            }
        )

    med_vals = [float(v) for v in q_med if isinstance(v, (int, float)) and v > 0]
    med_baseline = (sum(med_vals) / len(med_vals)) if med_vals else None
    peak_ratio = (
        round(peak_val / med_baseline, 3)
        if (peak_val is not None and med_baseline and med_baseline > 0)
        else None
    )

    return json.dumps(
        {
            "operation": "query_watershed_flood_discharge",
            "data_source": "Open-Meteo Flood API (Copernicus GloFAS v4)",
            "location": {
                "requested_latitude": lat,
                "requested_longitude": lon,
                "grid_latitude": data.get("latitude"),
                "grid_longitude": data.get("longitude"),
                "elevation_m": data.get("elevation"),
            },
            "units": "m3/s",
            "period_days": len(times),
            "summary": {
                "latest_discharge_m3s": valid_q[-1][0] if valid_q else None,
                "peak_discharge_m3s": round(peak_val, 3) if peak_val is not None else None,
                "peak_date": peak_date,
                "mean_discharge_m3s": _safe_mean(q_det),
                "min_discharge_m3s": round(min(v for v, _ in valid_q), 3) if valid_q else None,
                "ensemble_max_m3s": _safe_max(q_max),
                "peak_to_median_ratio": peak_ratio,
            },
            "daily_records": records,
        },
        indent=2,
    )
