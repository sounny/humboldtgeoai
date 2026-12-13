"""Live Natural Hazard Feeds Toolbox.

Queries authoritative open hazard catalogs with zero API keys:
- query_earthquakes: USGS FDSN Event Web Service (ComCat) earthquake catalog.
- query_natural_events: NASA EONET v3 natural events (wildfires, storms, volcanoes, floods, ice, etc.).

Returns GeoJSON FeatureCollections (stored as @layers in harness mode) or explicit
JSON errors on network/API failure. Never fabricates events.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import List, Optional

import requests

from humboldt_geoai.validation import is_valid_lat_lon

USER_AGENT = "Humboldt-GeoAI/0.4 (https://github.com/sounny/humboldtgeoai)"

EONET_CATEGORIES = {
    "drought",
    "dustHaze",
    "earthquakes",
    "floods",
    "landslides",
    "manmade",
    "seaLakeIce",
    "severeStorms",
    "snow",
    "tempExtremes",
    "volcanoes",
    "waterColor",
    "wildfires",
}


def _validate_bbox(bbox: List[float]) -> Optional[str]:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return "bbox must be [min_lon, min_lat, max_lon, max_lat]."
    min_lon, min_lat, max_lon, max_lat = map(float, bbox)
    if not (is_valid_lat_lon(min_lat, min_lon) and is_valid_lat_lon(max_lat, max_lon)):
        return "bbox coordinates out of WGS84 bounds."
    if min_lon >= max_lon or min_lat >= max_lat:
        return "bbox must satisfy min_lon < max_lon and min_lat < max_lat."
    return None


def query_earthquakes(
    min_magnitude: float = 4.5,
    days: int = 7,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    radius_km: Optional[float] = None,
    bbox: Optional[List[float]] = None,
    limit: int = 100,
    timeout_seconds: float = 15.0,
) -> str:
    """ArcGIS Equivalent: Living Atlas -> USGS Recent Earthquakes.

    Queries the live USGS ComCat FDSN event service for earthquakes over the trailing
    `days` window, optionally filtered by radius around (lat, lon) or a bbox.
    """
    days = max(1, min(365, int(days)))
    limit = max(1, min(2000, int(limit)))
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)

    params: dict = {
        "format": "geojson",
        "starttime": start.strftime("%Y-%m-%dT%H:%M:%S"),
        "endtime": end.strftime("%Y-%m-%dT%H:%M:%S"),
        "minmagnitude": float(min_magnitude),
        "orderby": "time",
        "limit": limit,
    }

    if bbox is not None:
        err = _validate_bbox(bbox)
        if err:
            return json.dumps({"error": err})
        min_lon, min_lat, max_lon, max_lat = map(float, bbox)
        params.update(
            {"minlongitude": min_lon, "minlatitude": min_lat, "maxlongitude": max_lon, "maxlatitude": max_lat}
        )
    elif lat is not None and lon is not None:
        if not is_valid_lat_lon(float(lat), float(lon)):
            return json.dumps({"error": "lat/lon out of WGS84 bounds."})
        r_km = float(radius_km) if radius_km else 500.0
        if not (0 < r_km <= 20001.6):
            return json.dumps({"error": "radius_km must be between 0 and 20001.6."})
        params.update({"latitude": float(lat), "longitude": float(lon), "maxradiuskm": r_km})

    url = "https://earthquake.usgs.gov/fdsnws/event/1/query"
    try:
        resp = requests.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=timeout_seconds)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        return json.dumps({"error": f"USGS earthquake service request failed: {exc}"}, indent=2)

    features = []
    for f in data.get("features", []):
        p = f.get("properties") or {}
        geom = f.get("geometry") or {}
        coords = geom.get("coordinates") or []
        if len(coords) < 2:
            continue
        t_ms = p.get("time")
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [coords[0], coords[1]]},
                "properties": {
                    "usgs_id": f.get("id"),
                    "magnitude": p.get("mag"),
                    "magnitude_type": p.get("magType"),
                    "place": p.get("place"),
                    "time_utc": datetime.fromtimestamp(t_ms / 1000, tz=timezone.utc).isoformat(timespec="seconds")
                    if isinstance(t_ms, (int, float))
                    else None,
                    "depth_km": coords[2] if len(coords) > 2 else None,
                    "tsunami_flag": p.get("tsunami"),
                    "pager_alert": p.get("alert"),
                    "significance": p.get("sig"),
                    "event_type": p.get("type"),
                    "url": p.get("url"),
                },
            }
        )

    mags = [f["properties"]["magnitude"] for f in features if isinstance(f["properties"]["magnitude"], (int, float))]
    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": features,
            "properties": {
                "operation": "query_earthquakes",
                "data_source": "USGS ComCat FDSN Event Service",
                "window_utc": f"{params['starttime']}Z/{params['endtime']}Z",
                "min_magnitude": float(min_magnitude),
                "event_count": len(features),
                "max_magnitude": max(mags) if mags else None,
            },
        },
        indent=2,
    )


def query_natural_events(
    category: Optional[str] = None,
    days: int = 30,
    status: str = "open",
    bbox: Optional[List[float]] = None,
    limit: int = 100,
    timeout_seconds: float = 20.0,
) -> str:
    """ArcGIS Equivalent: Living Atlas -> Active Natural Hazards.

    Queries NASA's live Earth Observatory Natural Event Tracker (EONET v3) for curated
    natural events (wildfires, severeStorms, volcanoes, floods, seaLakeIce, etc.).
    """
    if category and category not in EONET_CATEGORIES:
        return json.dumps(
            {"error": f"Unsupported category '{category}'. Use one of: {', '.join(sorted(EONET_CATEGORIES))}."}
        )
    status_key = (status or "open").lower()
    if status_key not in ("open", "closed", "all"):
        return json.dumps({"error": "status must be 'open', 'closed', or 'all'."})

    params: dict = {
        "status": status_key,
        "days": max(1, min(3650, int(days))),
        "limit": max(1, min(1000, int(limit))),
    }
    if category:
        params["category"] = category
    if bbox is not None:
        err = _validate_bbox(bbox)
        if err:
            return json.dumps({"error": err})
        min_lon, min_lat, max_lon, max_lat = map(float, bbox)
        # EONET bbox order: min_lon, max_lat, max_lon, min_lat
        params["bbox"] = f"{min_lon},{max_lat},{max_lon},{min_lat}"

    url = "https://eonet.gsfc.nasa.gov/api/v3/events/geojson"
    try:
        resp = requests.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=timeout_seconds)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        return json.dumps({"error": f"NASA EONET request failed: {exc}"}, indent=2)

    features = []
    category_counts: dict = {}
    for f in data.get("features", []):
        geom = f.get("geometry")
        if not isinstance(geom, dict) or not geom.get("coordinates"):
            continue
        p = f.get("properties") or {}
        cats = [c.get("title") for c in (p.get("categories") or []) if isinstance(c, dict)]
        for c in cats:
            category_counts[c] = category_counts.get(c, 0) + 1
        sources = [s.get("url") for s in (p.get("sources") or []) if isinstance(s, dict) and s.get("url")]
        features.append(
            {
                "type": "Feature",
                "geometry": geom,
                "properties": {
                    "eonet_id": p.get("id"),
                    "title": p.get("title"),
                    "categories": ", ".join(c for c in cats if c),
                    "observation_date": p.get("date"),
                    "closed": p.get("closed"),
                    "magnitude_value": p.get("magnitudeValue"),
                    "magnitude_unit": p.get("magnitudeUnit"),
                    "source_url": sources[0] if sources else None,
                },
            }
        )

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": features,
            "properties": {
                "operation": "query_natural_events",
                "data_source": "NASA EONET v3",
                "status": status_key,
                "days": params["days"],
                "category_filter": category,
                "feature_count": len(features),
                "category_counts": category_counts,
            },
        },
        indent=2,
    )
