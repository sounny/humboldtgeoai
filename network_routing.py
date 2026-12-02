"""OpenArcGIS Network Analyst & Catchment Toolbox.

Recreates ArcGIS Network Analyst routing and catchment calculations using open standards
(OSRM Public Routing API, Shapely, PyProj) with zero paid API keys:
- calculate_route: Shortest/fastest road/path routing (driving, walking, cycling) via live OSRM.
- generate_isochrone: Multi-ring travel-time catchment estimates using projected UTM buffers.
"""

from __future__ import annotations

import json
import math
from typing import List, Optional

import requests

from validation import is_valid_lat_lon
from vector_tools import buffer_geometry


def calculate_route(
    start_lat: float,
    start_lon: float,
    end_lat: float,
    end_lon: float,
    profile: str = "driving",
    timeout_seconds: float = 10.0,
) -> str:
    """ArcGIS Equivalent: Network Analyst -> Find Routes.

    Calculates optimal route path, distance (km/miles), duration (minutes), and step-by-step
    maneuvers using the live public OSRM routing engine. Returns an explicit JSON error if
    OSRM is unreachable or cannot find a route (never fabricates a synthetic route).
    """
    if not (is_valid_lat_lon(start_lat, start_lon) and is_valid_lat_lon(end_lat, end_lon)):
        return json.dumps(
            {"error": "Start or end coordinates out of WGS84 bounds (-90<=lat<=90, -180<=lon<=180)."}
        )

    valid_profiles = {"driving": "driving", "walking": "foot", "cycling": "bike"}
    prof_key = profile.lower()
    if prof_key not in valid_profiles:
        return json.dumps(
            {"error": f"Unsupported routing profile '{profile}'. Use driving, walking, or cycling."}
        )
    osrm_profile = valid_profiles[prof_key]

    url = (
        f"https://router.project-osrm.org/route/v1/{osrm_profile}/"
        f"{start_lon},{start_lat};{end_lon},{end_lat}"
        "?overview=full&geometries=geojson&steps=true"
    )

    try:
        resp = requests.get(
            url,
            headers={"User-Agent": "Humboldt-GeoAI/2.7"},
            timeout=timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        return json.dumps(
            {
                "error": f"OSRM routing service request failed: {exc}",
                "profile": prof_key,
            },
            indent=2,
        )

    routes = data.get("routes", [])
    if not routes:
        return json.dumps(
            {
                "error": f"OSRM returned no route between ({start_lat}, {start_lon}) and ({end_lat}, {end_lon}).",
                "osrm_code": data.get("code"),
                "osrm_message": data.get("message"),
            },
            indent=2,
        )

    r0 = routes[0]
    distance_m = float(r0.get("distance", 0.0))
    duration_s = float(r0.get("duration", 0.0))
    route_geojson = r0.get("geometry")
    if not route_geojson or route_geojson.get("type") != "LineString":
        return json.dumps({"error": "OSRM response did not include a valid LineString route geometry."})

    steps = []
    for leg in r0.get("legs", []):
        for s in leg.get("steps", []):
            maneuver = s.get("maneuver", {})
            steps.append(
                {
                    "instruction": s.get("name") or maneuver.get("type", "continue"),
                    "type": maneuver.get("type"),
                    "modifier": maneuver.get("modifier"),
                    "distance_m": round(float(s.get("distance", 0.0)), 1),
                    "duration_s": round(float(s.get("duration", 0.0)), 1),
                }
            )

    feature = {
        "type": "Feature",
        "geometry": route_geojson,
        "properties": {
            "operation": "network_route",
            "routing_engine": "OSRM (OpenStreetMap road network)",
            "profile": prof_key,
            "distance_km": round(distance_m / 1000.0, 3),
            "distance_miles": round(distance_m * 0.000621371192, 3),
            "duration_minutes": round(duration_s / 60.0, 1),
            "start_point": [start_lon, start_lat],
            "end_point": [end_lon, end_lat],
            "step_count": len(steps),
            "turn_by_turn": steps[:20],
        },
    }

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": [feature],
            "properties": feature["properties"],
        },
        indent=2,
    )


def generate_isochrone(
    lat: float,
    lon: float,
    intervals_minutes: Optional[List[int]] = None,
    profile: str = "walking",
) -> str:
    """ArcGIS Equivalent: Network Analyst -> Generate Service Areas (Circular Catchment Estimate).

    Generates concentric travel-time catchment polygons around (lat, lon) using projected
    UTM metric buffers scaled by modal speed and a street-network circuity factor (0.72).
    """
    if not is_valid_lat_lon(lat, lon):
        return json.dumps(
            {"error": "Origin coordinates out of WGS84 bounds (-90<=lat<=90, -180<=lon<=180)."}
        )

    speeds_kmh = {"driving": 40.0, "walking": 4.5, "cycling": 14.0}
    prof_key = profile.lower()
    if prof_key not in speeds_kmh:
        return json.dumps(
            {"error": f"Unsupported profile '{profile}'. Use walking, cycling, or driving."}
        )

    if not intervals_minutes:
        intervals_minutes = [5, 10, 15]

    cleaned_intervals = sorted({int(m) for m in intervals_minutes if int(m) > 0}, reverse=True)
    if not cleaned_intervals:
        return json.dumps({"error": "intervals_minutes must contain at least one positive integer."})

    speed_kmh = speeds_kmh[prof_key]
    circuity_factor = 0.72

    center_point = {
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [lon, lat]},
        "properties": {},
    }

    isochrone_features = []
    for minutes in cleaned_intervals:
        hours = minutes / 60.0
        distance_meters = (speed_kmh * 1000.0 * hours) * circuity_factor

        buf_res = json.loads(buffer_geometry(center_point, distance_meters, quad_segs=24))
        feats = buf_res.get("features", [])
        if feats:
            geom = feats[0].get("geometry")
            area_km2 = round((math.pi * (distance_meters / 1000.0) ** 2), 2)
            isochrone_features.append(
                {
                    "type": "Feature",
                    "geometry": geom,
                    "properties": {
                        "interval_minutes": minutes,
                        "profile": prof_key,
                        "assumed_speed_kmh": speed_kmh,
                        "circuity_factor": circuity_factor,
                        "effective_radius_meters": round(distance_meters, 1),
                        "coverage_area_sq_km": area_km2,
                        "center": [lon, lat],
                    },
                }
            )

    isochrone_features.append(
        {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "properties": {"feature_type": "Origin Facility", "lat": lat, "lon": lon},
        }
    )

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": isochrone_features,
            "properties": {
                "operation": "generate_isochrones",
                "method": "projected_circular_catchment_estimate",
                "profile": prof_key,
                "assumed_speed_kmh": speed_kmh,
                "circuity_factor": circuity_factor,
                "intervals_minutes": cleaned_intervals,
                "facility_location": [lon, lat],
            },
        },
        indent=2,
    )
