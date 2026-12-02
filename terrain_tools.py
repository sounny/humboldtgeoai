"""OpenArcGIS Surface & Terrain Modeling Toolbox.

Recreates ArcGIS Spatial Analyst surface algorithms using open scientific standards (NumPy):
- calculate_slope_aspect_hillshade: Horn's 1981 finite-difference algorithm for Slope (deg/percent),
  Aspect (0-360 deg, circular mean), and Hillshade (0-255).
- elevation_transect_profile: Topographic elevation profile queried from live open DEM services
  (Open-Meteo Elevation API with Open-Elevation API fallback; never fabricates synthetic terrain).
"""

from __future__ import annotations

import json
import math
from typing import List, Tuple, Union

import numpy as np
import requests

from validation import haversine_km, is_valid_lat_lon


def _circular_mean_degrees(angles_deg: np.ndarray) -> float:
    """Compute circular mean azimuth in [0, 360) degrees."""
    rads = np.radians(angles_deg)
    sin_mean = float(np.mean(np.sin(rads)))
    cos_mean = float(np.mean(np.cos(rads)))
    if abs(sin_mean) < 1e-12 and abs(cos_mean) < 1e-12:
        return -1.0
    mean_deg = math.degrees(math.atan2(sin_mean, cos_mean))
    return (mean_deg + 360.0) % 360.0


def calculate_slope_aspect_hillshade(
    elevation_grid: Union[List[List[float]], np.ndarray],
    cell_size_meters: float = 30.0,
    sun_azimuth_deg: float = 315.0,
    sun_altitude_deg: float = 45.0,
    z_factor: float = 1.0,
) -> str:
    """ArcGIS Equivalent: Spatial Analyst -> Surface -> Slope / Aspect / Hillshade.

    Implements Horn's 1981 3x3 finite-difference algorithm (the standard algorithm used in ArcGIS).
    Computes slope in degrees, slope percent rise, compass aspect (0-360 deg), and hillshade (0-255).
    """
    if not math.isfinite(cell_size_meters) or cell_size_meters <= 0:
        return json.dumps({"error": "cell_size_meters must be a positive number."})
    if not math.isfinite(z_factor) or z_factor <= 0:
        return json.dumps({"error": "z_factor must be a positive number."})

    try:
        grid = np.array(elevation_grid, dtype=float)
    except Exception as exc:
        return json.dumps({"error": f"Invalid elevation_grid: {exc}"})

    if grid.ndim != 2 or grid.shape[0] < 3 or grid.shape[1] < 3:
        return json.dumps(
            {"error": "elevation_grid must be a 2D matrix of at least 3x3 elevation values."}
        )
    if not np.all(np.isfinite(grid)):
        return json.dumps({"error": "elevation_grid contains non-finite (NaN/Inf) values."})

    grid = grid * z_factor
    rows, cols = grid.shape

    a = grid[:-2, :-2]
    b = grid[:-2, 1:-1]
    c = grid[:-2, 2:]
    d = grid[1:-1, :-2]
    f = grid[1:-1, 2:]
    g = grid[2:, :-2]
    h = grid[2:, 1:-1]
    i = grid[2:, 2:]

    dz_dx = ((c + 2.0 * f + i) - (a + 2.0 * d + g)) / (8.0 * cell_size_meters)
    dz_dy = ((g + 2.0 * h + i) - (a + 2.0 * b + c)) / (8.0 * cell_size_meters)

    slope_rad = np.arctan(np.sqrt(dz_dx**2 + dz_dy**2))
    slope_deg = np.degrees(slope_rad)
    slope_percent = np.tan(slope_rad) * 100.0

    # ArcGIS / Horn aspect convention: compass degrees clockwise from North (0-360), -1 for flat
    aspect_rad = np.arctan2(dz_dy, -dz_dx)
    aspect_deg = np.degrees(aspect_rad)
    aspect_deg = np.where(aspect_deg < 0, 90.0 - aspect_deg, 360.0 - aspect_deg + 90.0)
    aspect_deg = np.mod(aspect_deg, 360.0)
    aspect_deg = np.where(slope_deg < 0.001, -1.0, aspect_deg)

    zenith_rad = math.radians(90.0 - sun_altitude_deg)
    sun_azimuth_math = math.radians(360.0 - sun_azimuth_deg + 90.0)

    hillshade = 255.0 * (
        (math.cos(zenith_rad) * np.cos(slope_rad))
        + (math.sin(zenith_rad) * np.sin(slope_rad) * np.cos(sun_azimuth_math - aspect_rad))
    )
    hillshade = np.clip(hillshade, 0.0, 255.0)

    valid_aspects = aspect_deg[aspect_deg >= 0]
    mean_aspect = round(_circular_mean_degrees(valid_aspects), 2) if valid_aspects.size > 0 else -1.0

    return json.dumps(
        {
            "operation": "slope_aspect_hillshade",
            "algorithm": "Horn 1981 (ArcGIS standard)",
            "grid_shape": [rows, cols],
            "cell_size_meters": cell_size_meters,
            "z_factor": z_factor,
            "sun_azimuth_degrees": sun_azimuth_deg,
            "sun_altitude_degrees": sun_altitude_deg,
            "slope_degrees": {
                "mean": round(float(np.mean(slope_deg)), 2),
                "max": round(float(np.max(slope_deg)), 2),
                "min": round(float(np.min(slope_deg)), 2),
                "std": round(float(np.std(slope_deg)), 2),
            },
            "slope_percent": {
                "mean": round(float(np.mean(slope_percent)), 2),
                "max": round(float(np.max(slope_percent)), 2),
            },
            "aspect_summary": {
                "circular_mean_azimuth": mean_aspect,
                "flat_cell_count": int(np.sum(aspect_deg == -1.0)),
            },
            "hillshade": {
                "mean_illumination": round(float(np.mean(hillshade)), 1),
                "min_illumination": round(float(np.min(hillshade)), 1),
                "max_illumination": round(float(np.max(hillshade)), 1),
            },
            "inner_matrix_samples": {
                "slope_degrees_center_3x3": slope_deg[:3, :3].round(2).tolist(),
                "aspect_degrees_center_3x3": aspect_deg[:3, :3].round(2).tolist(),
                "hillshade_center_3x3": hillshade[:3, :3].round(1).tolist(),
            },
        },
        indent=2,
    )


def elevation_transect_profile(
    coordinates: List[Tuple[float, float]],
    timeout_seconds: float = 8.0,
) -> str:
    """ArcGIS Equivalent: 3D Analyst -> Functional Surface -> Interpolate Shape / Elevation Profile.

    Queries live open public DEM elevation services (Open-Meteo Elevation API primary,
    Open-Elevation API secondary) across (latitude, longitude) waypoints.
    Returns an explicit JSON error if live DEM services are unreachable (never synthetic data).
    """
    if not isinstance(coordinates, (list, tuple)) or len(coordinates) < 2:
        return json.dumps({"error": "At least 2 [lat, lon] coordinate waypoints are required."})

    validated_coords: List[Tuple[float, float]] = []
    for idx, pt in enumerate(coordinates):
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            return json.dumps({"error": f"Waypoint at index {idx} must be [latitude, longitude]."})
        lat, lon = float(pt[0]), float(pt[1])
        if not is_valid_lat_lon(lat, lon):
            return json.dumps({"error": f"Waypoint at index {idx} ({lat}, {lon}) out of WGS84 bounds."})
        validated_coords.append((lat, lon))

    elevations: List[float] = []
    source_used = None
    attempt_errors: List[str] = []

    # 1. Primary: Open-Meteo Elevation API (Copernicus DEM GLO-90, reliable & free)
    try:
        lats_csv = ",".join(f"{lat:.6f}" for lat, _ in validated_coords)
        lons_csv = ",".join(f"{lon:.6f}" for _, lon in validated_coords)
        resp = requests.get(
            "https://api.open-meteo.com/v1/elevation",
            params={"latitude": lats_csv, "longitude": lons_csv},
            headers={"User-Agent": "Humboldt-GeoAI/2.7"},
            timeout=timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
        raw_elevs = data.get("elevation")
        if isinstance(raw_elevs, list) and len(raw_elevs) == len(validated_coords):
            elevations = [float(v) for v in raw_elevs]
            source_used = "Open-Meteo Elevation API (Copernicus DEM 90m)"
    except Exception as exc:
        attempt_errors.append(f"Open-Meteo Elevation API failed: {exc}")

    # 2. Secondary: Open-Elevation API (SRTM)
    if len(elevations) != len(validated_coords):
        try:
            locations_payload = [{"latitude": lat, "longitude": lon} for lat, lon in validated_coords]
            resp = requests.post(
                "https://api.open-elevation.com/api/v1/lookup",
                json={"locations": locations_payload},
                headers={"User-Agent": "Humboldt-GeoAI/2.7"},
                timeout=timeout_seconds,
            )
            resp.raise_for_status()
            res_json = resp.json()
            results = res_json.get("results", [])
            if len(results) == len(validated_coords):
                elevations = [float(r["elevation"]) for r in results]
                source_used = "Open-Elevation API (SRTM)"
        except Exception as exc:
            attempt_errors.append(f"Open-Elevation API failed: {exc}")

    if len(elevations) != len(validated_coords):
        return json.dumps(
            {
                "error": "Unable to retrieve real elevation data from public DEM APIs.",
                "details": attempt_errors,
            },
            indent=2,
        )

    profile_points = []
    cumulative_dist_km = 0.0
    elev_gain = 0.0
    elev_loss = 0.0

    for idx, ((lat, lon), elev) in enumerate(zip(validated_coords, elevations)):
        if idx > 0:
            prev_lat, prev_lon = validated_coords[idx - 1]
            cumulative_dist_km += haversine_km(prev_lat, prev_lon, lat, lon)
            diff = elev - elevations[idx - 1]
            if diff > 0:
                elev_gain += diff
            else:
                elev_loss += abs(diff)

        profile_points.append(
            {
                "point_index": idx,
                "latitude": lat,
                "longitude": lon,
                "elevation_meters": round(elev, 1),
                "cumulative_distance_km": round(cumulative_dist_km, 3),
            }
        )

    max_elev = max(elevations)
    min_elev = min(elevations)
    relief = max_elev - min_elev
    total_dist_m = cumulative_dist_km * 1000.0

    return json.dumps(
        {
            "operation": "elevation_transect_profile",
            "elevation_source": source_used,
            "waypoint_count": len(validated_coords),
            "total_distance_km": round(cumulative_dist_km, 3),
            "min_elevation_meters": round(min_elev, 1),
            "max_elevation_meters": round(max_elev, 1),
            "total_relief_meters": round(relief, 1),
            "total_elevation_gain_meters": round(elev_gain, 1),
            "total_elevation_loss_meters": round(elev_loss, 1),
            "average_grade_percent": round((relief / total_dist_m * 100.0), 2)
            if total_dist_m > 0
            else 0.0,
            "profile": profile_points,
        },
        indent=2,
    )
