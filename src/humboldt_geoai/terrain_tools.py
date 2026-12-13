"""OpenArcGIS Surface & Terrain Modeling Toolbox.

Recreates ArcGIS Spatial Analyst surface algorithms using open scientific standards (NumPy):
- calculate_slope_aspect_hillshade: Horn's 1981 finite-difference algorithm for Slope (deg/percent),
  Aspect (0-360 deg, circular mean), and Hillshade (0-255).
- elevation_transect_profile: Topographic elevation profile queried from live open DEM services
  (Open-Meteo Elevation API with Open-Elevation API fallback; never fabricates synthetic terrain).
- fetch_elevation_grid: Fetch a real Copernicus DEM grid matrix for a bbox via Open-Meteo.
- analyze_terrain_hydrology: D8 flow direction/accumulation, TWI, TRI, TPI, and Zevenbergen-Thorne curvature.
- calculate_line_of_sight: Curvature- and refraction-corrected geodesic terrain visibility analysis.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import requests
from pyproj import Geod
from shapely.geometry import LineString, Point, mapping

from humboldt_geoai.validation import haversine_km, is_valid_lat_lon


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


def fetch_elevation_grid(
    bbox: List[float],
    rows: int = 7,
    cols: int = 7,
    timeout_seconds: float = 12.0,
) -> str:
    """Fetch a real Copernicus DEM 90m elevation matrix across a WGS84 bounding box.

    Returns an `elevation_grid` matrix + metric cell spacing ready to pipe into
    `calculate_slope_aspect_hillshade` or `analyze_terrain_hydrology`. Never fabricates terrain.
    """
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return json.dumps({"error": "bbox must be [min_lon, min_lat, max_lon, max_lat]."})
    min_lon, min_lat, max_lon, max_lat = map(float, bbox)
    if not (is_valid_lat_lon(min_lat, min_lon) and is_valid_lat_lon(max_lat, max_lon)):
        return json.dumps({"error": "bbox coordinates out of WGS84 bounds."})
    if min_lon >= max_lon or min_lat >= max_lat:
        return json.dumps({"error": "bbox must satisfy min_lon < max_lon and min_lat < max_lat."})

    r = int(rows)
    c = int(cols)
    if r < 3 or c < 3 or r > 10 or c > 10:
        return json.dumps({"error": "rows and cols must each be between 3 and 10 (max 100 DEM samples)."})

    lat_vec = np.linspace(max_lat, min_lat, r)
    lon_vec = np.linspace(min_lon, max_lon, c)
    lat_flat = [round(float(la), 6) for la in lat_vec for _ in lon_vec]
    lon_flat = [round(float(lo), 6) for _ in lat_vec for lo in lon_vec]

    try:
        resp = requests.get(
            "https://api.open-meteo.com/v1/elevation",
            params={
                "latitude": ",".join(str(x) for x in lat_flat),
                "longitude": ",".join(str(x) for x in lon_flat),
            },
            headers={"User-Agent": "Humboldt-GeoAI/0.5"},
            timeout=timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
        raw_elevs = data.get("elevation")
        if not isinstance(raw_elevs, list) or len(raw_elevs) != r * c:
            return json.dumps({"error": "Open-Meteo Elevation API returned unexpected elevation sample count."})
        elevs = [float(v) for v in raw_elevs]
    except Exception as exc:
        return json.dumps({"error": f"Open-Meteo Elevation API request failed: {exc}"}, indent=2)

    grid = [
        [round(elevs[ri * c + ci], 1) for ci in range(c)]
        for ri in range(r)
    ]

    geod = Geod(ellps="WGS84")
    c_lat = (min_lat + max_lat) / 2.0
    c_lon = (min_lon + max_lon) / 2.0
    d_lon = (max_lon - min_lon) / (c - 1)
    d_lat = (max_lat - min_lat) / (r - 1)
    _, _, cell_x_m = geod.inv(c_lon - d_lon / 2.0, c_lat, c_lon + d_lon / 2.0, c_lat)
    _, _, cell_y_m = geod.inv(c_lon, c_lat - d_lat / 2.0, c_lon, c_lat + d_lat / 2.0)
    cell_x_m = abs(cell_x_m)
    cell_y_m = abs(cell_y_m)
    mean_cell_m = (cell_x_m + cell_y_m) / 2.0

    arr = np.array(grid, dtype=float)
    return json.dumps(
        {
            "operation": "fetch_elevation_grid",
            "elevation_source": "Open-Meteo Elevation API (Copernicus DEM 90m)",
            "bbox": [min_lon, min_lat, max_lon, max_lat],
            "grid_shape": [r, c],
            "cell_size_meters": round(mean_cell_m, 2),
            "cell_size_x_meters": round(cell_x_m, 2),
            "cell_size_y_meters": round(cell_y_m, 2),
            "elevation_stats": {
                "min_m": round(float(np.min(arr)), 1),
                "max_m": round(float(np.max(arr)), 1),
                "mean_m": round(float(np.mean(arr)), 1),
                "relief_m": round(float(np.max(arr) - np.min(arr)), 1),
            },
            "elevation_grid": grid,
        },
        indent=2,
    )


_D8_OFFSETS = (
    (0, 1, 1, 1.0),
    (1, 1, 2, math.sqrt(2.0)),
    (1, 0, 4, 1.0),
    (1, -1, 8, math.sqrt(2.0)),
    (0, -1, 16, 1.0),
    (-1, -1, 32, math.sqrt(2.0)),
    (-1, 0, 64, 1.0),
    (-1, 1, 128, math.sqrt(2.0)),
)


def analyze_terrain_hydrology(
    elevation_grid: Union[List[List[float]], np.ndarray],
    cell_size_meters: float = 30.0,
    stream_threshold: Optional[int] = None,
) -> str:
    """ArcGIS Equivalent: Spatial Analyst -> Hydrology (D8 Flow Direction, Flow Accumulation) & Morphometry.

    Computes ESRI D8 flow directions, topological flow accumulation, Topographic Wetness Index (TWI),
    Terrain Ruggedness Index (TRI), Topographic Position Index (TPI), and Zevenbergen-Thorne curvature.
    """
    if not math.isfinite(cell_size_meters) or cell_size_meters <= 0:
        return json.dumps({"error": "cell_size_meters must be a positive finite number."})
    L = float(cell_size_meters)

    try:
        grid = np.array(elevation_grid, dtype=float)
    except Exception as exc:
        return json.dumps({"error": f"Invalid elevation_grid: {exc}"})

    if grid.ndim != 2 or grid.shape[0] < 3 or grid.shape[1] < 3:
        return json.dumps({"error": "elevation_grid must be a 2D matrix of at least 3x3 values."})
    if not np.all(np.isfinite(grid)):
        return json.dumps({"error": "elevation_grid contains non-finite (NaN/Inf) values."})

    rows, cols = grid.shape
    fdir = np.zeros((rows, cols), dtype=int)
    targets: Dict[Tuple[int, int], Tuple[int, int]] = {}
    sink_count = 0

    for r in range(rows):
        for c in range(cols):
            z0 = float(grid[r, c])
            best_grad = 0.0
            best_code = 0
            best_target: Optional[Tuple[int, int]] = None
            for dr, dc, code, dist_mult in _D8_OFFSETS:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    drop = z0 - float(grid[nr, nc])
                    if drop > 0.0:
                        grad = drop / (dist_mult * L)
                        if grad > best_grad:
                            best_grad = grad
                            best_code = code
                            best_target = (nr, nc)
            fdir[r, c] = best_code
            if best_target is not None:
                targets[(r, c)] = best_target
            else:
                sink_count += 1

    # Exact descending-elevation topological flow accumulation
    facc = np.ones((rows, cols), dtype=int)
    flat_order = np.argsort(-grid, axis=None, kind="mergesort")
    for flat_idx in flat_order:
        r, c = divmod(int(flat_idx), cols)
        tgt = targets.get((r, c))
        if tgt is not None:
            facc[tgt[0], tgt[1]] += int(facc[r, c])

    thresh = (
        int(stream_threshold)
        if (stream_threshold is not None and int(stream_threshold) >= 1)
        else max(3, int(round(rows * cols * 0.15)))
    )
    stream_cells = int(np.sum(facc >= thresh))
    max_facc = int(np.max(facc))
    outlet_r, outlet_c = np.unravel_index(int(np.argmax(facc)), facc.shape)

    # Edge-padded Horn slope for TWI across all cells
    padded = np.pad(grid, 1, mode="edge")
    pa = padded[:-2, :-2]
    pb = padded[:-2, 1:-1]
    pc = padded[:-2, 2:]
    pd = padded[1:-1, :-2]
    pf = padded[1:-1, 2:]
    pg = padded[2:, :-2]
    ph = padded[2:, 1:-1]
    pi_cell = padded[2:, 2:]

    dz_dx_full = ((pc + 2.0 * pf + pi_cell) - (pa + 2.0 * pd + pg)) / (8.0 * L)
    dz_dy_full = ((pg + 2.0 * ph + pi_cell) - (pa + 2.0 * pb + pc)) / (8.0 * L)
    tan_beta = np.maximum(np.sqrt(dz_dx_full**2 + dz_dy_full**2), 0.001)
    spec_area = facc.astype(float) * L
    twi = np.log(spec_area / tan_beta)

    # Interior 3x3 Morphometry (TRI, TPI, Zevenbergen & Thorne 1987 Curvature)
    z1 = grid[:-2, :-2]
    z2 = grid[:-2, 1:-1]
    z3 = grid[:-2, 2:]
    z4 = grid[1:-1, :-2]
    z5 = grid[1:-1, 1:-1]
    z6 = grid[1:-1, 2:]
    z7 = grid[2:, :-2]
    z8 = grid[2:, 1:-1]
    z9 = grid[2:, 2:]

    neighbors = np.stack([z1, z2, z3, z4, z6, z7, z8, z9], axis=0)
    tri = np.sqrt(np.mean((z5[None, :, :] - neighbors) ** 2, axis=0))
    tpi = z5 - np.mean(neighbors, axis=0)

    tpi_std = float(np.std(tpi))
    cutoff = tpi_std * 0.5 if tpi_std > 1e-6 else 0.5
    ridge_count = int(np.sum(tpi > cutoff))
    valley_count = int(np.sum(tpi < -cutoff))
    mid_count = int(tpi.size - ridge_count - valley_count)

    D = ((z4 + z6) / 2.0 - z5) / (L**2)
    E = ((z2 + z8) / 2.0 - z5) / (L**2)
    F = (-z1 + z3 + z7 - z9) / (4.0 * L**2)
    G = (-z4 + z6) / (2.0 * L)
    H = (z2 - z8) / (2.0 * L)

    total_curv = -200.0 * (D + E)
    gh2 = G**2 + H**2
    safe_gh2 = np.where(gh2 > 1e-12, gh2, 1.0)
    prof_curv = np.where(gh2 > 1e-12, -200.0 * (D * G**2 + E * H**2 + F * G * H) / safe_gh2, 0.0)
    plan_curv = np.where(gh2 > 1e-12, 200.0 * (D * H**2 + E * G**2 - F * G * H) / safe_gh2, 0.0)

    sr, sc = min(5, rows), min(5, cols)
    return json.dumps(
        {
            "operation": "analyze_terrain_hydrology",
            "grid_shape": [rows, cols],
            "cell_size_meters": L,
            "hydrology": {
                "sink_count": sink_count,
                "stream_threshold_cells": thresh,
                "stream_cell_count": stream_cells,
                "max_flow_accumulation_cells": max_facc,
                "max_contributing_area_sq_m": round(max_facc * (L**2), 2),
                "outlet_cell": {"row": int(outlet_r), "col": int(outlet_c)},
                "twi_stats": {
                    "min": round(float(np.min(twi)), 3),
                    "mean": round(float(np.mean(twi)), 3),
                    "max": round(float(np.max(twi)), 3),
                },
            },
            "morphometry": {
                "tri_rms_meters": {
                    "min": round(float(np.min(tri)), 3),
                    "mean": round(float(np.mean(tri)), 3),
                    "max": round(float(np.max(tri)), 3),
                },
                "tpi_meters": {
                    "min": round(float(np.min(tpi)), 3),
                    "mean": round(float(np.mean(tpi)), 3),
                    "max": round(float(np.max(tpi)), 3),
                },
                "landform_counts": {
                    "ridge": ridge_count,
                    "flat_or_midslope": mid_count,
                    "valley": valley_count,
                },
                "total_curvature": {
                    "min": round(float(np.min(total_curv)), 4),
                    "mean": round(float(np.mean(total_curv)), 4),
                    "max": round(float(np.max(total_curv)), 4),
                },
                "profile_curvature_mean": round(float(np.mean(prof_curv)), 4),
                "planform_curvature_mean": round(float(np.mean(plan_curv)), 4),
            },
            "sample_matrices_top_left": {
                "flow_direction_d8": fdir[:sr, :sc].tolist(),
                "flow_accumulation_cells": facc[:sr, :sc].tolist(),
                "twi": twi[:sr, :sc].round(2).tolist(),
            },
        },
        indent=2,
    )


def _fetch_dem_elevations(
    pts_latlon: List[Tuple[float, float]], timeout_seconds: float
) -> Tuple[Optional[List[float]], Optional[str], List[str]]:
    errors: List[str] = []
    try:
        resp = requests.get(
            "https://api.open-meteo.com/v1/elevation",
            params={
                "latitude": ",".join(f"{la:.6f}" for la, _ in pts_latlon),
                "longitude": ",".join(f"{lo:.6f}" for _, lo in pts_latlon),
            },
            headers={"User-Agent": "Humboldt-GeoAI/0.5"},
            timeout=timeout_seconds,
        )
        resp.raise_for_status()
        raw = resp.json().get("elevation")
        if isinstance(raw, list) and len(raw) == len(pts_latlon):
            return [float(v) for v in raw], "Open-Meteo Elevation API (Copernicus DEM 90m)", errors
    except Exception as exc:
        errors.append(f"Open-Meteo Elevation API failed: {exc}")

    try:
        payload = {"locations": [{"latitude": la, "longitude": lo} for la, lo in pts_latlon]}
        resp = requests.post(
            "https://api.open-elevation.com/api/v1/lookup",
            json=payload,
            headers={"User-Agent": "Humboldt-GeoAI/0.5"},
            timeout=timeout_seconds,
        )
        resp.raise_for_status()
        results = resp.json().get("results", [])
        if len(results) == len(pts_latlon):
            return [float(r["elevation"]) for r in results], "Open-Elevation API (SRTM)", errors
    except Exception as exc:
        errors.append(f"Open-Elevation API failed: {exc}")

    return None, None, errors


_STANDARD_REFRACTION_K = 0.13
_DEFAULT_DEM_TIMEOUT_S = 10.0


def calculate_line_of_sight(
    start_lat: float,
    start_lon: float,
    end_lat: float,
    end_lon: float,
    observer_height_m: float = 2.0,
    target_height_m: float = 2.0,
    sample_points: int = 25,
    elevations_m: Optional[List[float]] = None,
) -> str:
    """ArcGIS Equivalent: 3D Analyst -> Visibility -> Line Of Sight.

    Computes terrain intervisibility along a WGS84 geodesic sightline with Earth curvature
    and standard atmospheric refraction correction (`k = 0.13`). Uses supplied `elevations_m`
    offline or queries live DEM APIs (explicit error if unreachable; never synthetic terrain).
    """
    if not (is_valid_lat_lon(start_lat, start_lon) and is_valid_lat_lon(end_lat, end_lon)):
        return json.dumps({"error": "Observer or target coordinates out of WGS84 bounds."})
    obs_h = float(observer_height_m)
    tgt_h = float(target_height_m)
    k_ref = _STANDARD_REFRACTION_K
    if not (math.isfinite(obs_h) and math.isfinite(tgt_h) and obs_h >= 0 and tgt_h >= 0):
        return json.dumps({"error": "observer_height_m and target_height_m must be >= 0."})

    if elevations_m is not None:
        if not isinstance(elevations_m, (list, tuple)) or len(elevations_m) < 3:
            return json.dumps({"error": "elevations_m must contain at least 3 elevation values."})
        try:
            elevs = [float(v) for v in elevations_m]
        except (TypeError, ValueError):
            return json.dumps({"error": "elevations_m must contain numeric values only."})
        if not all(math.isfinite(v) for v in elevs):
            return json.dumps({"error": "elevations_m contains non-finite values."})
        m = len(elevs)
        elev_source = "user_supplied"
    else:
        m = max(3, min(100, int(sample_points)))
        elevs = []
        elev_source = ""

    geod = Geod(ellps="WGS84")
    fwd_az, _, total_dist_m = geod.inv(start_lon, start_lat, end_lon, end_lat)
    mid_pts = geod.npts(start_lon, start_lat, end_lon, end_lat, m - 2) if m > 2 else []
    pts_lonlat = [(start_lon, start_lat)] + list(mid_pts) + [(end_lon, end_lat)]

    if elevations_m is None:
        pts_latlon = [(la, lo) for lo, la in pts_lonlat]
        fetched, src, errs = _fetch_dem_elevations(pts_latlon, _DEFAULT_DEM_TIMEOUT_S)
        if fetched is None:
            return json.dumps(
                {
                    "error": "Unable to retrieve real elevation data for Line of Sight.",
                    "details": errs,
                },
                indent=2,
            )
        elevs = fetched
        elev_source = src or "Open DEM API"

    earth_r_m = 6371008.8
    t_vals = [i / (m - 1) for i in range(m)]
    d_vals = [total_dist_m * t for t in t_vals]
    drops = [-((1.0 - k_ref) * (d**2)) / (2.0 * earth_r_m) for d in d_vals]
    z_eff = [e + dr for e, dr in zip(elevs, drops)]

    z_obs = z_eff[0] + obs_h
    z_tgt = z_eff[-1] + tgt_h
    z_los = [z_obs + t * (z_tgt - z_obs) for t in t_vals]

    min_clearance = math.inf
    worst_idx = 1
    first_block_idx: Optional[int] = None
    max_required_obs_lift = 0.0

    for i in range(1, m - 1):
        clearance = z_los[i] - z_eff[i]
        if clearance < min_clearance:
            min_clearance = clearance
            worst_idx = i
        if clearance < 0.0:
            if first_block_idx is None:
                first_block_idx = i
            lift = -clearance / max(1.0 - t_vals[i], 1e-6)
            if lift > max_required_obs_lift:
                max_required_obs_lift = lift

    is_visible = bool(min_clearance >= 0.0)
    sightline_props: Dict[str, Any] = {
        "operation": "calculate_line_of_sight",
        "elevation_source": elev_source,
        "is_visible": is_visible,
        "total_distance_m": round(total_dist_m, 2),
        "total_distance_km": round(total_dist_m / 1000.0, 4),
        "azimuth_deg": round((fwd_az + 360.0) % 360.0, 2),
        "sample_count": m,
        "observer_height_m": obs_h,
        "target_height_m": tgt_h,
        "refraction_k": k_ref,
        "min_clearance_m": round(min_clearance, 2),
        "required_observer_height_m": round(obs_h + max_required_obs_lift, 2),
    }

    features: List[Dict[str, Any]] = [
        {
            "type": "Feature",
            "geometry": mapping(LineString(pts_lonlat)),
            "properties": {**sightline_props, "feature_type": "Sightline"},
        },
        {
            "type": "Feature",
            "geometry": mapping(Point(start_lon, start_lat)),
            "properties": {
                "feature_type": "Observer",
                "ground_elevation_m": round(elevs[0], 1),
                "height_agl_m": obs_h,
            },
        },
        {
            "type": "Feature",
            "geometry": mapping(Point(end_lon, end_lat)),
            "properties": {
                "feature_type": "Target",
                "ground_elevation_m": round(elevs[-1], 1),
                "height_agl_m": tgt_h,
            },
        },
    ]

    if not is_visible:
        obs_lon, obs_lat = pts_lonlat[worst_idx]
        obstruction_info = {
            "feature_type": "Peak Obstruction",
            "sample_index": worst_idx,
            "first_obstruction_index": first_block_idx,
            "distance_from_observer_m": round(d_vals[worst_idx], 1),
            "clearance_m": round(min_clearance, 2),
            "terrain_elevation_m": round(elevs[worst_idx], 1),
            "latitude": round(obs_lat, 6),
            "longitude": round(obs_lon, 6),
        }
        sightline_props["obstruction"] = obstruction_info
        features.append(
            {
                "type": "Feature",
                "geometry": mapping(Point(obs_lon, obs_lat)),
                "properties": obstruction_info,
            }
        )

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": features,
            "properties": sightline_props,
        },
        indent=2,
    )
