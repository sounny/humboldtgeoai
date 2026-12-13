"""Hydrology Priority-Flood, GDAL-style contours, raster zonal stats, viewshed, Plus Codes, and ECEF/ENU tools."""

from __future__ import annotations

import heapq
import json
import math
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from pyproj import Geod, Transformer
from shapely.geometry import LineString, Point, Polygon, mapping, shape
from shapely.ops import linemerge
from shapely.prepared import prep

from humboldt_geoai.validation import is_valid_lat_lon, load_geojson_input

__all__ = [
    "fill_depressions_and_delineate_watersheds",
    "generate_contour_isolines",
    "calculate_raster_zonal_stats",
    "calculate_viewshed_grid",
    "plus_code_convert",
    "convert_ecef_and_enu",
]

_EPS = 1e-12
_FILL_STEP_EPS = 1e-5
_EARTH_RADIUS_M = 6_371_000.0
_REFRACTION_K = 0.13
_METERS_PER_KM = 1000.0
_HALF = 0.5
_MIN_GRID_DIM = 2
_MAX_GRID_ELEMS = 400_000
_MAX_CONTOUR_LEVELS = 100
_DEFAULT_OBSERVER_H = 1.7
_DEFAULT_STREAM_THRESHOLD = 5
_D8_OFFSETS = (
    (0, 1, 1),
    (1, 1, 2),
    (1, 0, 4),
    (1, -1, 8),
    (0, -1, 16),
    (-1, -1, 32),
    (-1, 0, 64),
    (-1, 1, 128),
)
_MARCHING_TABLE = {
    1: ((3, 2),),
    2: ((2, 1),),
    3: ((3, 1),),
    4: ((0, 1),),
    5: ((3, 0), (2, 1)),
    6: ((0, 2),),
    7: ((3, 0),),
    8: ((3, 0),),
    9: ((0, 2),),
    10: ((3, 2), (0, 1)),
    11: ((0, 1),),
    12: ((3, 1),),
    13: ((2, 1),),
    14: ((3, 2),),
}
_OLC_ALPHABET = "23456789CFGHJMPQRVWX"
_OLC_BASE = 20
_OLC_GRID_COLS = 4
_OLC_GRID_ROWS = 5
_OLC_SEPARATOR = "+"
_OLC_SEP_POS = 8
_OLC_PAD = "0"
_OLC_PAIR_CODE_LEN = 10
_OLC_PAIR_RESOLUTIONS = (20.0, 1.0, 0.05, 0.0025, 0.000125)
_OLC_LAT_MAX = 90.0
_OLC_LON_MAX = 180.0
_OLC_MIN_LEN = 2
_OLC_MAX_LEN = 15
_MIN_POUR_POINTS = 1
_RAD_TO_DEG = 180.0 / math.pi


def _err(message: str, **extra: Any) -> str:
    payload: Dict[str, Any] = {"error": message}
    payload.update(extra)
    return json.dumps(payload, indent=2)


def _validate_grid(grid: Any) -> np.ndarray:
    arr = np.asarray(grid, dtype=float)
    if arr.ndim != _MIN_GRID_DIM or arr.shape[0] < _MIN_GRID_DIM or arr.shape[1] < _MIN_GRID_DIM:
        raise ValueError("Grid must be a 2D array with at least 2 rows and 2 columns.")
    if arr.size > _MAX_GRID_ELEMS:
        raise ValueError(f"Grid element count {arr.size} exceeds safety cap {_MAX_GRID_ELEMS}.")
    return arr


def _priority_flood_fill(arr: np.ndarray) -> np.ndarray:
    rows, cols = arr.shape
    filled = arr.copy()
    visited = np.zeros((rows, cols), dtype=bool)
    heap: List[Tuple[float, int, int]] = []
    for r in range(rows):
        for c in range(cols):
            if r == 0 or r == rows - 1 or c == 0 or c == cols - 1:
                visited[r, c] = True
                heapq.heappush(heap, (float(arr[r, c]), r, c))
    while heap:
        elev, r, c = heapq.heappop(heap)
        for dr, dc, _ in _D8_OFFSETS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and not visited[nr, nc]:
                visited[nr, nc] = True
                min_drain = elev + _FILL_STEP_EPS
                if float(filled[nr, nc]) < min_drain:
                    filled[nr, nc] = min_drain
                heapq.heappush(heap, (float(filled[nr, nc]), nr, nc))
    return filled


def _d8_flow_and_strahler(
    filled: np.ndarray,
    cell_m: float,
    stream_threshold: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[Tuple[int, int], Tuple[int, int]]]:
    rows, cols = filled.shape
    flow_dir = np.zeros((rows, cols), dtype=int)
    downstream: Dict[Tuple[int, int], Tuple[int, int]] = {}
    indegree = np.zeros((rows, cols), dtype=int)
    for r in range(rows):
        for c in range(cols):
            best_slope, best_code, best_target = 0.0, 0, None
            cur_z = float(filled[r, c])
            for dr, dc, code in _D8_OFFSETS:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    dist = cell_m * (math.sqrt(2.0) if (dr != 0 and dc != 0) else 1.0)
                    slope = (cur_z - float(filled[nr, nc])) / dist
                    if slope > best_slope + _EPS:
                        best_slope, best_code, best_target = slope, code, (nr, nc)
            flow_dir[r, c] = best_code
            if best_target is not None:
                downstream[(r, c)] = best_target
                indegree[best_target] += 1

    accum = np.ones((rows, cols), dtype=int)
    queue: List[Tuple[int, int]] = [
        (r, c) for r in range(rows) for c in range(cols) if indegree[r, c] == 0
    ]
    topo_order: List[Tuple[int, int]] = []
    while queue:
        node = queue.pop(0)
        topo_order.append(node)
        tgt = downstream.get(node)
        if tgt is not None:
            accum[tgt] += accum[node]
            indegree[tgt] -= 1
            if indegree[tgt] == 0:
                queue.append(tgt)

    strahler = np.zeros((rows, cols), dtype=int)
    upstream_orders: Dict[Tuple[int, int], List[int]] = {}
    for node in topo_order:
        r, c = node
        if accum[r, c] >= stream_threshold:
            in_orders = upstream_orders.get(node, [])
            if not in_orders:
                order = 1
            else:
                max_o = max(in_orders)
                order = max_o + 1 if in_orders.count(max_o) >= _MIN_GRID_DIM else max_o
            strahler[r, c] = order
            tgt = downstream.get(node)
            if tgt is not None:
                upstream_orders.setdefault(tgt, []).append(order)
    return flow_dir, accum, strahler, downstream


def fill_depressions_and_delineate_watersheds(
    elevation_grid: List[List[float]],
    cell_size_meters: float,
    pour_points: Optional[List[List[int]]] = None,
    stream_threshold: int = _DEFAULT_STREAM_THRESHOLD,
) -> str:
    """Fill DEM depressions (Barnes 2014 Priority-Flood), compute Strahler order, and delineate watersheds."""
    if cell_size_meters <= _EPS:
        return _err("cell_size_meters must be positive.")
    if stream_threshold < _MIN_GRID_DIM:
        return _err(f"stream_threshold must be at least {_MIN_GRID_DIM}.")
    try:
        dem = _validate_grid(elevation_grid)
    except ValueError as exc:
        return _err(str(exc))

    rows, cols = dem.shape
    filled = _priority_flood_fill(dem)
    fill_depth = np.maximum(0.0, filled - dem)
    flow_dir, accum, strahler, downstream = _d8_flow_and_strahler(
        filled, float(cell_size_meters), int(stream_threshold)
    )

    if pour_points and len(pour_points) >= _MIN_POUR_POINTS:
        outlets = [(int(pt[0]), int(pt[1])) for pt in pour_points if 0 <= int(pt[0]) < rows and 0 <= int(pt[1]) < cols]
    else:
        max_rc = np.unravel_index(int(np.argmax(accum)), accum.shape)
        outlets = [(int(max_rc[0]), int(max_rc[1]))]

    upstream_map: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for src, dst in downstream.items():
        upstream_map.setdefault(dst, []).append(src)

    watersheds = np.full((rows, cols), -1, dtype=int)
    outlet_summaries: List[Dict[str, Any]] = []
    cell_area_sq_km = (float(cell_size_meters) ** 2) / (_METERS_PER_KM ** 2)
    for wid, outlet in enumerate(outlets):
        stack = [outlet]
        count = 0
        while stack:
            cur = stack.pop()
            if watersheds[cur] == -1:
                watersheds[cur] = wid
                count += 1
                stack.extend(upstream_map.get(cur, []))
        outlet_summaries.append(
            {
                "watershed_id": wid,
                "outlet_row_col": list(outlet),
                "cell_count": count,
                "area_sq_km": round(count * cell_area_sq_km, 6),
            }
        )

    return json.dumps(
        {
            "shape": [rows, cols],
            "cell_size_meters": float(cell_size_meters),
            "filled_cell_count": int(np.sum(fill_depth > _FILL_STEP_EPS * _MIN_GRID_DIM)),
            "max_fill_depth_m": round(float(np.max(fill_depth)), 4),
            "total_depression_volume_m3": round(float(np.sum(fill_depth) * (cell_size_meters ** 2)), 3),
            "max_flow_accumulation": int(np.max(accum)),
            "max_strahler_order": int(np.max(strahler)),
            "stream_cell_count": int(np.sum(strahler > 0)),
            "watersheds": outlet_summaries,
            "filled_dem_grid": np.round(filled, 4).tolist(),
            "d8_flow_dir_grid": flow_dir.tolist(),
            "flow_accumulation_grid": accum.tolist(),
            "strahler_order_grid": strahler.tolist(),
            "watershed_id_grid": watersheds.tolist(),
        },
        indent=2,
    )


def _edge_interp_point(
    edge_id: int,
    vals: Tuple[float, float, float, float],
    origin_lon: float,
    origin_lat: float,
    step_deg: float,
    r: int,
    c: int,
    level: float,
) -> Tuple[float, float]:
    # Corner order: 0=BL(r+1,c), 1=BR(r+1,c+1), 2=TR(r,c+1), 3=TL(r,c)
    # Edges: 0=top(3->2), 1=right(2->1), 2=bottom(0->1), 3=left(3->0)
    coords = (
        (origin_lon + c * step_deg, origin_lat - (r + 1) * step_deg),
        (origin_lon + (c + 1) * step_deg, origin_lat - (r + 1) * step_deg),
        (origin_lon + (c + 1) * step_deg, origin_lat - r * step_deg),
        (origin_lon + c * step_deg, origin_lat - r * step_deg),
    )
    edge_corners = ((3, 2), (2, 1), (0, 1), (3, 0))
    ia, ib = edge_corners[edge_id]
    va, vb = vals[ia], vals[ib]
    t = _HALF if abs(vb - va) <= _EPS else (level - va) / (vb - va)
    t = max(0.0, min(1.0, t))
    lon = coords[ia][0] + t * (coords[ib][0] - coords[ia][0])
    lat = coords[ia][1] + t * (coords[ib][1] - coords[ia][1])
    return round(lon, 7), round(lat, 7)


def generate_contour_isolines(
    grid_values: List[List[float]],
    origin_lon: float,
    origin_lat: float,
    cell_size_deg: float,
    interval: float,
    base_level: float = 0.0,
) -> str:
    """Extract GeoJSON elevation/value contour isolines via Marching Squares."""
    if cell_size_deg <= _EPS or interval <= _EPS:
        return _err("cell_size_deg and interval must be positive.")
    if not is_valid_lat_lon(origin_lat, origin_lon):
        return _err("origin_lat / origin_lon must be valid WGS84 coordinates.")
    try:
        arr = _validate_grid(grid_values)
    except ValueError as exc:
        return _err(str(exc))

    zmin, zmax = float(np.nanmin(arr)), float(np.nanmax(arr))
    k_start = int(math.ceil((zmin - base_level) / interval))
    k_end = int(math.floor((zmax - base_level) / interval))
    if k_end - k_start > _MAX_CONTOUR_LEVELS:
        return _err(f"Contour interval produces {k_end - k_start} levels, exceeding {_MAX_CONTOUR_LEVELS}.")
    levels = [round(base_level + k * interval, 6) for k in range(k_start, k_end + 1)]

    geod = Geod(ellps="WGS84")
    rows, cols = arr.shape
    features: List[Dict[str, Any]] = []
    for level in levels:
        segs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
        for r in range(rows - 1):
            for c in range(cols - 1):
                vals = (float(arr[r + 1, c]), float(arr[r + 1, c + 1]), float(arr[r, c + 1]), float(arr[r, c]))
                mask = (
                    (1 if vals[0] >= level else 0)
                    | (2 if vals[1] >= level else 0)
                    | (4 if vals[2] >= level else 0)
                    | (8 if vals[3] >= level else 0)
                )
                for e_a, e_b in _MARCHING_TABLE.get(mask, ()):
                    pa = _edge_interp_point(e_a, vals, origin_lon, origin_lat, cell_size_deg, r, c, level)
                    pb = _edge_interp_point(e_b, vals, origin_lon, origin_lat, cell_size_deg, r, c, level)
                    if pa != pb:
                        segs.append((pa, pb))
        if segs:
            merged = linemerge([LineString([a, b]) for a, b in segs])
            features.append(
                {
                    "type": "Feature",
                    "geometry": mapping(merged),
                    "properties": {
                        "level": level,
                        "segment_count": len(segs),
                        "length_km": round(float(geod.geometry_length(merged)) / _METERS_PER_KM, 6),
                    },
                }
            )

    summary = {
        "grid_shape": [rows, cols],
        "interval": interval,
        "contour_count": len(features),
        "levels": [f["properties"]["level"] for f in features],
    }
    return json.dumps({"type": "FeatureCollection", "features": features, "contour_summary": summary}, indent=2)


def calculate_raster_zonal_stats(
    geojson_data: Union[str, Dict[str, Any]],
    raster_grid: List[List[float]],
    origin_lon: float,
    origin_lat: float,
    cell_size_deg: float,
    nodata: Optional[float] = None,
) -> str:
    """Compute zonal summary statistics (count, min, max, mean, median, std, sum) inside polygons."""
    if cell_size_deg <= _EPS:
        return _err("cell_size_deg must be positive.")
    if not is_valid_lat_lon(origin_lat, origin_lon):
        return _err("origin_lat / origin_lon must be valid WGS84 coordinates.")
    try:
        arr = _validate_grid(raster_grid)
        gj = load_geojson_input(geojson_data)
    except ValueError as exc:
        return _err(str(exc))

    rows, cols = arr.shape
    enriched: List[Dict[str, Any]] = []
    for idx, feat in enumerate(gj.get("features") or []):
        geom = shape(feat["geometry"]) if feat.get("geometry") else None
        if geom is None or geom.is_empty:
            continue
        minx, miny, maxx, maxy = geom.bounds
        c0 = max(0, int(math.floor((minx - origin_lon) / cell_size_deg)))
        c1 = min(cols - 1, int(math.ceil((maxx - origin_lon) / cell_size_deg)))
        r0 = max(0, int(math.floor((origin_lat - maxy) / cell_size_deg)))
        r1 = min(rows - 1, int(math.ceil((origin_lat - miny) / cell_size_deg)))
        pg = prep(geom)
        samples: List[float] = []
        for r in range(r0, r1 + 1):
            py = origin_lat - (r + _HALF) * cell_size_deg
            for c in range(c0, c1 + 1):
                px = origin_lon + (c + _HALF) * cell_size_deg
                if pg.covers(Point(px, py)):
                    val = float(arr[r, c])
                    if math.isfinite(val) and (nodata is None or abs(val - float(nodata)) > _EPS):
                        samples.append(val)
        if not samples:
            cen = geom.centroid
            cc = int(math.floor((cen.x - origin_lon) / cell_size_deg))
            rr = int(math.floor((origin_lat - cen.y) / cell_size_deg))
            if 0 <= rr < rows and 0 <= cc < cols:
                val = float(arr[rr, cc])
                if math.isfinite(val) and (nodata is None or abs(val - float(nodata)) > _EPS):
                    samples.append(val)

        props = dict(feat.get("properties") or {})
        if samples:
            sarr = np.array(samples, dtype=float)
            props.update(
                {
                    "zonal_count": int(sarr.size),
                    "zonal_min": round(float(np.min(sarr)), 6),
                    "zonal_max": round(float(np.max(sarr)), 6),
                    "zonal_mean": round(float(np.mean(sarr)), 6),
                    "zonal_median": round(float(np.median(sarr)), 6),
                    "zonal_std": round(float(np.std(sarr)), 6),
                    "zonal_sum": round(float(np.sum(sarr)), 6),
                }
            )
        else:
            props.update({"zonal_count": 0, "zonal_mean": None})
        props["zone_index"] = idx
        enriched.append({"type": "Feature", "geometry": feat.get("geometry"), "properties": props})

    summary = {"zone_count": len(enriched), "grid_shape": [rows, cols]}
    return json.dumps({"type": "FeatureCollection", "features": enriched, "zonal_summary": summary}, indent=2)


def _trace_visibility(
    arr: np.ndarray,
    obs_rc: Tuple[int, int],
    tgt_rc: Tuple[int, int],
    cell_m: float,
    obs_z: float,
    target_h: float,
) -> bool:
    r0, c0 = obs_rc
    r1, c1 = tgt_rc
    steps = max(abs(r1 - r0), abs(c1 - c0))
    if steps == 0:
        return True
    curv_factor = (1.0 - _REFRACTION_K) / (_MIN_GRID_DIM * _EARTH_RADIUS_M)
    max_angle = -math.inf
    for s in range(1, steps):
        t = s / steps
        ri = int(round(r0 + t * (r1 - r0)))
        ci = int(round(c0 + t * (c1 - c0)))
        dist_m = math.hypot((ri - r0) * cell_m, (ci - c0) * cell_m)
        if dist_m <= _EPS:
            continue
        eff_z = float(arr[ri, ci]) - curv_factor * (dist_m ** 2)
        angle = (eff_z - obs_z) / dist_m
        if angle > max_angle:
            max_angle = angle
    tgt_dist = math.hypot((r1 - r0) * cell_m, (c1 - c0) * cell_m)
    tgt_eff = float(arr[r1, c1]) + target_h - curv_factor * (tgt_dist ** 2)
    tgt_angle = (tgt_eff - obs_z) / tgt_dist
    return tgt_angle >= max_angle - _EPS


def calculate_viewshed_grid(
    elevation_grid: List[List[float]],
    cell_size_meters: float,
    observer_row: int,
    observer_col: int,
    observer_height_m: float = _DEFAULT_OBSERVER_H,
    target_height_m: float = 0.0,
    radius_cells: Optional[int] = None,
) -> str:
    """Compute binary viewshed visibility mask on a DEM with Earth curvature and refraction."""
    if cell_size_meters <= _EPS or observer_height_m < 0 or target_height_m < 0:
        return _err("cell_size_meters must be positive and heights must be non-negative.")
    try:
        arr = _validate_grid(elevation_grid)
    except ValueError as exc:
        return _err(str(exc))

    rows, cols = arr.shape
    if not (0 <= observer_row < rows and 0 <= observer_col < cols):
        return _err(f"observer ({observer_row}, {observer_col}) out of grid bounds {rows}x{cols}.")

    obs_z = float(arr[observer_row, observer_col]) + float(observer_height_m)
    mask = np.zeros((rows, cols), dtype=int)
    evaluated = 0
    max_vis_dist = 0.0
    for r in range(rows):
        for c in range(cols):
            cell_dist = math.hypot(r - observer_row, c - observer_col)
            if radius_cells is not None and cell_dist > float(radius_cells) + _EPS:
                continue
            evaluated += 1
            vis = _trace_visibility(
                arr, (observer_row, observer_col), (r, c), float(cell_size_meters), obs_z, float(target_height_m)
            )
            if vis:
                mask[r, c] = 1
                dist_m = cell_dist * float(cell_size_meters)
                if dist_m > max_vis_dist:
                    max_vis_dist = dist_m

    vis_count = int(np.sum(mask))
    return json.dumps(
        {
            "shape": [rows, cols],
            "observer": {"row": observer_row, "col": observer_col, "elevation_m": round(obs_z, 3)},
            "evaluated_cells": evaluated,
            "visible_cells": vis_count,
            "visible_fraction": round(vis_count / max(1, evaluated), 6),
            "max_visible_distance_m": round(max_vis_dist, 3),
            "viewshed_mask": mask.tolist(),
        },
        indent=2,
    )


def _encode_plus_code(lat: float, lon: float, code_len: int) -> str:
    lat_val = min(_OLC_LAT_MAX * _MIN_GRID_DIM - _EPS, max(0.0, lat + _OLC_LAT_MAX))
    lon_val = ((lon + _OLC_LON_MAX) % (_OLC_LON_MAX * _MIN_GRID_DIM))
    chars: List[str] = []
    pair_digits = min(_OLC_PAIR_CODE_LEN, code_len) // _MIN_GRID_DIM
    for idx in range(pair_digits):
        res = _OLC_PAIR_RESOLUTIONS[idx]
        lat_digit = min(_OLC_BASE - 1, int(math.floor(lat_val / res)))
        lon_digit = min(_OLC_BASE - 1, int(math.floor(lon_val / res)))
        lat_val -= lat_digit * res
        lon_val -= lon_digit * res
        chars.append(_OLC_ALPHABET[lat_digit])
        chars.append(_OLC_ALPHABET[lon_digit])
    if len(chars) < _OLC_SEP_POS:
        chars.extend([_OLC_PAD] * (_OLC_SEP_POS - len(chars)))
    if code_len > _OLC_PAIR_CODE_LEN:
        lat_place = _OLC_PAIR_RESOLUTIONS[-1]
        lon_place = _OLC_PAIR_RESOLUTIONS[-1]
        for _ in range(code_len - _OLC_PAIR_CODE_LEN):
            lat_place /= _OLC_GRID_ROWS
            lon_place /= _OLC_GRID_COLS
            r_idx = min(_OLC_GRID_ROWS - 1, int(math.floor(lat_val / lat_place)))
            c_idx = min(_OLC_GRID_COLS - 1, int(math.floor(lon_val / lon_place)))
            lat_val -= r_idx * lat_place
            lon_val -= c_idx * lon_place
            chars.append(_OLC_ALPHABET[r_idx * _OLC_GRID_COLS + c_idx])
    raw = "".join(chars)
    return raw[:_OLC_SEP_POS] + _OLC_SEPARATOR + raw[_OLC_SEP_POS:]


def _decode_plus_code(code: str) -> Dict[str, Any]:
    clean = code.strip().upper().replace(_OLC_SEPARATOR, "").rstrip(_OLC_PAD)
    if len(clean) < _OLC_MIN_LEN or len(clean) > _OLC_MAX_LEN or any(ch not in _OLC_ALPHABET for ch in clean):
        raise ValueError(f"Invalid full Open Location Code: {code!r}")
    lat_lo, lon_lo = -_OLC_LAT_MAX, -_OLC_LON_MAX
    lat_res, lon_res = float(_OLC_BASE), float(_OLC_BASE)
    pair_len = min(len(clean), _OLC_PAIR_CODE_LEN)
    for idx in range(0, pair_len, _MIN_GRID_DIM):
        res = _OLC_PAIR_RESOLUTIONS[idx // _MIN_GRID_DIM]
        lat_lo += _OLC_ALPHABET.index(clean[idx]) * res
        lon_lo += _OLC_ALPHABET.index(clean[idx + 1]) * res
        lat_res, lon_res = res, res
    for ch in clean[_OLC_PAIR_CODE_LEN:]:
        val = _OLC_ALPHABET.index(ch)
        lat_res /= _OLC_GRID_ROWS
        lon_res /= _OLC_GRID_COLS
        lat_lo += (val // _OLC_GRID_COLS) * lat_res
        lon_lo += (val % _OLC_GRID_COLS) * lon_res
    lat_hi, lon_hi = min(_OLC_LAT_MAX, lat_lo + lat_res), min(_OLC_LON_MAX, lon_lo + lon_res)
    clat, clon = (lat_lo + lat_hi) * _HALF, (lon_lo + lon_hi) * _HALF
    ring = [(lon_lo, lat_lo), (lon_hi, lat_lo), (lon_hi, lat_hi), (lon_lo, lat_hi), (lon_lo, lat_lo)]
    bbox_poly = mapping(Polygon(ring))
    norm_code = code.strip().upper()
    return {
        "code": norm_code,
        "center_latitude": round(clat, 8),
        "center_longitude": round(clon, 8),
        "south_lat": round(lat_lo, 8),
        "west_lon": round(lon_lo, 8),
        "north_lat": round(lat_hi, 8),
        "east_lon": round(lon_hi, 8),
        "geojson_cell": {
            "type": "FeatureCollection",
            "features": [{"type": "Feature", "geometry": bbox_poly, "properties": {"plus_code": norm_code}}],
        },
    }


def plus_code_convert(
    operation: str = "encode",
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    code: Optional[str] = None,
    code_length: int = _OLC_PAIR_CODE_LEN,
) -> str:
    """Encode lat/lon into Google Open Location Code (Plus Code) or decode a full Plus Code."""
    op = operation.strip().lower()
    if op == "encode":
        if latitude is None or longitude is None or not is_valid_lat_lon(float(latitude), float(longitude)):
            return _err("Valid latitude and longitude are required for Plus Code encoding.")
        odd_short = code_length < _OLC_PAIR_CODE_LEN and code_length % _MIN_GRID_DIM != 0
        if code_length < _OLC_SEP_POS or code_length > _OLC_MAX_LEN or odd_short:
            return _err("code_length must be 8, 10, 11, 12, 13, 14, or 15.")
        encoded = _encode_plus_code(float(latitude), float(longitude), int(code_length))
        decoded = _decode_plus_code(encoded)
        return json.dumps({"operation": "encode", "plus_code": encoded, "decoded_bounds": decoded}, indent=2)
    if op == "decode":
        if not code:
            return _err("code is required for Plus Code decoding.")
        try:
            return json.dumps({"operation": "decode", **_decode_plus_code(code)}, indent=2)
        except ValueError as exc:
            return _err(str(exc))
    return _err("operation must be 'encode' or 'decode'.")


def _enu_rotation_matrix(lat_deg: float, lon_deg: float) -> np.ndarray:
    phi = math.radians(lat_deg)
    lam = math.radians(lon_deg)
    s_phi, c_phi = math.sin(phi), math.cos(phi)
    s_lam, c_lam = math.sin(lam), math.cos(lam)
    return np.array(
        [
            [-s_lam, c_lam, 0.0],
            [-s_phi * c_lam, -s_phi * s_lam, c_phi],
            [c_phi * c_lam, c_phi * s_lam, s_phi],
        ],
        dtype=float,
    )


def convert_ecef_and_enu(
    operation: str = "geodetic_to_ecef",
    points: Optional[List[List[float]]] = None,
    ref_lat: Optional[float] = None,
    ref_lon: Optional[float] = None,
    ref_alt_m: float = 0.0,
) -> str:
    """Convert coordinates between WGS84 Geodetic (lon,lat,alt), ECEF (EPSG:4978), and Local ENU."""
    op = operation.strip().lower()
    if op not in ("geodetic_to_ecef", "ecef_to_geodetic", "geodetic_to_enu", "enu_to_geodetic"):
        return _err("operation must be geodetic_to_ecef, ecef_to_geodetic, geodetic_to_enu, or enu_to_geodetic.")
    if not points:
        return _err("points list of 3-element coordinates is required.")

    to_ecef = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)
    to_geo = Transformer.from_crs("EPSG:4978", "EPSG:4979", always_xy=True)
    results: List[Dict[str, Any]] = []

    if op in ("geodetic_to_enu", "enu_to_geodetic"):
        if ref_lat is None or ref_lon is None or not is_valid_lat_lon(float(ref_lat), float(ref_lon)):
            return _err("Valid ref_lat and ref_lon are required for ENU transformations.")
        ref_xyz = np.array(to_ecef.transform(float(ref_lon), float(ref_lat), float(ref_alt_m)), dtype=float)
        rot = _enu_rotation_matrix(float(ref_lat), float(ref_lon))

    for pt in points:
        if len(pt) < _MIN_GRID_DIM:
            return _err(f"Each point needs at least 2 values: {pt}")
        a, b = float(pt[0]), float(pt[1])
        c = float(pt[2]) if len(pt) > _MIN_GRID_DIM else 0.0
        if op == "geodetic_to_ecef":
            x, y, z = to_ecef.transform(a, b, c)
            results.append({"input_geodetic": [a, b, c], "ecef_m": [round(x, 4), round(y, 4), round(z, 4)]})
        elif op == "ecef_to_geodetic":
            lon, lat, alt = to_geo.transform(a, b, c)
            results.append({"input_ecef_m": [a, b, c], "geodetic_deg_m": [round(lon, 8), round(lat, 8), round(alt, 4)]})
        elif op == "geodetic_to_enu":
            xyz = np.array(to_ecef.transform(a, b, c), dtype=float)
            e, n, u = (rot @ (xyz - ref_xyz)).tolist()
            rng_m = math.sqrt(e * e + n * n + u * u)
            horiz = math.hypot(e, n)
            az_deg = (math.atan2(e, n) * _RAD_TO_DEG + 360.0) % 360.0 if horiz > _EPS else 0.0
            el_deg = math.atan2(u, horiz) * _RAD_TO_DEG if rng_m > _EPS else 0.0
            results.append(
                {
                    "input_geodetic": [a, b, c],
                    "enu_m": [round(e, 4), round(n, 4), round(u, 4)],
                    "slant_range_m": round(rng_m, 4),
                    "azimuth_deg": round(az_deg, 4),
                    "elevation_deg": round(el_deg, 4),
                }
            )
        else:
            xyz = ref_xyz + (rot.T @ np.array([a, b, c], dtype=float))
            lon, lat, alt = to_geo.transform(float(xyz[0]), float(xyz[1]), float(xyz[2]))
            results.append({"input_enu_m": [a, b, c], "geodetic_deg_m": [round(lon, 8), round(lat, 8), round(alt, 4)]})

    return json.dumps({"operation": op, "count": len(results), "results": results}, indent=2)
