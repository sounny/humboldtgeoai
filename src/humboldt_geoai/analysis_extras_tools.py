"""ArcPy Spatial Statistics / Spatial Analyst & WhiteboxTools-Parity Toolbox (Offline).

Implements six analytical spatial statistics, linear referencing, and raster tools:
- central_tendency_metrics: Mean center, Weiszfeld median center, central feature, standard distance.
- tabulate_intersection: UTM zone-by-class area overlap & percentage cross-tabulation.
- locate_points_along_route: Linear referencing station measures, offsets, and left/right sides.
- euclidean_distance_raster: Exact two-pass Felzenszwalb-Huttenlocher Euclidean Distance Transform.
- raster_aggregate_resample: Block integer-factor raster aggregation (mean/sum/min/max/median).
- hypsometric_analysis: Hypsometric area-elevation curve, integral, and elevation percentiles.
"""

from __future__ import annotations

import functools
import json
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pyproj import Transformer
from shapely.geometry import LineString, MultiLineString, Point, mapping, shape
from shapely.ops import transform as shapely_transform, unary_union
from shapely.strtree import STRtree

from humboldt_geoai.tool_common import (
    error_json as _error,
    features_of as _features_of,
    round_or_none as _round,
    to_float as _to_float,
    validate_grid as _validate_grid,
)
from humboldt_geoai.validation import detect_utm_epsg, load_geojson_input

__all__ = [
    "central_tendency_metrics",
    "tabulate_intersection",
    "locate_points_along_route",
    "euclidean_distance_raster",
    "raster_aggregate_resample",
    "hypsometric_analysis",
    "register_tools",
]

_ROUND_DIGITS = 6
_CIRCLE_STEPS = 48
_WEISZFELD_ITERS = 64
_WEISZFELD_EPS = 1e-6
_ON_ROUTE_EPS = 1e-3
_EDT_INF = 1e20
_MIN_FACTOR = 2
_MAX_FACTOR = 64
_MIN_BINS = 2
_MAX_BINS = 100
_MIN_METERS = 0.0
_HUNDRED_PCT = 100.0
_PERCENTILES = (10, 25, 50, 75, 90)
_AGG_METHODS = ("mean", "sum", "min", "max", "median")


def _utm_pair(shapes: List[Any]) -> Tuple[int, Transformer, Transformer]:
    combined = unary_union(shapes)
    c = combined.centroid
    epsg = detect_utm_epsg(float(c.y), float(c.x))
    fwd = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    inv = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    return epsg, fwd, inv


def _extract_shapes(geojson_obj: Dict[str, Any]) -> List[Tuple[Any, Dict[str, Any]]]:
    items: List[Tuple[Any, Dict[str, Any]]] = []
    for feat in _features_of(geojson_obj):
        raw_geom = feat.get("geometry")
        if not isinstance(raw_geom, dict):
            continue
        try:
            geom = shape(raw_geom)
        except (ValueError, TypeError):
            continue
        if not geom.is_empty:
            items.append((geom, dict(feat.get("properties") or {})))
    return items


# --- 7. Central Tendency Metrics ---

def _weiszfeld_median(pts: np.ndarray, weights: np.ndarray) -> Tuple[float, float]:
    cur = np.average(pts, axis=0, weights=weights)
    for _ in range(_WEISZFELD_ITERS):
        diffs = pts - cur
        dists = np.hypot(diffs[:, 0], diffs[:, 1])
        zero_mask = dists < _WEISZFELD_EPS
        if np.any(zero_mask):
            idx = int(np.argmax(zero_mask))
            return float(pts[idx, 0]), float(pts[idx, 1])
        inv_d = weights / dists
        nxt = np.sum(pts * inv_d[:, None], axis=0) / np.sum(inv_d)
        if math.hypot(float(nxt[0] - cur[0]), float(nxt[1] - cur[1])) < _WEISZFELD_EPS:
            return float(nxt[0]), float(nxt[1])
        cur = nxt
    return float(cur[0]), float(cur[1])


def _central_feature_index(pts: np.ndarray, weights: np.ndarray) -> int:
    diff_x = pts[:, 0:1] - pts[:, 0:1].T
    diff_y = pts[:, 1:2] - pts[:, 1:2].T
    dist_mat = np.hypot(diff_x, diff_y)
    weighted_sums = dist_mat @ weights
    return int(np.argmin(weighted_sums))


def _group_center_features(
    gkey: str,
    group_rows: List[Tuple[float, float, float, int]],
    inv: Transformer,
    gfield: str,
) -> List[Dict[str, Any]]:
    pts = np.array([[r[0], r[1]] for r in group_rows], dtype=float)
    weights = np.array([r[2] for r in group_rows], dtype=float)
    w_sum = float(np.sum(weights))
    mean_xy = np.sum(pts * weights[:, None], axis=0) / w_sum
    med_x, med_y = _weiszfeld_median(pts, weights)
    cf_local = _central_feature_index(pts, weights)
    cf_src_idx = group_rows[cf_local][3]
    cf_xy = pts[cf_local]
    sq_d = (pts[:, 0] - mean_xy[0]) ** 2 + (pts[:, 1] - mean_xy[1]) ** 2
    std_dist_m = math.sqrt(float(np.sum(weights * sq_d) / w_sum))

    out: List[Dict[str, Any]] = []
    centers = [
        ("mean_center", float(mean_xy[0]), float(mean_xy[1])),
        ("median_center", med_x, med_y),
        ("central_feature", float(cf_xy[0]), float(cf_xy[1])),
    ]
    for kind, ux, uy in centers:
        lon, lat = inv.transform(ux, uy)
        props: Dict[str, Any] = {
            "metric": kind,
            "feature_count": len(group_rows),
            "standard_distance_m": _round(std_dist_m, _ROUND_DIGITS),
        }
        if kind == "central_feature":
            props["source_feature_index"] = cf_src_idx
        if gfield:
            props[gfield] = gkey
        out.append({"type": "Feature", "geometry": mapping(Point(lon, lat)), "properties": props})

    if std_dist_m > 0.0:
        circle_utm = Point(float(mean_xy[0]), float(mean_xy[1])).buffer(std_dist_m, quad_segs=_CIRCLE_STEPS // 4)
        circle_wgs = shapely_transform(inv.transform, circle_utm)
        cprops: Dict[str, Any] = {
            "metric": "standard_distance_circle",
            "feature_count": len(group_rows),
            "standard_distance_m": _round(std_dist_m, _ROUND_DIGITS),
        }
        if gfield:
            cprops[gfield] = gkey
        out.append({"type": "Feature", "geometry": mapping(circle_wgs), "properties": cprops})
    return out


def central_tendency_metrics(
    geojson: Any,
    weight_field: Optional[str] = None,
    group_field: Optional[str] = None,
) -> str:
    """Compute Mean Center, Weiszfeld Median Center, Central Feature, and Standard Distance."""
    try:
        parsed = load_geojson_input(geojson)
    except ValueError as exc:
        return _error(str(exc))

    items = _extract_shapes(parsed)
    if not items:
        return _error("No valid geometries found in GeoJSON input.")
    epsg, fwd, inv = _utm_pair([g for g, _ in items])

    wfield = str(weight_field).strip() if weight_field else ""
    gfield = str(group_field).strip() if group_field else ""
    groups: Dict[str, List[Tuple[float, float, float, int]]] = {}
    for idx, (geom, props) in enumerate(items):
        utm_c = shapely_transform(fwd.transform, geom.centroid)
        weight = 1.0
        if wfield:
            w_val = _to_float(props.get(wfield))
            if w_val is None or w_val <= 0.0:
                continue
            weight = w_val
        gkey = str(props.get(gfield, "UNGROUPED")) if gfield else "ALL"
        groups.setdefault(gkey, []).append((float(utm_c.x), float(utm_c.y), weight, idx))

    if not groups:
        return _error(f"No features had positive numeric weights for '{wfield}'.")
    features: List[Dict[str, Any]] = []
    for gkey, rows in groups.items():
        features.extend(_group_center_features(gkey, rows, inv, gfield))

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": features,
            "properties": {
                "operation": "central_tendency_metrics",
                "utm_epsg": epsg,
                "group_count": len(groups),
                "weight_field": wfield or None,
                "group_field": gfield or None,
            },
        },
        indent=2,
    )


# --- 8. Tabulate Intersection ---

def _extract_poly_groups(
    items: List[Tuple[Any, Dict[str, Any]]],
    field: str,
    fwd: Transformer,
) -> Dict[str, Any]:
    grouped: Dict[str, List[Any]] = {}
    for geom, props in items:
        if geom.geom_type not in ("Polygon", "MultiPolygon"):
            continue
        key = str(props.get(field, "UNASSIGNED"))
        grouped.setdefault(key, []).append(shapely_transform(fwd.transform, geom))
    return {k: unary_union(v) for k, v in grouped.items()}


def _compute_tabulate_rows(zones: Dict[str, Any], classes: Dict[str, Any]) -> List[Dict[str, Any]]:
    class_keys = list(classes.keys())
    class_geoms = [classes[k] for k in class_keys]
    tree = STRtree(class_geoms)
    rows: List[Dict[str, Any]] = []
    for zkey, zgeom in zones.items():
        z_area = float(zgeom.area)
        if z_area <= 0.0:
            continue
        for pos in tree.query(zgeom, predicate="intersects"):
            ckey = class_keys[int(pos)]
            inter_area = float(zgeom.intersection(class_geoms[int(pos)]).area)
            if inter_area <= 0.0:
                continue
            pct = min(_HUNDRED_PCT, (_HUNDRED_PCT * inter_area) / z_area)
            rows.append(
                {
                    "zone": zkey,
                    "class": ckey,
                    "overlap_area_m2": _round(inter_area, _ROUND_DIGITS),
                    "zone_area_m2": _round(z_area, _ROUND_DIGITS),
                    "percent_of_zone": _round(pct, _ROUND_DIGITS),
                }
            )
    rows.sort(key=lambda r: float(r["overlap_area_m2"] or 0.0), reverse=True)
    return rows


def tabulate_intersection(
    zones_geojson: Any,
    classes_geojson: Any,
    zone_field: str,
    class_field: str,
) -> str:
    """Compute cross-tabulated overlap area (m^2 and % of zone) between zone and class polygons."""
    zf = str(zone_field or "").strip()
    cf = str(class_field or "").strip()
    if not zf or not cf:
        return _error("zone_field and class_field must be non-empty property names.")
    try:
        z_parsed = load_geojson_input(zones_geojson)
        c_parsed = load_geojson_input(classes_geojson)
    except ValueError as exc:
        return _error(str(exc))

    z_items = _extract_shapes(z_parsed)
    c_items = _extract_shapes(c_parsed)
    if not z_items or not c_items:
        return _error("Both zones_geojson and classes_geojson must contain valid geometries.")

    epsg, fwd, _inv = _utm_pair([g for g, _ in z_items] + [g for g, _ in c_items])
    zones = _extract_poly_groups(z_items, zf, fwd)
    classes = _extract_poly_groups(c_items, cf, fwd)
    if not zones or not classes:
        return _error("Both zones and classes must contain Polygon or MultiPolygon features.")

    rows = _compute_tabulate_rows(zones, classes)
    return json.dumps(
        {
            "operation": "tabulate_intersection",
            "zone_field": zf,
            "class_field": cf,
            "utm_epsg": epsg,
            "zone_count": len(zones),
            "class_count": len(classes),
            "row_count": len(rows),
            "table": rows,
        },
        indent=2,
    )


# --- 9. Locate Points Along Route (Linear Referencing) ---

def _flatten_routes(items: List[Tuple[Any, Dict[str, Any]]], fwd: Transformer) -> List[Tuple[LineString, float]]:
    parts: List[Tuple[LineString, float]] = []
    cum_len = 0.0
    for geom, _props in items:
        utm_g = shapely_transform(fwd.transform, geom)
        sub_lines = [utm_g] if isinstance(utm_g, LineString) else (
            list(utm_g.geoms) if isinstance(utm_g, MultiLineString) else []
        )
        for line in sub_lines:
            if line.length > 0.0:
                parts.append((line, cum_len))
                cum_len += float(line.length)
    return parts


def _side_of_line(line: LineString, measure_m: float, pt: Point, dist_m: float) -> str:
    if dist_m <= _ON_ROUTE_EPS:
        return "on_route"
    step = min(1.0, line.length * 0.05)
    p0 = line.interpolate(max(0.0, measure_m - step))
    p1 = line.interpolate(min(line.length, measure_m + step))
    vx, vy = p1.x - p0.x, p1.y - p0.y
    cross = vx * (pt.y - p0.y) - vy * (pt.x - p0.x)
    if abs(cross) <= _ON_ROUTE_EPS:
        return "on_route"
    return "left" if cross > 0.0 else "right"


def locate_points_along_route(
    route_geojson: Any,
    points_geojson: Any,
    max_distance_meters: float = 50.0,
) -> str:
    """Locate points along a LineString route with station measure (m), offset, and side."""
    max_dist_f = _to_float(max_distance_meters)
    if max_dist_f is None or max_dist_f <= _MIN_METERS:
        return _error("max_distance_meters must be a positive number.")
    try:
        r_parsed = load_geojson_input(route_geojson)
        p_parsed = load_geojson_input(points_geojson)
    except ValueError as exc:
        return _error(str(exc))

    r_items = _extract_shapes(r_parsed)
    p_items = _extract_shapes(p_parsed)
    if not r_items or not p_items:
        return _error("Both route_geojson and points_geojson must contain valid features.")

    epsg, fwd, _inv = _utm_pair([g for g, _ in r_items] + [g for g, _ in p_items])
    routes = _flatten_routes(r_items, fwd)
    if not routes:
        return _error("route_geojson must contain non-empty LineString or MultiLineString features.")
    total_len_m = sum(float(line.length) for line, _ in routes)

    matched_features: List[Dict[str, Any]] = []
    unmatched = 0
    for feat_idx, (geom, props) in enumerate(p_items):
        pt_utm = shapely_transform(fwd.transform, geom.centroid)
        best: Optional[Tuple[float, LineString, float, float]] = None
        for line, base_m in routes:
            d = float(pt_utm.distance(line))
            if best is None or d < best[0]:
                loc_m = float(line.project(pt_utm))
                best = (d, line, loc_m, base_m + loc_m)
        if best is None or best[0] > max_dist_f:
            unmatched += 1
            continue
        offset_m, line, loc_m, measure_m = best
        out_props = dict(props)
        out_props["feature_index"] = feat_idx
        out_props["measure_m"] = _round(measure_m, _ROUND_DIGITS)
        out_props["offset_meters"] = _round(offset_m, _ROUND_DIGITS)
        out_props["side"] = _side_of_line(line, loc_m, pt_utm, offset_m)
        matched_features.append({"type": "Feature", "geometry": mapping(geom.centroid), "properties": out_props})

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": matched_features,
            "properties": {
                "operation": "locate_points_along_route",
                "utm_epsg": epsg,
                "route_length_m": _round(total_len_m, _ROUND_DIGITS),
                "max_distance_meters": max_dist_f,
                "matched_count": len(matched_features),
                "unmatched_count": unmatched,
            },
        },
        indent=2,
    )


# --- 10. Exact Felzenszwalb-Huttenlocher Euclidean Distance Raster ---

def _edt_1d(f: np.ndarray) -> np.ndarray:
    """Exact squared 1D Euclidean Distance Transform via lower envelope of parabolas."""
    n = len(f)
    v = np.zeros(n, dtype=int)
    z = np.zeros(n + 1, dtype=float)
    k = 0
    z[0] = -_EDT_INF
    z[1] = _EDT_INF
    for q in range(1, n):
        s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k])
        while s <= z[k]:
            k -= 1
            s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k])
        k += 1
        v[k] = q
        z[k] = s
        z[k + 1] = _EDT_INF
    out = np.empty(n, dtype=float)
    k = 0
    for q in range(n):
        while z[k + 1] < q:
            k += 1
        dx = float(q - v[k])
        out[q] = dx * dx + f[v[k]]
    return out


def euclidean_distance_raster(
    grid: Any,
    cell_size_meters: float,
    source_value: float = 1.0,
) -> str:
    """Compute exact 2D Euclidean distance (meters) from cells matching source_value."""
    cell_f = _to_float(cell_size_meters)
    if cell_f is None or cell_f <= _MIN_METERS:
        return _error("cell_size_meters must be a positive number.")
    src_val = _to_float(source_value)
    if src_val is None:
        return _error("source_value must be a finite number.")
    try:
        arr = _validate_grid(grid)
    except ValueError as exc:
        return _error(str(exc))

    src_mask = np.isfinite(arr) & np.isclose(arr, src_val)
    src_count = int(np.sum(src_mask))
    if src_count == 0:
        return _error(f"No grid cells matched source_value={src_val}.")

    rows, cols = arr.shape
    sq_grid = np.where(src_mask, 0.0, _EDT_INF)
    pass1 = np.empty_like(sq_grid)
    for c in range(cols):
        pass1[:, c] = _edt_1d(sq_grid[:, c])
    pass2 = np.empty_like(pass1)
    for r in range(rows):
        pass2[r, :] = _edt_1d(pass1[r, :])
    dist_m = np.sqrt(np.maximum(0.0, pass2)) * cell_f

    return json.dumps(
        {
            "operation": "euclidean_distance_raster",
            "shape": [rows, cols],
            "cell_size_meters": cell_f,
            "source_value": src_val,
            "source_cell_count": src_count,
            "min_distance_m": _round(float(np.min(dist_m)), _ROUND_DIGITS),
            "max_distance_m": _round(float(np.max(dist_m)), _ROUND_DIGITS),
            "mean_distance_m": _round(float(np.mean(dist_m)), _ROUND_DIGITS),
            "distance_grid": np.round(dist_m, 4).tolist(),
        },
        indent=2,
    )


# --- 11. Raster Aggregate Resample ---

def _agg_block_val(finite_vals: np.ndarray, method: str) -> float:
    if method == "mean":
        return float(np.mean(finite_vals))
    if method == "sum":
        return float(np.sum(finite_vals))
    if method == "min":
        return float(np.min(finite_vals))
    if method == "max":
        return float(np.max(finite_vals))
    return float(np.median(finite_vals))


def raster_aggregate_resample(grid: Any, factor: int, method: str = "mean") -> str:
    """Aggregate raster blocks by integer factor using mean/sum/min/max/median."""
    if isinstance(factor, bool) or not isinstance(factor, int) or not (_MIN_FACTOR <= factor <= _MAX_FACTOR):
        return _error(f"factor must be an integer between {_MIN_FACTOR} and {_MAX_FACTOR}.")
    m_norm = str(method or "mean").strip().lower()
    if m_norm not in _AGG_METHODS:
        return _error(f"method must be one of {_AGG_METHODS}.")
    try:
        arr = _validate_grid(grid)
    except ValueError as exc:
        return _error(str(exc))

    rows, cols = arr.shape
    out_r = math.ceil(rows / factor)
    out_c = math.ceil(cols / factor)
    out_grid: List[List[Optional[float]]] = []
    valid_vals: List[float] = []
    for r_idx in range(out_r):
        row_vals: List[Optional[float]] = []
        r0, r1 = r_idx * factor, min(rows, (r_idx + 1) * factor)
        for c_idx in range(out_c):
            c0, c1 = c_idx * factor, min(cols, (c_idx + 1) * factor)
            block = arr[r0:r1, c0:c1]
            finite = block[np.isfinite(block)]
            if finite.size == 0:
                row_vals.append(None)
            else:
                val = _agg_block_val(finite, m_norm)
                valid_vals.append(val)
                row_vals.append(_round(val, _ROUND_DIGITS))
        out_grid.append(row_vals)

    return json.dumps(
        {
            "operation": "raster_aggregate_resample",
            "method": m_norm,
            "factor": factor,
            "input_shape": [rows, cols],
            "output_shape": [out_r, out_c],
            "min_value": _round(min(valid_vals), _ROUND_DIGITS) if valid_vals else None,
            "max_value": _round(max(valid_vals), _ROUND_DIGITS) if valid_vals else None,
            "grid": out_grid,
        },
        indent=2,
    )


# --- 12. Hypsometric Analysis ---

def hypsometric_analysis(grid: Any, bins: int = 10) -> str:
    """Compute hypsometric area-elevation curve, hypsometric integral, and percentiles."""
    if isinstance(bins, bool) or not isinstance(bins, int) or not (_MIN_BINS <= bins <= _MAX_BINS):
        return _error(f"bins must be an integer between {_MIN_BINS} and {_MAX_BINS}.")
    try:
        arr = _validate_grid(grid)
    except ValueError as exc:
        return _error(str(exc))

    vals = arr[np.isfinite(arr)]
    if vals.size == 0:
        return _error("Grid contains no finite elevation values.")

    min_z = float(np.min(vals))
    max_z = float(np.max(vals))
    mean_z = float(np.mean(vals))
    span = max_z - min_z
    integral = ((mean_z - min_z) / span) if span > 0.0 else 0.0

    pcts = {f"p{p}": _round(float(np.percentile(vals, p)), _ROUND_DIGITS) for p in _PERCENTILES}
    curve: List[Dict[str, Any]] = []
    total_n = float(vals.size)
    for b in range(bins + 1):
        rel_h = b / bins
        thresh = min_z + rel_h * span
        rel_area = float(np.sum(vals >= thresh)) / total_n
        curve.append(
            {
                "relative_elevation": _round(rel_h, _ROUND_DIGITS),
                "elevation": _round(thresh, _ROUND_DIGITS),
                "relative_area": _round(rel_area, _ROUND_DIGITS),
            }
        )

    return json.dumps(
        {
            "operation": "hypsometric_analysis",
            "valid_cell_count": int(vals.size),
            "min_elevation": _round(min_z, _ROUND_DIGITS),
            "max_elevation": _round(max_z, _ROUND_DIGITS),
            "mean_elevation": _round(mean_z, _ROUND_DIGITS),
            "hypsometric_integral": _round(integral, _ROUND_DIGITS),
            "percentiles": pcts,
            "bins": bins,
            "hypsometric_curve": curve,
        },
        indent=2,
    )


def _prop(kind: str, description: str) -> Dict[str, Any]:
    return {"type": kind, "description": description}


_GJ = _prop("string", "GeoJSON FeatureCollection/Feature, file path, or @layer handle.")
_CASTS = {"integer": int, "number": float, "boolean": bool, "string": str, "array": list}


def _dispatch(func: Any, properties: Dict[str, Any], required: List[str], args: Dict[str, Any]) -> str:
    missing = [name for name in required if args.get(name) is None]
    if missing:
        return _error(f"Missing required argument(s): {', '.join(missing)}.")
    try:
        kwargs: Dict[str, Any] = {}
        for key, val in args.items():
            if key not in properties or val is None:
                continue
            ptype = properties[key].get("type")
            if ptype == "array" and isinstance(val, str):
                kwargs[key] = json.loads(val)
            elif ptype in _CASTS:
                kwargs[key] = _CASTS[ptype](val)
            else:
                kwargs[key] = val
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        return _error(f"Invalid argument value: {exc}")
    return func(**kwargs)


def _tool_specs() -> List[Tuple[str, Any, str, Dict[str, Any], List[str]]]:
    return [
        (
            "central_tendency_metrics",
            central_tendency_metrics,
            "Compute Mean Center, Weiszfeld Median Center, Central Feature, and Standard Distance polygon.",
            {
                "geojson": _GJ,
                "weight_field": _prop("string", "Optional numeric property field used to weight points."),
                "group_field": _prop("string", "Optional property field to summarize separately per group."),
            },
            ["geojson"],
        ),
        (
            "tabulate_intersection",
            tabulate_intersection,
            "Compute cross-tabulated overlap area (m^2 and % of zone) between zone and class polygons.",
            {
                "zones_geojson": _GJ,
                "classes_geojson": _GJ,
                "zone_field": _prop("string", "Property field identifying zone polygons."),
                "class_field": _prop("string", "Property field identifying class polygons."),
            },
            ["zones_geojson", "classes_geojson", "zone_field", "class_field"],
        ),
        (
            "locate_points_along_route",
            locate_points_along_route,
            "Locate points along a route LineString with linear station measure (m), offset, and side.",
            {
                "route_geojson": _GJ,
                "points_geojson": _GJ,
                "max_distance_meters": _prop("number", "Search tolerance perpendicular to route (default 50 m)."),
            },
            ["route_geojson", "points_geojson"],
        ),
        (
            "euclidean_distance_raster",
            euclidean_distance_raster,
            "Compute exact 2D Euclidean Distance Transform raster (meters) from source cells.",
            {
                "grid": {"type": "array", "description": "2D numeric raster grid."},
                "cell_size_meters": _prop("number", "Grid cell resolution in meters."),
                "source_value": _prop("number", "Value identifying source cells (default 1)."),
            },
            ["grid", "cell_size_meters"],
        ),
        (
            "raster_aggregate_resample",
            raster_aggregate_resample,
            "Downsample a 2D raster grid by integer factor using mean, sum, min, max, or median.",
            {
                "grid": {"type": "array", "description": "2D numeric raster grid."},
                "factor": _prop("integer", "Integer block aggregation factor (2-64)."),
                "method": {
                    "type": "string",
                    "enum": list(_AGG_METHODS),
                    "description": "Aggregation method (mean/sum/min/max/median).",
                },
            },
            ["grid", "factor"],
        ),
        (
            "hypsometric_analysis",
            hypsometric_analysis,
            "Compute hypsometric area-elevation curve, hypsometric integral, and elevation percentiles.",
            {
                "grid": {"type": "array", "description": "2D elevation grid (DEM)."},
                "bins": _prop("integer", "Number of normalized elevation bins (2-100, default 10)."),
            },
            ["grid"],
        ),
    ]


def register_tools(registry: Any) -> None:
    """Register the 6 spatial statistics, linear referencing, and raster tools."""
    for name, func, description, properties, required in _tool_specs():
        schema = {"type": "object", "properties": properties, "required": required}
        handler = functools.partial(_dispatch, func, properties, required)
        registry.register_tool(name=name, description=description, parameters=schema, handler=handler)
