"""Professional Vector Geoprocessing, Topology, Network & Reporting Toolbox (Offline).

Implements six zero-new-dependency (stdlib + NumPy + Shapely + PyProj) GIS tools:
- create_fishnet_and_graticule: Metric UTM rectangular fishnet grids and WGS84 lat/lon graticules.
- polygon_to_centerline_and_skeleton: Voronoi medial-axis skeleton and diameter centerline extraction.
- spatial_index_join_nearest_k: STRtree-indexed k-nearest-neighbor spatial join with geodesic metrics.
- split_polygon_by_lines: Topological polygon splitting by intersecting line cutters with area shares.
- calculate_service_area_isochrone_network: Offline Dijkstra network service areas and isochrone bands.
- generate_spatial_report_markdown: Structured Markdown spatial intelligence report generator.

All outputs derive strictly from caller-supplied geometries and attributes. Nothing is fabricated.
"""

from __future__ import annotations

import functools
import heapq
import json
import math
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import shapely
from pyproj import Geod, Transformer
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiLineString,
    MultiPoint,
    MultiPolygon,
    Point,
    Polygon,
    box,
    mapping,
    shape,
)
from shapely.ops import linemerge, nearest_points, polygonize, substring, transform as shapely_transform, unary_union
from shapely.strtree import STRtree

from humboldt_geoai.tool_common import (
    error_json as _error,
    features_of as _features_of,
    geodesic_polygon_area_m2 as _geodesic_polygon_area_m2,
    json_safe as _json_safe,
    round_or_none as _round,
    to_float as _to_float,
)
from humboldt_geoai.validation import detect_utm_epsg, is_valid_lat_lon, load_geojson_input

__all__ = [
    "create_fishnet_and_graticule",
    "polygon_to_centerline_and_skeleton",
    "spatial_index_join_nearest_k",
    "split_polygon_by_lines",
    "calculate_service_area_isochrone_network",
    "generate_spatial_report_markdown",
    "register_geoprocessing_pro_tools",
]

_EPS = 1e-9
_ROUND_DIGITS = 6
_COORD_DIGITS = 7
_SQ_M_PER_SQ_KM = 1_000_000.0
_METERS_PER_KM = 1000.0
_MINUTES_PER_HOUR = 60.0
_PERCENT_SCALE = 100.0
_HALF = 0.5
_MIN_GRID_CELLS = 1
_DEFAULT_GRID_DIM = 10
_MAX_GRID_CELLS = 5000
_MAX_GRID_AXIS = 250
_BBOX_LEN = 4
_MIN_LINE_COORDS = 2
_JUNCTION_DEGREE = 3
_CLOSED_RECT_COORDS = 5
_MAX_BOUNDARY_PTS = 1500
_MIN_BOUNDARY_PTS = 24
_VORONOI_PAD_FACTOR = 4.0
_VORONOI_MIN_PAD_M = 10.0
_DEFAULT_K = 1
_MAX_K = 50
_SEARCH_GROWTH = 2.0
_INITIAL_RADIUS_MIN_M = 50.0
_DEFAULT_WALK_KMH = 4.8
_DEFAULT_SNAP_TOL_M = 50.0
_DEFAULT_SERVICE_BUFFER_M = 40.0
_MAX_REPORT_CATEGORIES = 20
_DEFAULT_TOP_VALUES = 5
_MIN_SAMPLE_STD = 2
_FISHNET_MODES = ("fishnet_polygons", "fishnet_lines", "graticule_lines", "graticule_polygons")
_SKELETON_MODES = ("both", "centerline", "skeleton")
_COST_UNITS = ("meters", "minutes")
_SERVICE_POLY_METHODS = ("edge_buffer", "convex_hull", "concave_hull")
_CASTS = {"integer": int, "number": float, "boolean": bool, "string": str, "array": list}
_GEOD = Geod(ellps="WGS84")


def _extract_valid_shapes(geojson_obj: Dict[str, Any]) -> List[Tuple[Any, Dict[str, Any]]]:
    items: List[Tuple[Any, Dict[str, Any]]] = []
    for feat in _features_of(geojson_obj):
        raw_geom = feat.get("geometry")
        if not isinstance(raw_geom, dict):
            continue
        try:
            geom = shape(raw_geom)
        except (ValueError, TypeError):
            continue
        if geom.is_empty:
            continue
        items.append((geom, dict(feat.get("properties") or {})))
    return items


def _utm_pair(geoms: Sequence[Any]) -> Tuple[int, Transformer, Transformer]:
    pts = [(float(g.centroid.y), float(g.centroid.x)) for g in geoms if not g.is_empty]
    lat = float(np.mean([p[0] for p in pts])) if pts else 0.0
    lon = float(np.mean([p[1] for p in pts])) if pts else 0.0
    epsg = detect_utm_epsg(lat, lon)
    fwd = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    inv = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    return epsg, fwd, inv


def _geodesic_length_m(geom: Any) -> float:
    if geom.is_empty:
        return 0.0
    if isinstance(geom, (LineString, MultiLineString)):
        return abs(float(_GEOD.geometry_length(geom)))
    if isinstance(geom, (Polygon, MultiPolygon)):
        return abs(float(_GEOD.geometry_length(geom.boundary)))
    if isinstance(geom, GeometryCollection):
        return sum(_geodesic_length_m(sub) for sub in geom.geoms)
    return 0.0


def _collect_polygons(items: Sequence[Tuple[Any, Dict[str, Any]]]) -> List[Tuple[Polygon, Dict[str, Any]]]:
    polys: List[Tuple[Polygon, Dict[str, Any]]] = []
    for geom, props in items:
        if isinstance(geom, Polygon):
            polys.append((geom, props))
        elif isinstance(geom, MultiPolygon):
            for part in geom.geoms:
                if not part.is_empty:
                    polys.append((part, props))
    return polys


def _collect_lines(items: Sequence[Tuple[Any, Dict[str, Any]]]) -> List[Tuple[LineString, Dict[str, Any]]]:
    lines: List[Tuple[LineString, Dict[str, Any]]] = []
    for geom, props in items:
        if isinstance(geom, LineString) and len(geom.coords) >= _MIN_LINE_COORDS:
            lines.append((geom, props))
        elif isinstance(geom, MultiLineString):
            for part in geom.geoms:
                if len(part.coords) >= _MIN_LINE_COORDS:
                    lines.append((part, props))
    return lines


def _format_coord_label(value: float, is_lat: bool) -> str:
    hemi = ("N" if value >= 0 else "S") if is_lat else ("E" if value >= 0 else "W")
    return f"{abs(value):.4f} {hemi}"


# ---------------------------------------------------------------------------
# 1. create_fishnet_and_graticule
# ---------------------------------------------------------------------------


def _resolve_bbox(bbox: Optional[Sequence[float]], geojson: Any) -> Tuple[float, float, float, float]:
    if bbox is not None:
        if not isinstance(bbox, (list, tuple)) or len(bbox) != _BBOX_LEN:
            raise ValueError("bbox must be a 4-element list [min_lon, min_lat, max_lon, max_lat].")
        vals = [_to_float(v) for v in bbox]
        if any(v is None for v in vals):
            raise ValueError("bbox elements must be finite numbers.")
        min_lon, min_lat, max_lon, max_lat = (float(v) for v in vals if v is not None)
    elif geojson is not None:
        parsed = load_geojson_input(geojson)
        items = _extract_valid_shapes(parsed)
        if not items:
            raise ValueError("No valid geometries found in geojson to derive bbox.")
        min_lon, min_lat, max_lon, max_lat = unary_union([g for g, _ in items]).bounds
    else:
        raise ValueError("Provide either bbox or geojson.")

    if not (is_valid_lat_lon(min_lat, min_lon) and is_valid_lat_lon(max_lat, max_lon)):
        raise ValueError("bbox coordinates are out of WGS84 bounds.")
    if min_lon >= max_lon or min_lat >= max_lat:
        raise ValueError("bbox must satisfy min_lon < max_lon and min_lat < max_lat.")
    return min_lon, min_lat, max_lon, max_lat


def _axis_steps(span: float, count: Optional[int], step: Optional[float], label: str) -> Tuple[int, float]:
    if step is not None:
        step_f = _to_float(step)
        if step_f is None or step_f <= _EPS:
            raise ValueError(f"{label} step must be a positive finite number.")
        n = max(_MIN_GRID_CELLS, int(math.ceil(span / step_f)))
        return n, step_f
    if count is not None:
        if isinstance(count, bool) or int(count) < _MIN_GRID_CELLS or int(count) > _MAX_GRID_AXIS:
            raise ValueError(f"rows/cols must be between {_MIN_GRID_CELLS} and {_MAX_GRID_AXIS}.")
        n = int(count)
        return n, span / n
    return _DEFAULT_GRID_DIM, span / _DEFAULT_GRID_DIM


def _build_fishnet(
    bounds_wgs: Tuple[float, float, float, float],
    mode: str,
    rows: Optional[int],
    cols: Optional[int],
    cell_width_m: Optional[float],
    cell_height_m: Optional[float],
    include_centroids: bool,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    min_lon, min_lat, max_lon, max_lat = bounds_wgs
    epsg = detect_utm_epsg((min_lat + max_lat) * _HALF, (min_lon + max_lon) * _HALF)
    fwd = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    inv = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)

    ux0, uy0, ux1, uy1 = shapely_transform(fwd.transform, box(min_lon, min_lat, max_lon, max_lat)).bounds
    w_span = max(1.0, ux1 - ux0)
    h_span = max(1.0, uy1 - uy0)
    ch_arg = cell_height_m if cell_height_m is not None else cell_width_m
    n_cols, dx = _axis_steps(w_span, cols, cell_width_m, "cell_width_m")
    n_rows, dy = _axis_steps(h_span, rows, ch_arg, "cell_height_m")
    if n_rows * n_cols > _MAX_GRID_CELLS:
        raise ValueError(f"Grid cell count {n_rows * n_cols} exceeds limit {_MAX_GRID_CELLS}.")

    features: List[Dict[str, Any]] = []
    if mode == "fishnet_polygons":
        for r in range(n_rows):
            y_top = uy1 - r * dy
            y_bot = y_top - dy
            for c in range(n_cols):
                x_left = ux0 + c * dx
                x_right = x_left + dx
                cell_utm = box(x_left, y_bot, x_right, y_top)
                cell_wgs = shapely_transform(inv.transform, cell_utm)
                cen_lon, cen_lat = inv.transform((x_left + x_right) * _HALF, (y_bot + y_top) * _HALF)
                cid = f"R{r + 1:03d}_C{c + 1:03d}"
                props = {
                    "role": "cell",
                    "cell_id": cid,
                    "row": r,
                    "col": c,
                    "centroid_lon": _round(cen_lon, _COORD_DIGITS),
                    "centroid_lat": _round(cen_lat, _COORD_DIGITS),
                    "area_km2": _round(_geodesic_polygon_area_m2(_GEOD, cell_wgs) / _SQ_M_PER_SQ_KM, _ROUND_DIGITS),
                }
                features.append({"type": "Feature", "geometry": mapping(cell_wgs), "properties": props})
                if include_centroids:
                    features.append(
                        {
                            "type": "Feature",
                            "geometry": mapping(Point(round(cen_lon, _COORD_DIGITS), round(cen_lat, _COORD_DIGITS))),
                            "properties": {"role": "centroid", "cell_id": cid, "row": r, "col": c},
                        }
                    )
    else:
        x_end = ux0 + n_cols * dx
        y_bot_all = uy1 - n_rows * dy
        for r in range(n_rows + 1):
            y_val = uy1 - r * dy
            line_wgs = shapely_transform(inv.transform, LineString([(ux0, y_val), (x_end, y_val)]))
            features.append(
                {
                    "type": "Feature",
                    "geometry": mapping(line_wgs),
                    "properties": {"role": "grid_line", "orientation": "horizontal", "index": r},
                }
            )
        for c in range(n_cols + 1):
            x_val = ux0 + c * dx
            line_wgs = shapely_transform(inv.transform, LineString([(x_val, y_bot_all), (x_val, uy1)]))
            features.append(
                {
                    "type": "Feature",
                    "geometry": mapping(line_wgs),
                    "properties": {"role": "grid_line", "orientation": "vertical", "index": c},
                }
            )

    summary = {
        "operation": "create_fishnet_and_graticule",
        "mode": mode,
        "utm_epsg": epsg,
        "rows": n_rows,
        "cols": n_cols,
        "cell_width_m": _round(dx, 3),
        "cell_height_m": _round(dy, 3),
        "feature_count": len(features),
    }
    return features, summary


def _build_graticule(
    bounds_wgs: Tuple[float, float, float, float],
    mode: str,
    rows: Optional[int],
    cols: Optional[int],
    step_lon_deg: Optional[float],
    step_lat_deg: Optional[float],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    min_lon, min_lat, max_lon, max_lat = bounds_wgs
    lat_step_arg = step_lat_deg if step_lat_deg is not None else step_lon_deg
    n_cols, dlon = _axis_steps(max_lon - min_lon, cols, step_lon_deg, "step_lon_deg")
    n_rows, dlat = _axis_steps(max_lat - min_lat, rows, lat_step_arg, "step_lat_deg")
    if n_rows * n_cols > _MAX_GRID_CELLS:
        raise ValueError(f"Graticule cell count {n_rows * n_cols} exceeds limit {_MAX_GRID_CELLS}.")

    features: List[Dict[str, Any]] = []
    if mode == "graticule_lines":
        top_lat = min(90.0, min_lat + n_rows * dlat)
        right_lon = min(180.0, min_lon + n_cols * dlon)
        for r in range(n_rows + 1):
            lat = min(90.0, min_lat + r * dlat)
            features.append(
                {
                    "type": "Feature",
                    "geometry": mapping(LineString([(min_lon, lat), (right_lon, lat)])),
                    "properties": {
                        "role": "parallel",
                        "latitude_deg": _round(lat, _COORD_DIGITS),
                        "label": _format_coord_label(lat, True),
                    },
                }
            )
        for c in range(n_cols + 1):
            lon = min(180.0, min_lon + c * dlon)
            features.append(
                {
                    "type": "Feature",
                    "geometry": mapping(LineString([(lon, min_lat), (lon, top_lat)])),
                    "properties": {
                        "role": "meridian",
                        "longitude_deg": _round(lon, _COORD_DIGITS),
                        "label": _format_coord_label(lon, False),
                    },
                }
            )
    else:
        for r in range(n_rows):
            lat0 = min_lat + r * dlat
            lat1 = min(90.0, lat0 + dlat)
            for c in range(n_cols):
                lon0 = min_lon + c * dlon
                lon1 = min(180.0, lon0 + dlon)
                cell = box(lon0, lat0, lon1, lat1)
                cid = f"G{r + 1:03d}_{c + 1:03d}"
                features.append(
                    {
                        "type": "Feature",
                        "geometry": mapping(cell),
                        "properties": {
                            "role": "graticule_cell",
                            "cell_id": cid,
                            "row": r,
                            "col": c,
                            "label": (
                            f"{_format_coord_label((lat0 + lat1) * _HALF, True)}, "
                            f"{_format_coord_label((lon0 + lon1) * _HALF, False)}"
                        ),
                            "area_km2": _round(_geodesic_polygon_area_m2(_GEOD, cell) / _SQ_M_PER_SQ_KM, _ROUND_DIGITS),
                        },
                    }
                )

    summary = {
        "operation": "create_fishnet_and_graticule",
        "mode": mode,
        "rows": n_rows,
        "cols": n_cols,
        "step_lon_deg": _round(dlon, _COORD_DIGITS),
        "step_lat_deg": _round(dlat, _COORD_DIGITS),
        "feature_count": len(features),
    }
    return features, summary


def create_fishnet_and_graticule(
    bbox: Optional[Sequence[float]] = None,
    geojson: Optional[Any] = None,
    mode: str = "fishnet_polygons",
    rows: Optional[int] = None,
    cols: Optional[int] = None,
    cell_width_m: Optional[float] = None,
    cell_height_m: Optional[float] = None,
    **options: Any,
) -> str:
    """Generate a projected UTM fishnet grid or WGS84 geographic graticule over a bbox or @layer."""
    allowed_opts = {"step_lon_deg", "step_lat_deg", "include_centroids"}
    unknown = set(options) - allowed_opts
    if unknown:
        raise TypeError(f"Unexpected keyword argument(s): {', '.join(sorted(unknown))}")
    step_lon_deg = options.get("step_lon_deg")
    step_lat_deg = options.get("step_lat_deg")
    include_centroids = bool(options.get("include_centroids", False))

    mode_norm = str(mode or "fishnet_polygons").strip().lower()
    if mode_norm not in _FISHNET_MODES:
        return _error(f"mode must be one of {_FISHNET_MODES}.")
    try:
        bounds_wgs = _resolve_bbox(bbox, geojson)
        if mode_norm.startswith("fishnet"):
            features, summary = _build_fishnet(
                bounds_wgs, mode_norm, rows, cols, cell_width_m, cell_height_m, bool(include_centroids)
            )
        else:
            features, summary = _build_graticule(bounds_wgs, mode_norm, rows, cols, step_lon_deg, step_lat_deg)
    except ValueError as exc:
        return _error(str(exc))

    summary["bbox"] = [round(v, _COORD_DIGITS) for v in bounds_wgs]
    return json.dumps({"type": "FeatureCollection", "features": features, "properties": summary}, indent=2)


# ---------------------------------------------------------------------------
# 2. polygon_to_centerline_and_skeleton
# ---------------------------------------------------------------------------


def _sample_polygon_boundary(
    poly_utm: Polygon, densify_meters: Optional[float]
) -> Tuple[List[Tuple[float, float]], float]:
    perim = float(poly_utm.length)
    area = float(poly_utm.area)
    if densify_meters is not None:
        step = float(densify_meters)
    else:
        est_width = (2.0 * area / perim) if perim > _EPS else math.sqrt(max(area, 1.0))
        auto_step = min(perim / 80.0, est_width * 0.35)
        step = max(0.5, auto_step)
    min_step_for_cap = perim / float(_MAX_BOUNDARY_PTS)
    step = max(step, min_step_for_cap, _EPS)

    pts: List[Tuple[float, float]] = []
    seen = set()
    rings = [poly_utm.exterior] + list(poly_utm.interiors)
    for ring in rings:
        dense = ring.segmentize(step)
        coords = list(dense.coords[:-1])
        if len(coords) < _MIN_BOUNDARY_PTS and ring is poly_utm.exterior:
            sub_step = max(ring.length / float(_MIN_BOUNDARY_PTS), _EPS)
            coords = list(ring.segmentize(sub_step).coords[:-1])
        for x, y in coords:
            key = (round(float(x), 4), round(float(y), 4))
            if key not in seen:
                seen.add(key)
                pts.append((float(x), float(y)))
    return pts, step


def _build_skeleton_graph(
    poly_utm: Polygon, step_m: float, pts: List[Tuple[float, float]]
) -> Tuple[Dict[Tuple[float, float], List[Tuple[Tuple[float, float], float]]], List[LineString]]:
    pad = max(_VORONOI_MIN_PAD_M, step_m * _VORONOI_PAD_FACTOR)
    vor = shapely.voronoi_polygons(MultiPoint(pts), extend_to=poly_utm.envelope.buffer(pad), only_edges=True)
    raw_edges = [vor] if isinstance(vor, LineString) else list(getattr(vor, "geoms", []))
    adj: Dict[Tuple[float, float], List[Tuple[Tuple[float, float], float]]] = {}
    kept_lines: List[LineString] = []
    for edge in raw_edges:
        if not isinstance(edge, LineString) or edge.length <= _EPS:
            continue
        p0 = (round(float(edge.coords[0][0]), 4), round(float(edge.coords[0][1]), 4))
        p1 = (round(float(edge.coords[-1][0]), 4), round(float(edge.coords[-1][1]), 4))
        if p0 == p1:
            continue
        mid = edge.interpolate(_HALF, normalized=True)
        if poly_utm.contains(Point(p0)) and poly_utm.contains(Point(p1)) and poly_utm.contains(mid):
            w = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            adj.setdefault(p0, []).append((p1, w))
            adj.setdefault(p1, []).append((p0, w))
            kept_lines.append(LineString([p0, p1]))
    return adj, kept_lines


def _trace_leaf_branch(
    pruned: Dict[Tuple[float, float], List[Tuple[Tuple[float, float], float]]],
    leaf: Tuple[float, float],
) -> Tuple[List[Tuple[float, float]], Optional[Tuple[float, float]], float]:
    """Trace a degree-1 leaf chain through degree-2 nodes until a junction (deg >= 3) or dead end."""
    branch_nodes = [leaf]
    prev = leaf
    cur, total_len = pruned[leaf][0]
    while True:
        nbrs = pruned.get(cur, [])
        if len(nbrs) != 2:
            return branch_nodes, cur, total_len
        branch_nodes.append(cur)
        nxt, w = nbrs[0] if nbrs[1][0] == prev else nbrs[1]
        prev, cur = cur, nxt
        total_len += w


def _prune_graph_spurs(
    adj: Dict[Tuple[float, float], List[Tuple[Tuple[float, float], float]]],
    min_spur_m: float,
) -> Dict[Tuple[float, float], List[Tuple[Tuple[float, float], float]]]:
    """Remove leaf-to-junction spurs whose total branch length is shorter than min_spur_m."""
    if min_spur_m <= _EPS:
        return adj
    pruned: Dict[Tuple[float, float], List[Tuple[Tuple[float, float], float]]] = {
        k: list(v) for k, v in adj.items()
    }
    while True:
        candidates: List[Tuple[float, List[Tuple[float, float]], Tuple[float, float]]] = []
        for node, nbrs in pruned.items():
            if len(nbrs) == 1:
                branch, junction, total_len = _trace_leaf_branch(pruned, node)
                if (
                    junction is not None
                    and len(pruned.get(junction, [])) >= _JUNCTION_DEGREE
                    and total_len < min_spur_m
                ):
                    candidates.append((total_len, branch, junction))
        if not candidates:
            break
        # Prune the shortest qualifying spur first so a junction never loses all branches at once
        candidates.sort(key=lambda item: item[0])
        _, branch, junction = candidates[0]
        last_on_branch = branch[-1]
        for bnode in branch:
            pruned.pop(bnode, None)
        pruned[junction] = [(n, wt) for n, wt in pruned.get(junction, []) if n != last_on_branch]
    return {k: v for k, v in pruned.items() if v}


def _dijkstra_farthest(
    adj: Dict[Tuple[float, float], List[Tuple[Tuple[float, float], float]]],
    start: Tuple[float, float],
) -> Tuple[Tuple[float, float], float, Dict[Tuple[float, float], Optional[Tuple[float, float]]]]:
    dist: Dict[Tuple[float, float], float] = {start: 0.0}
    parent: Dict[Tuple[float, float], Optional[Tuple[float, float]]] = {start: None}
    heap: List[Tuple[float, Tuple[float, float]]] = [(0.0, start)]
    farthest_node = start
    farthest_dist = 0.0
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u] + _EPS:
            continue
        if d > farthest_dist:
            farthest_dist = d
            farthest_node = u
        for v, w in adj.get(u, []):
            cand = d + w
            if cand < dist.get(v, math.inf) - _EPS:
                dist[v] = cand
                parent[v] = u
                heapq.heappush(heap, (cand, v))
    return farthest_node, farthest_dist, parent


def _largest_component_adj(
    adj: Dict[Tuple[float, float], List[Tuple[Tuple[float, float], float]]]
) -> Dict[Tuple[float, float], List[Tuple[Tuple[float, float], float]]]:
    visited = set()
    best_comp: set = set()
    best_weight = -1.0
    for start in adj:
        if start in visited:
            continue
        stack = [start]
        comp = {start}
        visited.add(start)
        comp_weight = 0.0
        while stack:
            u = stack.pop()
            for v, w in adj.get(u, []):
                comp_weight += w
                if v not in visited:
                    visited.add(v)
                    comp.add(v)
                    stack.append(v)
        if comp_weight > best_weight:
            best_weight = comp_weight
            best_comp = comp
    return {k: v for k, v in adj.items() if k in best_comp}


def _extract_diameter_centerline(
    adj: Dict[Tuple[float, float], List[Tuple[Tuple[float, float], float]]]
) -> Optional[LineString]:
    if not adj:
        return None
    main_adj = _largest_component_adj(adj)
    leaves = [n for n, nbrs in main_adj.items() if len(nbrs) == 1]
    seed = leaves[0] if leaves else next(iter(main_adj))
    u, _, _ = _dijkstra_farthest(main_adj, seed)
    v, _, parent = _dijkstra_farthest(main_adj, u)
    coords: List[Tuple[float, float]] = []
    cur: Optional[Tuple[float, float]] = v
    while cur is not None:
        coords.append(cur)
        cur = parent.get(cur)
    coords.reverse()
    if len(coords) < _MIN_LINE_COORDS:
        return None
    return LineString(coords)


def _fallback_major_axis(poly_utm: Polygon) -> Optional[LineString]:
    """Extract major axis chord via minimum rotated rectangle when Voronoi medial axis collapses to a point."""
    mrr = poly_utm.minimum_rotated_rectangle
    if not isinstance(mrr, Polygon) or len(mrr.exterior.coords) < _CLOSED_RECT_COORDS:
        return None
    coords = list(mrr.exterior.coords)
    e1 = math.hypot(coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
    e2 = math.hypot(coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
    if e1 >= e2:
        p0 = ((coords[0][0] + coords[3][0]) * _HALF, (coords[0][1] + coords[3][1]) * _HALF)
        p1 = ((coords[1][0] + coords[2][0]) * _HALF, (coords[1][1] + coords[2][1]) * _HALF)
    else:
        p0 = ((coords[0][0] + coords[1][0]) * _HALF, (coords[0][1] + coords[1][1]) * _HALF)
        p1 = ((coords[3][0] + coords[2][0]) * _HALF, (coords[3][1] + coords[2][1]) * _HALF)
    clipped = LineString([p0, p1]).intersection(poly_utm)
    if isinstance(clipped, LineString) and clipped.length > _EPS:
        return clipped
    if isinstance(clipped, MultiLineString) and bool(clipped.geoms):
        return max(clipped.geoms, key=lambda g: g.length)
    return None


def polygon_to_centerline_and_skeleton(
    geojson: Any,
    output_mode: str = "both",
    densify_meters: Optional[float] = None,
    prune_spurs_meters: float = 0.0,
    simplify_meters: float = 0.0,
) -> str:
    """Extract Voronoi medial-axis skeleton and primary diameter centerline from Polygon features."""
    mode = str(output_mode or "both").strip().lower()
    if mode not in _SKELETON_MODES:
        return _error(f"output_mode must be one of {_SKELETON_MODES}.")
    if densify_meters is not None:
        dm = _to_float(densify_meters)
        if dm is None or dm <= _EPS:
            return _error("densify_meters must be a positive number.")
        densify_meters = dm
    prune_f = _to_float(prune_spurs_meters)
    simp_f = _to_float(simplify_meters)
    if prune_f is None or prune_f < 0.0:
        return _error("prune_spurs_meters must be non-negative.")
    if simp_f is None or simp_f < 0.0:
        return _error("simplify_meters must be non-negative.")

    try:
        parsed = load_geojson_input(geojson)
    except ValueError as exc:
        return _error(str(exc))

    polys = _collect_polygons(_extract_valid_shapes(parsed))
    if not polys:
        return _error("No Polygon or MultiPolygon features found in GeoJSON input.")

    epsg, fwd, inv = _utm_pair([p for p, _ in polys])
    out_features: List[Dict[str, Any]] = []
    for idx, (poly_wgs, props) in enumerate(polys):
        poly_utm = shapely_transform(fwd.transform, poly_wgs)
        if poly_utm.area <= _EPS:
            continue
        pts, step_m = _sample_polygon_boundary(poly_utm, densify_meters)
        adj, _ = _build_skeleton_graph(poly_utm, step_m, pts)
        adj = _prune_graph_spurs(adj, prune_f)

        centerline_utm = _extract_diameter_centerline(adj) if adj else _fallback_major_axis(poly_utm)
        if centerline_utm is None or centerline_utm.length <= _EPS:
            continue
        if simp_f > 0.0:
            centerline_utm = centerline_utm.simplify(simp_f, preserve_topology=False)

        if adj:
            widths = [2.0 * float(poly_utm.boundary.distance(Point(pt))) for pt in adj.keys()]
            mean_width = float(np.mean(widths)) if widths else 0.0
            max_width = float(np.max(widths)) if widths else 0.0
            branch_nodes = sum(1 for nbrs in adj.values() if len(nbrs) >= _JUNCTION_DEGREE)
            leaf_nodes = sum(1 for nbrs in adj.values() if len(nbrs) == 1)
        else:
            mean_width = float(poly_utm.area / max(float(centerline_utm.length), _EPS))
            max_width = mean_width
            branch_nodes = 0
            leaf_nodes = 2

        if mode in ("both", "centerline") and centerline_utm.length > _EPS:
            cl_wgs = shapely_transform(inv.transform, centerline_utm)
            cprops = dict(props)
            cprops.update(
                {
                    "role": "centerline",
                    "source_polygon_index": idx,
                    "centerline_length_m": _round(float(centerline_utm.length), 3),
                    "mean_width_m": _round(mean_width, 3),
                    "max_width_m": _round(max_width, 3),
                    "polygon_area_km2": _round(poly_utm.area / _SQ_M_PER_SQ_KM, _ROUND_DIGITS),
                }
            )
            out_features.append({"type": "Feature", "geometry": mapping(cl_wgs), "properties": cprops})

        if mode in ("both", "skeleton"):
            pruned_edges = [
                LineString([u, v])
                for u, nbrs in adj.items()
                for v, _ in nbrs
                if u < v
            ]
            if not pruned_edges:
                pruned_edges = [centerline_utm]
            merged_skel = linemerge(pruned_edges)
            if simp_f > 0.0:
                merged_skel = merged_skel.simplify(simp_f, preserve_topology=False)
            skel_wgs = shapely_transform(inv.transform, merged_skel)
            sprops = dict(props)
            sprops.update(
                {
                    "role": "skeleton",
                    "source_polygon_index": idx,
                    "skeleton_length_m": _round(float(merged_skel.length), 3),
                    "branch_nodes": branch_nodes,
                    "leaf_nodes": leaf_nodes,
                    "edge_count": len(pruned_edges),
                }
            )
            out_features.append({"type": "Feature", "geometry": mapping(skel_wgs), "properties": sprops})

    if not out_features:
        return _error("Failed to extract internal skeleton for the provided polygon geometries.")

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": out_features,
            "properties": {
                "operation": "polygon_to_centerline_and_skeleton",
                "output_mode": mode,
                "utm_epsg": epsg,
                "polygon_count": len(polys),
                "feature_count": len(out_features),
            },
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# 3. spatial_index_join_nearest_k
# ---------------------------------------------------------------------------


def _query_k_nearest_indices(
    tree: STRtree,
    target_utm: Any,
    join_utms: Sequence[Any],
    k: int,
    max_dist_m: Optional[float],
    max_span_m: float,
) -> List[Tuple[int, float]]:
    if not join_utms:
        return []
    nearest_idx = int(tree.nearest(target_utm))
    d0 = float(target_utm.distance(join_utms[nearest_idx]))
    if max_dist_m is not None and d0 > max_dist_m + _EPS:
        return []

    k_eff = min(k, len(join_utms))
    radius = max(d0 * 1.5, _INITIAL_RADIUS_MIN_M)
    upper = max_dist_m if max_dist_m is not None else max(max_span_m * 1.5, radius)

    cands = []
    while True:
        cap_r = min(radius, upper)
        raw = tree.query(target_utm, predicate="dwithin", distance=cap_r)
        cands = [int(i) for i in raw]
        if len(cands) >= k_eff or cap_r >= upper - _EPS:
            break
        radius *= _SEARCH_GROWTH

    scored = sorted(((float(target_utm.distance(join_utms[j])), j) for j in cands), key=lambda x: (x[0], x[1]))
    if max_dist_m is not None:
        scored = [pair for pair in scored if pair[0] <= max_dist_m + _EPS]
    return [(j, d) for d, j in scored[:k_eff]]


def _copy_join_props(
    join_props: Dict[str, Any], join_fields: Optional[Sequence[str]], prefix: str
) -> Dict[str, Any]:
    keys = list(join_fields) if join_fields else list(join_props.keys())
    copied: Dict[str, Any] = {}
    for key in keys:
        if key in join_props:
            copied[f"{prefix}{key}"] = _json_safe(join_props[key])
    return copied


def spatial_index_join_nearest_k(
    target_geojson: Any,
    join_geojson: Any,
    k: int = _DEFAULT_K,
    max_distance_meters: Optional[float] = None,
    join_fields: Optional[Sequence[str]] = None,
    prefix: str = "join_",
    include_connectors: bool = False,
    include_unmatched: bool = True,
) -> str:
    """Perform an STRtree-indexed k-nearest spatial join with WGS84 geodesic distances."""
    if isinstance(k, bool) or int(k) < 1 or int(k) > _MAX_K:
        return _error(f"k must be an integer between 1 and {_MAX_K}.")
    k_val = int(k)
    max_dist_f: Optional[float] = None
    if max_distance_meters is not None:
        max_dist_f = _to_float(max_distance_meters)
        if max_dist_f is None or max_dist_f <= 0.0:
            return _error("max_distance_meters must be positive when provided.")

    try:
        target_items = _extract_valid_shapes(load_geojson_input(target_geojson))
        join_items = _extract_valid_shapes(load_geojson_input(join_geojson))
    except ValueError as exc:
        return _error(str(exc))

    if not target_items:
        return _error("No valid geometries found in target_geojson.")
    if not join_items:
        return _error("No valid geometries found in join_geojson.")

    epsg, fwd, _ = _utm_pair([g for g, _ in target_items] + [g for g, _ in join_items])
    target_utms = [shapely_transform(fwd.transform, g) for g, _ in target_items]
    join_utms = [shapely_transform(fwd.transform, g) for g, _ in join_items]
    all_bounds = unary_union(target_utms + join_utms).bounds
    max_span_m = math.hypot(all_bounds[2] - all_bounds[0], all_bounds[3] - all_bounds[1]) + 1.0

    tree = STRtree(join_utms)
    out_features: List[Dict[str, Any]] = []
    connectors: List[Dict[str, Any]] = []
    distances_m: List[float] = []
    matched_targets = 0
    unmatched_targets = 0

    for t_idx, ((t_wgs, t_props), t_utm) in enumerate(zip(target_items, target_utms)):
        matches = _query_k_nearest_indices(tree, t_utm, join_utms, k_val, max_dist_f, max_span_m)
        if not matches:
            unmatched_targets += 1
            if include_unmatched:
                uprops = dict(t_props)
                uprops.update(
                    {
                        "target_index": t_idx,
                        "join_matched": False,
                        "join_rank": None,
                        "join_index": None,
                        "distance_m": None,
                    }
                )
                out_features.append({"type": "Feature", "geometry": mapping(t_wgs), "properties": uprops})
            continue

        matched_targets += 1
        for rank, (j_idx, utm_dist_m) in enumerate(matches, start=1):
            j_wgs, j_props = join_items[j_idx]
            p_t, p_j = nearest_points(t_wgs, j_wgs)
            az_fwd, _, geod_dist_m = _GEOD.inv(p_t.x, p_t.y, p_j.x, p_j.y)
            dist_m = float(geod_dist_m) if math.isfinite(geod_dist_m) else float(utm_dist_m)
            distances_m.append(dist_m)
            fprops = dict(t_props)
            fprops.update(_copy_join_props(j_props, join_fields, str(prefix)))
            fprops.update(
                {
                    "target_index": t_idx,
                    "join_matched": True,
                    "join_rank": rank,
                    "join_index": j_idx,
                    "distance_m": _round(dist_m, 3),
                    "azimuth_deg": _round((az_fwd + 360.0) % 360.0, 2),
                }
            )
            out_features.append({"type": "Feature", "geometry": mapping(t_wgs), "properties": fprops})
            if include_connectors:
                connectors.append(
                    {
                        "type": "Feature",
                        "geometry": mapping(LineString([(p_t.x, p_t.y), (p_j.x, p_j.y)])),
                        "properties": {
                            "role": "connector",
                            "target_index": t_idx,
                            "join_index": j_idx,
                            "join_rank": rank,
                            "distance_m": _round(dist_m, 3),
                        },
                    }
                )

    summary = {
        "operation": "spatial_index_join_nearest_k",
        "utm_epsg": epsg,
        "k": k_val,
        "max_distance_meters": max_dist_f,
        "target_count": len(target_items),
        "join_count": len(join_items),
        "matched_target_count": matched_targets,
        "unmatched_target_count": unmatched_targets,
        "output_match_rows": len(out_features),
        "mean_distance_m": _round(float(np.mean(distances_m)), 3) if distances_m else None,
        "median_distance_m": _round(float(np.median(distances_m)), 3) if distances_m else None,
        "max_matched_distance_m": _round(float(np.max(distances_m)), 3) if distances_m else None,
    }
    return json.dumps(
        {"type": "FeatureCollection", "features": out_features + connectors, "properties": summary},
        indent=2,
    )


# ---------------------------------------------------------------------------
# 4. split_polygon_by_lines
# ---------------------------------------------------------------------------


def _extend_line_ends(line: LineString, extend_m: float) -> LineString:
    if extend_m <= _EPS or len(line.coords) < _MIN_LINE_COORDS:
        return line
    coords = [(float(c[0]), float(c[1])) for c in line.coords]
    dx0, dy0 = coords[0][0] - coords[1][0], coords[0][1] - coords[1][1]
    l0 = math.hypot(dx0, dy0)
    if l0 > _EPS:
        coords[0] = (coords[0][0] + extend_m * dx0 / l0, coords[0][1] + extend_m * dy0 / l0)
    dx1, dy1 = coords[-1][0] - coords[-2][0], coords[-1][1] - coords[-2][1]
    l1 = math.hypot(dx1, dy1)
    if l1 > _EPS:
        coords[-1] = (coords[-1][0] + extend_m * dx1 / l1, coords[-1][1] + extend_m * dy1 / l1)
    return LineString(coords)


def split_polygon_by_lines(
    polygons_geojson: Any,
    lines_geojson: Any,
    min_part_area_m2: float = 0.0,
    extend_lines_meters: float = 0.0,
) -> str:
    """Split Polygon/MultiPolygon features using LineString cutters and compute part areas."""
    min_area_f = _to_float(min_part_area_m2)
    ext_f = _to_float(extend_lines_meters)
    if min_area_f is None or min_area_f < 0.0:
        return _error("min_part_area_m2 must be non-negative.")
    if ext_f is None or ext_f < 0.0:
        return _error("extend_lines_meters must be non-negative.")

    try:
        poly_items = _collect_polygons(_extract_valid_shapes(load_geojson_input(polygons_geojson)))
        line_items = _collect_lines(_extract_valid_shapes(load_geojson_input(lines_geojson)))
    except ValueError as exc:
        return _error(str(exc))

    if not poly_items:
        return _error("No Polygon or MultiPolygon features found in polygons_geojson.")
    if not line_items:
        return _error("No LineString or MultiLineString features found in lines_geojson.")

    epsg, fwd, inv = _utm_pair([g for g, _ in poly_items] + [g for g, _ in line_items])
    poly_utms = [shapely_transform(fwd.transform, g) for g, _ in poly_items]
    line_utms = [_extend_line_ends(shapely_transform(fwd.transform, g), ext_f) for g, _ in line_items]
    line_tree = STRtree(line_utms)

    out_features: List[Dict[str, Any]] = []
    split_parent_count = 0
    total_area_km2 = 0.0

    for p_idx, ((_, p_props), p_utm) in enumerate(zip(poly_items, poly_utms)):
        cand_indices = [int(i) for i in line_tree.query(p_utm, predicate="intersects")]
        if cand_indices:
            cutters = [line_utms[i] for i in cand_indices]
            noded = unary_union([p_utm.boundary] + cutters)
            candidates = [part for part in polygonize(noded) if p_utm.contains(part.representative_point())]
            parts = [part for part in candidates if part.area >= max(_EPS, min_area_f)]
            if not parts:
                parts = [p_utm]
        else:
            parts = [p_utm]

        was_split = len(parts) > 1
        if was_split:
            split_parent_count += 1
        parent_area = max(float(p_utm.area), _EPS)
        for part_idx, part_utm in enumerate(parts):
            part_wgs = shapely_transform(inv.transform, part_utm)
            area_m2 = _geodesic_polygon_area_m2(_GEOD, part_wgs)
            area_km2 = area_m2 / _SQ_M_PER_SQ_KM
            total_area_km2 += area_km2
            fprops = dict(p_props)
            fprops.update(
                {
                    "parent_polygon_index": p_idx,
                    "part_index": part_idx,
                    "total_parts": len(parts),
                    "was_split": was_split,
                    "area_m2": _round(area_m2, 3),
                    "area_km2": _round(area_km2, _ROUND_DIGITS),
                    "area_share_pct": _round((float(part_utm.area) / parent_area) * _PERCENT_SCALE, 3),
                }
            )
            out_features.append({"type": "Feature", "geometry": mapping(part_wgs), "properties": fprops})

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": out_features,
            "properties": {
                "operation": "split_polygon_by_lines",
                "utm_epsg": epsg,
                "input_polygon_count": len(poly_items),
                "output_polygon_count": len(out_features),
                "split_polygon_count": split_parent_count,
                "total_area_km2": _round(total_area_km2, _ROUND_DIGITS),
            },
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# 5. calculate_service_area_isochrone_network
# ---------------------------------------------------------------------------


def _build_network_graph(
    lines_utm: Sequence[Tuple[LineString, Dict[str, Any]]],
    cost_unit: str,
    cost_field: Optional[str],
    speed_field: Optional[str],
    default_speed_kmh: float,
    snap_tolerance_m: float,
) -> Tuple[
    List[Tuple[float, float]],
    List[Tuple[int, int, float, LineString]],
    Dict[int, List[Tuple[int, float, int]]],
]:
    nodes_xy: List[Tuple[float, float]] = []
    edges: List[Tuple[int, int, float, LineString]] = []
    adj: Dict[int, List[Tuple[int, float, int]]] = {}

    def _snap_node(pt: Tuple[float, float]) -> int:
        for idx, existing in enumerate(nodes_xy):
            if math.hypot(pt[0] - existing[0], pt[1] - existing[1]) <= snap_tolerance_m:
                return idx
        nodes_xy.append(pt)
        return len(nodes_xy) - 1

    for line, props in lines_utm:
        length_m = float(line.length)
        if length_m <= _EPS:
            continue
        if cost_field and props.get(cost_field) is not None:
            w_val = _to_float(props.get(cost_field))
            weight = float(w_val) if (w_val is not None and w_val > _EPS) else length_m
        elif cost_unit == "minutes":
            sp_val = _to_float(props.get(speed_field)) if speed_field else None
            kmh = float(sp_val) if (sp_val is not None and sp_val > _EPS) else default_speed_kmh
            weight = (length_m / _METERS_PER_KM) / kmh * _MINUTES_PER_HOUR
        else:
            weight = length_m

        p0 = (float(line.coords[0][0]), float(line.coords[0][1]))
        p1 = (float(line.coords[-1][0]), float(line.coords[-1][1]))
        u = _snap_node(p0)
        v = _snap_node(p1)
        e_idx = len(edges)
        edges.append((u, v, weight, line))
        adj.setdefault(u, []).append((v, weight, e_idx))
        adj.setdefault(v, []).append((u, weight, e_idx))
    return nodes_xy, edges, adj


def _insert_origin_nodes(
    nodes_xy: List[Tuple[float, float]],
    edges: List[Tuple[int, int, float, LineString]],
    origin_geoms_utm: Sequence[Any],
    snap_tolerance_m: float,
) -> Tuple[List[Tuple[int, int, float, LineString]], Dict[int, List[Tuple[int, float, int]]], Dict[int, float]]:
    """Split nearest network edges at snapped origin locations and seed distance=0 origin nodes."""
    edge_tree = STRtree([e[3] for e in edges])
    splits_by_edge: Dict[int, List[Tuple[float, Point]]] = {}
    for geom in origin_geoms_utm:
        pt = geom.centroid if not isinstance(geom, Point) else geom
        e_idx = int(edge_tree.nearest(pt))
        _, _, _, line = edges[e_idx]
        if float(pt.distance(line)) > snap_tolerance_m + _EPS:
            continue
        frac = max(0.0, min(1.0, float(line.project(pt, normalized=True))))
        splits_by_edge.setdefault(e_idx, []).append((frac, line.interpolate(frac, normalized=True)))

    new_edges: List[Tuple[int, int, float, LineString]] = []
    seed_dist: Dict[int, float] = {}
    for e_idx, (u, v, weight, line) in enumerate(edges):
        raw_splits = sorted(splits_by_edge.get(e_idx, []), key=lambda item: item[0])
        if not raw_splits:
            new_edges.append((u, v, weight, line))
            continue

        # Deduplicate split fractions that fall on the same location or endpoint
        cur_frac = 0.0
        cur_node = u
        for frac, spt in raw_splits:
            if frac <= _EPS:
                seed_dist[u] = 0.0
                continue
            if frac >= 1.0 - _EPS:
                seed_dist[v] = 0.0
                continue
            if frac - cur_frac <= _EPS:
                seed_dist[cur_node] = 0.0
                continue
            sub_line = substring(line, cur_frac, frac, normalized=True)
            seg_w = weight * (frac - cur_frac)
            mid_node = len(nodes_xy)
            nodes_xy.append((float(spt.x), float(spt.y)))
            seed_dist[mid_node] = 0.0
            if isinstance(sub_line, LineString) and sub_line.length > _EPS and seg_w > _EPS:
                new_edges.append((cur_node, mid_node, seg_w, sub_line))
            cur_frac = frac
            cur_node = mid_node

        if 1.0 - cur_frac > _EPS:
            tail_line = substring(line, cur_frac, 1.0, normalized=True)
            tail_w = weight * (1.0 - cur_frac)
            if isinstance(tail_line, LineString) and tail_line.length > _EPS and tail_w > _EPS:
                new_edges.append((cur_node, v, tail_w, tail_line))

    new_adj: Dict[int, List[Tuple[int, float, int]]] = {}
    for idx, (u_n, v_n, w_n, _) in enumerate(new_edges):
        new_adj.setdefault(u_n, []).append((v_n, w_n, idx))
        new_adj.setdefault(v_n, []).append((u_n, w_n, idx))
    return new_edges, new_adj, seed_dist


def _collect_reachable_lines(
    edges: Sequence[Tuple[int, int, float, LineString]],
    dist: Dict[int, float],
    threshold: float,
) -> List[LineString]:
    reachable: List[LineString] = []
    for u, v, weight, line in edges:
        du = dist.get(u, math.inf)
        dv = dist.get(v, math.inf)
        fu = max(0.0, min(1.0, (threshold - du) / weight)) if (du <= threshold + _EPS and weight > _EPS) else 0.0
        fv = max(0.0, min(1.0, (threshold - dv) / weight)) if (dv <= threshold + _EPS and weight > _EPS) else 0.0
        if fu <= _EPS and fv <= _EPS:
            continue
        if fu + fv >= 1.0 - _EPS:
            reachable.append(line)
            continue
        if fu > _EPS:
            part = substring(line, 0.0, fu, normalized=True)
            if isinstance(part, LineString) and part.length > _EPS:
                reachable.append(part)
        if fv > _EPS:
            part = substring(line, 1.0 - fv, 1.0, normalized=True)
            if isinstance(part, LineString) and part.length > _EPS:
                reachable.append(part)
    return reachable


def _service_polygon(lines_utm: Sequence[LineString], method: str, buffer_m: float) -> Any:
    merged = unary_union(lines_utm)
    if method == "convex_hull":
        hull = merged.convex_hull
        return hull if isinstance(hull, (Polygon, MultiPolygon)) else merged.buffer(buffer_m)
    if method == "concave_hull":
        hull = shapely.concave_hull(merged, ratio=0.35)
        return hull if isinstance(hull, (Polygon, MultiPolygon)) and not hull.is_empty else merged.buffer(buffer_m)
    return merged.buffer(buffer_m)


def calculate_service_area_isochrone_network(
    network_geojson: Any,
    origins_geojson: Any,
    thresholds: Sequence[float],
    cost_unit: str = "meters",
    cost_field: Optional[str] = None,
    speed_field: Optional[str] = None,
    default_speed_kmh: float = _DEFAULT_WALK_KMH,
    **options: Any,
) -> str:
    """Compute offline Dijkstra network service-area polygons and reachable edges at cost thresholds."""
    allowed_opts = {"snap_tolerance_m", "buffer_meters", "polygon_method", "non_overlapping"}
    unknown = set(options) - allowed_opts
    if unknown:
        raise TypeError(f"Unexpected keyword argument(s): {', '.join(sorted(unknown))}")
    snap_tolerance_m = options.get("snap_tolerance_m", _DEFAULT_SNAP_TOL_M)
    buffer_meters = options.get("buffer_meters", _DEFAULT_SERVICE_BUFFER_M)
    polygon_method = options.get("polygon_method", "edge_buffer")
    non_overlapping = bool(options.get("non_overlapping", False))

    unit = str(cost_unit or "meters").strip().lower()
    if unit not in _COST_UNITS:
        return _error(f"cost_unit must be one of {_COST_UNITS}.")
    pmethod = str(polygon_method or "edge_buffer").strip().lower()
    if pmethod not in _SERVICE_POLY_METHODS:
        return _error(f"polygon_method must be one of {_SERVICE_POLY_METHODS}.")

    thresh_vals = sorted({float(v) for v in (thresholds or []) if (_to_float(v) or 0.0) > _EPS})
    if not thresh_vals:
        return _error("thresholds must contain at least one positive number.")

    speed_f = _to_float(default_speed_kmh)
    snap_f = _to_float(snap_tolerance_m)
    buf_f = _to_float(buffer_meters)
    if speed_f is None or speed_f <= 0.0:
        return _error("default_speed_kmh must be positive.")
    if snap_f is None or snap_f < 0.0:
        return _error("snap_tolerance_m must be non-negative.")
    if buf_f is None or buf_f <= 0.0:
        return _error("buffer_meters must be positive.")

    try:
        net_lines = _collect_lines(_extract_valid_shapes(load_geojson_input(network_geojson)))
        origins = _extract_valid_shapes(load_geojson_input(origins_geojson))
    except ValueError as exc:
        return _error(str(exc))

    if not net_lines:
        return _error("No LineString features found in network_geojson.")
    if not origins:
        return _error("No valid geometries found in origins_geojson.")

    epsg, fwd, inv = _utm_pair([g for g, _ in net_lines] + [g for g, _ in origins])
    lines_utm = [(shapely_transform(fwd.transform, g), p) for g, p in net_lines]
    origins_utm = [shapely_transform(fwd.transform, g) for g, _ in origins]

    nodes_xy, raw_edges, _ = _build_network_graph(lines_utm, unit, cost_field, speed_field, speed_f, snap_f)
    if not raw_edges:
        return _error("Network graph contains no non-zero-length edges.")

    edges, adj, dist = _insert_origin_nodes(nodes_xy, raw_edges, origins_utm, snap_f)
    if not dist:
        return _error(f"No origin points snapped within {snap_f} m of the network.")

    max_t = thresh_vals[-1]
    heap: List[Tuple[float, int]] = [(d, node) for node, d in dist.items()]
    heapq.heapify(heap)
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist.get(u, math.inf) + _EPS or d > max_t + _EPS:
            continue
        for v, w, _ in adj.get(u, []):
            cand = d + w
            if cand <= max_t + _EPS and cand < dist.get(v, math.inf) - _EPS:
                dist[v] = cand
                heapq.heappush(heap, (cand, v))

    out_features: List[Dict[str, Any]] = []
    prev_poly = None
    for idx, t_val in enumerate(thresh_vals):
        reach_lines = _collect_reachable_lines(edges, dist, t_val)
        if not reach_lines:
            continue
        cum_poly = _service_polygon(reach_lines, pmethod, buf_f)
        out_poly = cum_poly if (not non_overlapping or prev_poly is None) else cum_poly.difference(prev_poly)
        prev_poly = cum_poly
        if out_poly.is_empty:
            continue
        wgs_poly = shapely_transform(inv.transform, out_poly)
        reach_km = sum(line.length for line in reach_lines) / _METERS_PER_KM
        area_km2 = _geodesic_polygon_area_m2(_GEOD, wgs_poly) / _SQ_M_PER_SQ_KM
        out_features.append(
            {
                "type": "Feature",
                "geometry": mapping(wgs_poly),
                "properties": {
                    "role": "service_area",
                    "band_index": idx,
                    "threshold": t_val,
                    "cost_unit": unit,
                    "non_overlapping": bool(non_overlapping),
                    "reachable_network_km": _round(reach_km, _ROUND_DIGITS),
                    "reachable_segment_count": len(reach_lines),
                    "area_km2": _round(area_km2, _ROUND_DIGITS),
                },
            }
        )

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": out_features,
            "properties": {
                "operation": "calculate_service_area_isochrone_network",
                "utm_epsg": epsg,
                "cost_unit": unit,
                "polygon_method": pmethod,
                "thresholds": thresh_vals,
                "network_node_count": len(nodes_xy),
                "network_edge_count": len(edges),
                "snapped_origin_seed_nodes": len(dist),
                "service_area_count": len(out_features),
            },
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# 6. generate_spatial_report_markdown
# ---------------------------------------------------------------------------


def _summarize_layer(
    items: Sequence[Tuple[Any, Dict[str, Any]]],
    focus_fields: Optional[Sequence[str]],
    top_values: int,
) -> Dict[str, Any]:
    geoms = [g for g, _ in items]
    geom_counts = Counter(g.geom_type for g in geoms)
    epsg, _, _ = _utm_pair(geoms)
    bounds = unary_union(geoms).bounds
    centroid = unary_union(geoms).centroid
    total_area_km2 = sum(_geodesic_polygon_area_m2(_GEOD, g) for g in geoms) / _SQ_M_PER_SQ_KM
    total_len_km = sum(_geodesic_length_m(g) for g in geoms) / _METERS_PER_KM

    all_keys: List[str] = []
    for _, props in items:
        for k in props.keys():
            if k not in all_keys:
                all_keys.append(str(k))
    selected_keys = [k for k in focus_fields if k in all_keys] if focus_fields else all_keys

    numeric_stats: Dict[str, Dict[str, Any]] = {}
    categorical_stats: Dict[str, Dict[str, Any]] = {}
    for key in selected_keys:
        nums: List[float] = []
        cats: List[str] = []
        for _, props in items:
            if key not in props or props[key] is None:
                continue
            val = props[key]
            fval = _to_float(val)
            if fval is not None:
                nums.append(fval)
            else:
                cats.append(str(val))
        if nums and len(nums) >= len(cats):
            arr = np.array(nums, dtype=float)
            numeric_stats[key] = {
                "count": int(arr.size),
                "min": _round(float(np.min(arr)), 4),
                "max": _round(float(np.max(arr)), 4),
                "mean": _round(float(np.mean(arr)), 4),
                "median": _round(float(np.median(arr)), 4),
                "std": _round(float(np.std(arr, ddof=1)), 4) if arr.size >= _MIN_SAMPLE_STD else None,
            }
        elif cats:
            counts = Counter(cats)
            categorical_stats[key] = {
                "non_null": len(cats),
                "unique": len(counts),
                "top_values": [{"value": k, "count": c} for k, c in counts.most_common(top_values)],
            }

    return {
        "feature_count": len(items),
        "geometry_types": dict(geom_counts),
        "utm_epsg": epsg,
        "bbox": [round(float(v), _COORD_DIGITS) for v in bounds],
        "centroid": [round(float(centroid.x), _COORD_DIGITS), round(float(centroid.y), _COORD_DIGITS)],
        "total_area_km2": _round(total_area_km2, _ROUND_DIGITS),
        "total_length_km": _round(total_len_km, _ROUND_DIGITS),
        "attribute_fields": all_keys,
        "numeric_stats": numeric_stats,
        "categorical_stats": categorical_stats,
    }


def _secondary_comparison(
    primary_items: Sequence[Tuple[Any, Dict[str, Any]]],
    secondary_items: Sequence[Tuple[Any, Dict[str, Any]]],
) -> Dict[str, Any]:
    sec_tree = STRtree([g for g, _ in secondary_items])
    intersecting = 0
    for geom, _ in primary_items:
        if sec_tree.query(geom, predicate="intersects").size > 0:
            intersecting += 1
    return {
        "secondary_feature_count": len(secondary_items),
        "primary_intersecting_secondary": intersecting,
        "primary_intersection_pct": _round((intersecting / max(1, len(primary_items))) * _PERCENT_SCALE, 2),
    }


def _render_report_markdown(
    title: str,
    summary: Dict[str, Any],
    comparison: Optional[Dict[str, Any]],
) -> str:
    lines = [
        f"# {title}",
        "",
        "## Spatial Extent & Geometry Overview",
        f"- **Feature count:** {summary['feature_count']}",
        f"- **Geometry types:** {', '.join(f'{k} ({v})' for k, v in summary['geometry_types'].items())}",
        f"- **Recommended local UTM:** EPSG:{summary['utm_epsg']}",
        f"- **Bounding box (WGS84):** `{summary['bbox']}`",
        f"- **Centroid (lon, lat):** `{summary['centroid']}`",
        f"- **Total geodesic area:** {summary['total_area_km2']} km2",
        f"- **Total geodesic length/perimeter:** {summary['total_length_km']} km",
    ]
    if comparison is not None:
        lines.extend(
            [
                "",
                "## Secondary Layer Cross-Check",
                f"- **Secondary feature count:** {comparison['secondary_feature_count']}",
                f"- **Primary features intersecting secondary:** {comparison['primary_intersecting_secondary']} "
                f"({comparison['primary_intersection_pct']}%)",
            ]
        )
    if summary["numeric_stats"]:
        lines.extend(
            [
                "",
                "## Numeric Attribute Summary",
                "| Field | Count | Min | Mean | Median | Max | Std |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for field, st in summary["numeric_stats"].items():
            std_txt = str(st["std"]) if st["std"] is not None else "n/a"
            lines.append(
                f"| `{field}` | {st['count']} | {st['min']} | {st['mean']} | {st['median']} | {st['max']} | {std_txt} |"
            )
    if summary["categorical_stats"]:
        lines.extend(["", "## Categorical Attribute Breakdown"])
        for field, st in summary["categorical_stats"].items():
            top_str = ", ".join(f"{item['value']} ({item['count']})" for item in st["top_values"])
            lines.append(f"- **`{field}`** ({st['non_null']} values, {st['unique']} unique): {top_str}")
    return "\n".join(lines)


def generate_spatial_report_markdown(
    geojson: Any,
    title: str = "Spatial Analysis Report",
    secondary_geojson: Optional[Any] = None,
    focus_fields: Optional[Sequence[str]] = None,
    include_top_values: int = _DEFAULT_TOP_VALUES,
) -> str:
    """Generate a structured Markdown spatial intelligence report from one or two GeoJSON/@layer inputs."""
    if (
        isinstance(include_top_values, bool)
        or int(include_top_values) < 1
        or int(include_top_values) > _MAX_REPORT_CATEGORIES
    ):
        return _error(f"include_top_values must be between 1 and {_MAX_REPORT_CATEGORIES}.")
    try:
        items = _extract_valid_shapes(load_geojson_input(geojson))
        sec_items = (
            _extract_valid_shapes(load_geojson_input(secondary_geojson))
            if secondary_geojson is not None
            else None
        )
    except ValueError as exc:
        return _error(str(exc))

    if not items:
        return _error("No valid geometries found in geojson input.")
    if secondary_geojson is not None and not sec_items:
        return _error("No valid geometries found in secondary_geojson input.")

    clean_title = str(title or "Spatial Analysis Report").strip() or "Spatial Analysis Report"
    summary = _summarize_layer(items, focus_fields, int(include_top_values))
    comparison = _secondary_comparison(items, sec_items) if sec_items is not None else None
    md = _render_report_markdown(clean_title, summary, comparison)
    payload: Dict[str, Any] = {
        "operation": "generate_spatial_report_markdown",
        "title": clean_title,
        "layer_summary": summary,
        "report_markdown": md,
    }
    if comparison is not None:
        payload["secondary_comparison"] = comparison
    return json.dumps(payload, indent=2)


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


def _prop(kind: str, description: str) -> Dict[str, Any]:
    return {"type": kind, "description": description}


_GJ = _prop("string", "GeoJSON FeatureCollection/Feature, file path, or @layer handle.")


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
            "create_fishnet_and_graticule",
            create_fishnet_and_graticule,
            "Generate a metric UTM fishnet (polygons or lines) or WGS84 geographic graticule over a bbox or @layer.",
            {
                "bbox": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "[min_lon, min_lat, max_lon, max_lat].",
                },
                "geojson": _GJ,
                "mode": {"type": "string", "enum": list(_FISHNET_MODES), "default": "fishnet_polygons"},
                "rows": _prop("integer", "Number of grid rows (1-250)."),
                "cols": _prop("integer", "Number of grid columns (1-250)."),
                "cell_width_m": _prop("number", "Metric cell width in meters (fishnet modes)."),
                "cell_height_m": _prop("number", "Metric cell height in meters (defaults to cell_width_m)."),
                "step_lon_deg": _prop("number", "Longitude interval in degrees (graticule modes)."),
                "step_lat_deg": _prop("number", "Latitude interval in degrees (defaults to step_lon_deg)."),
                "include_centroids": _prop("boolean", "Also emit centroid Point features for fishnet polygons."),
            },
            [],
        ),
        (
            "polygon_to_centerline_and_skeleton",
            polygon_to_centerline_and_skeleton,
            "Extract Voronoi medial-axis skeleton and primary diameter centerline from elongated Polygon features.",
            {
                "geojson": _GJ,
                "output_mode": {"type": "string", "enum": list(_SKELETON_MODES), "default": "both"},
                "densify_meters": _prop("number", "Optional boundary densification spacing in meters."),
                "prune_spurs_meters": _prop("number", "Prune leaf skeleton spurs shorter than this length in meters."),
                "simplify_meters": _prop("number", "Optional Douglas-Peucker simplification tolerance in meters."),
            },
            ["geojson"],
        ),
        (
            "spatial_index_join_nearest_k",
            spatial_index_join_nearest_k,
            "Perform STRtree-indexed k-nearest-neighbor spatial join with WGS84 geodesic distances and connectors.",
            {
                "target_geojson": _GJ,
                "join_geojson": _GJ,
                "k": _prop("integer", "Number of nearest join neighbors per target feature (1-50, default 1)."),
                "max_distance_meters": _prop("number", "Optional maximum search distance cutoff in meters."),
                "join_fields": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of join property names to copy.",
                },
                "prefix": _prop("string", "Prefix for copied join properties (default 'join_')."),
                "include_connectors": _prop("boolean", "Emit LineString connector features between nearest points."),
                "include_unmatched": _prop(
                    "boolean",
                    "Retain unmatched target features with null join fields (default true).",
                ),
            },
            ["target_geojson", "join_geojson"],
        ),
        (
            "split_polygon_by_lines",
            split_polygon_by_lines,
            "Split Polygon/MultiPolygon features using intersecting LineString cutters and compute part areas.",
            {
                "polygons_geojson": _GJ,
                "lines_geojson": _GJ,
                "min_part_area_m2": _prop("number", "Minimum split part area in m^2 to keep (default 0)."),
                "extend_lines_meters": _prop("number", "Optional endpoint extension in meters before cutting."),
            },
            ["polygons_geojson", "lines_geojson"],
        ),
        (
            "calculate_service_area_isochrone_network",
            calculate_service_area_isochrone_network,
            "Compute offline Dijkstra network service-area polygons and reachable edges at cost/time thresholds.",
            {
                "network_geojson": _GJ,
                "origins_geojson": _GJ,
                "thresholds": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Positive cost thresholds (meters or minutes).",
                },
                "cost_unit": {"type": "string", "enum": list(_COST_UNITS), "default": "meters"},
                "cost_field": _prop("string", "Optional numeric edge property giving direct traversal cost."),
                "speed_field": _prop("string", "Optional numeric edge property giving travel speed in km/h."),
                "default_speed_kmh": _prop(
                    "number",
                    "Default travel speed in km/h when cost_unit='minutes' (default 4.8).",
                ),
                "snap_tolerance_m": _prop("number", "Node and origin snapping tolerance in meters (default 50)."),
                "buffer_meters": _prop(
                    "number",
                    "Buffer radius around reachable edges when polygon_method='edge_buffer'.",
                ),
                "polygon_method": {"type": "string", "enum": list(_SERVICE_POLY_METHODS), "default": "edge_buffer"},
                "non_overlapping": _prop(
                    "boolean",
                    "Return concentric non-overlapping bands instead of cumulative polygons.",
                ),
            },
            ["network_geojson", "origins_geojson", "thresholds"],
        ),
        (
            "generate_spatial_report_markdown",
            generate_spatial_report_markdown,
            "Generate a structured Markdown spatial intelligence report from GeoJSON or @layer inputs.",
            {
                "geojson": _GJ,
                "title": _prop("string", "Markdown report heading title."),
                "secondary_geojson": _GJ,
                "focus_fields": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of attribute fields to summarize.",
                },
                "include_top_values": _prop("integer", "Maximum frequent categorical values to list per field (1-20)."),
            },
            ["geojson"],
        ),
    ]


def register_geoprocessing_pro_tools(registry: Any) -> None:
    """Register the 6 professional vector geoprocessing, network, and reporting tools."""
    for name, func, description, properties, required in _tool_specs():
        schema = {"type": "object", "properties": properties, "required": required}
        handler = functools.partial(_dispatch, func, properties, required)
        registry.register_tool(name=name, description=description, parameters=schema, handler=handler)
