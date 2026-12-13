"""Turf, PostGIS, MovingPandas, OSMnx, and MCDA vector geometry and network tools."""

from __future__ import annotations

import heapq
import json
import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from pyproj import Geod, Transformer
from shapely.geometry import LineString, Point, Polygon, mapping, shape
from shapely.ops import linemerge, polygonize, transform as shapely_transform, unary_union

from humboldt_geoai.validation import detect_utm_epsg, is_valid_lat_lon, load_geojson_input
from humboldt_geoai.vector_tools import _extract_geometries_and_props, _geodesic_area_sq_km

__all__ = [
    "generate_multi_ring_buffer",
    "smooth_and_densify_geometry",
    "slice_and_chunk_line",
    "topology_ops_explode_and_polygonize",
    "analyze_gps_trajectory",
    "analyze_spatial_network_graph",
    "spatial_suitability_mcda",
]

_EPS = 1e-12
_METERS_PER_KM = 1000.0
_DEG_CIRCLE = 360.0
_MPS_TO_KMH = 3.6
_CHAIKIN_Q1 = 0.25
_CHAIKIN_Q3 = 0.75
_MAX_CHAIKIN_ITER = 5
_MIN_RING_COORDS = 3
_MIN_LINE_COORDS = 2
_MAX_MCDA_CRITERIA = 20
_DEFAULT_ITERATIONS = 2
_DEFAULT_SEGMENT_KM = 1.0
_DEFAULT_STOP_RADIUS_M = 50.0
_DEFAULT_STOP_DURATION_SEC = 120.0
_DEFAULT_SNAP_TOLERANCE_M = 5.0
_MAX_DENSE_SEGMENTS = 5000


def _err(message: str, **extra: Any) -> str:
    payload: Dict[str, Any] = {"error": message}
    payload.update(extra)
    return json.dumps(payload, indent=2)


def _feat(geom_obj: Any, props: Dict[str, Any]) -> Dict[str, Any]:
    geom_dict = geom_obj if isinstance(geom_obj, dict) else mapping(geom_obj)
    return {"type": "Feature", "geometry": geom_dict, "properties": props}


def _collection_utm_transformers(geoms: Sequence[Any]) -> Tuple[int, Transformer, Transformer]:
    pts = [(g.centroid.y, g.centroid.x) for g in geoms if not g.is_empty]
    lat = float(np.mean([p[0] for p in pts])) if pts else 0.0
    lon = float(np.mean([p[1] for p in pts])) if pts else 0.0
    epsg = detect_utm_epsg(lat, lon)
    to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    to_wgs = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    return epsg, to_utm, to_wgs


def generate_multi_ring_buffer(
    geojson_data: Union[str, Dict[str, Any]],
    distances_km: List[float],
    dissolve: bool = True,
) -> str:
    """Create concentric non-overlapping multi-ring proximity buffers around geometries."""
    if not distances_km:
        return _err("distances_km must contain at least one positive radius.")
    sorted_km = sorted({round(float(d), 6) for d in distances_km if float(d) > _EPS})
    if not sorted_km:
        return _err("All distances_km must be positive numbers.")
    try:
        gj = load_geojson_input(geojson_data)
        geoms, props = _extract_geometries_and_props(gj)
    except ValueError as exc:
        return _err(str(exc))

    epsg, to_utm, to_wgs = _collection_utm_transformers(geoms)
    geoms_utm = [shapely_transform(to_utm.transform, g) for g in geoms]
    geod = Geod(ellps="WGS84")
    features: List[Dict[str, Any]] = []
    sources = (
        [(unary_union(geoms_utm), {"source_count": len(geoms_utm)})]
        if dissolve
        else list(zip(geoms_utm, props))
    )
    for src_idx, (src_geom, src_prop) in enumerate(sources):
        prev_buf = None
        for ring_idx, dist_km in enumerate(sorted_km):
            outer_buf = src_geom.buffer(dist_km * _METERS_PER_KM)
            ring_utm = outer_buf if prev_buf is None else outer_buf.difference(prev_buf)
            prev_buf = outer_buf
            if ring_utm.is_empty:
                continue
            ring_wgs = shapely_transform(to_wgs.transform, ring_utm)
            fprops = dict(src_prop)
            fprops.update(
                {
                    "source_index": src_idx,
                    "ring_index": ring_idx,
                    "inner_km": 0.0 if ring_idx == 0 else sorted_km[ring_idx - 1],
                    "outer_km": dist_km,
                    "area_sq_km": round(_geodesic_area_sq_km(geod, ring_wgs), 6),
                }
            )
            features.append(_feat(ring_wgs, fprops))

    summary = {
        "projected_crs": f"EPSG:{epsg}",
        "dissolve": dissolve,
        "distances_km": sorted_km,
        "ring_feature_count": len(features),
    }
    return json.dumps({"type": "FeatureCollection", "features": features, "buffer_summary": summary}, indent=2)


def _chaikin_coords(
    coords: Sequence[Tuple[float, float]], closed: bool, iterations: int
) -> List[Tuple[float, float]]:
    pts = list(coords)
    if closed and len(pts) > 1 and pts[0] == pts[-1]:
        pts = pts[:-1]
    if len(pts) < (_MIN_RING_COORDS if closed else _MIN_LINE_COORDS):
        return list(coords)
    for _ in range(iterations):
        nxt: List[Tuple[float, float]] = [] if closed else [pts[0]]
        limit = len(pts) if closed else len(pts) - 1
        for i in range(limit):
            p0, p1 = pts[i], pts[(i + 1) % len(pts)]
            nxt.append((_CHAIKIN_Q3 * p0[0] + _CHAIKIN_Q1 * p1[0], _CHAIKIN_Q3 * p0[1] + _CHAIKIN_Q1 * p1[1]))
            nxt.append((_CHAIKIN_Q1 * p0[0] + _CHAIKIN_Q3 * p1[0], _CHAIKIN_Q1 * p0[1] + _CHAIKIN_Q3 * p1[1]))
        if not closed:
            nxt.append(pts[-1])
        pts = nxt
    if closed and pts:
        pts.append(pts[0])
    return pts


def _densify_coords(coords: Sequence[Tuple[float, float]], max_step_m: float) -> List[Tuple[float, float]]:
    if len(coords) < _MIN_LINE_COORDS:
        return list(coords)
    out = [coords[0]]
    for p0, p1 in zip(coords[:-1], coords[1:]):
        dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        steps = max(1, min(_MAX_DENSE_SEGMENTS, int(math.ceil(dist / max_step_m))))
        for s in range(1, steps + 1):
            t = s / steps
            out.append((p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])))
    return out


def _transform_linear_geom(geom: Any, op: str, iterations: int, max_step_m: float) -> Any:
    def proc(coords: Sequence[Tuple[float, ...]], closed: bool) -> List[Tuple[float, float]]:
        xy = [(float(c[0]), float(c[1])) for c in coords]
        if op in ("densify", "both"):
            xy = _densify_coords(xy, max_step_m)
        if op in ("chaikin", "both"):
            xy = _chaikin_coords(xy, closed, iterations)
        return xy

    if geom.geom_type == "LineString":
        return LineString(proc(geom.coords, False))
    if geom.geom_type == "Polygon":
        return Polygon(proc(geom.exterior.coords, True), [proc(r.coords, True) for r in geom.interiors])
    return geom


def smooth_and_densify_geometry(
    geojson_data: Union[str, Dict[str, Any]],
    operation: str = "chaikin",
    iterations: int = _DEFAULT_ITERATIONS,
    max_segment_km: float = _DEFAULT_SEGMENT_KM,
) -> str:
    """Apply Chaikin corner-cutting smoothing and/or metric ST_Segmentize vertex densification."""
    op = operation.strip().lower()
    if op not in ("chaikin", "densify", "both"):
        return _err("operation must be one of: chaikin, densify, both.")
    if iterations < 1 or iterations > _MAX_CHAIKIN_ITER:
        return _err(f"iterations must be between 1 and {_MAX_CHAIKIN_ITER}.")
    if max_segment_km <= _EPS:
        return _err("max_segment_km must be positive.")
    try:
        gj = load_geojson_input(geojson_data)
        geoms, props = _extract_geometries_and_props(gj)
    except ValueError as exc:
        return _err(str(exc))

    epsg, to_utm, to_wgs = _collection_utm_transformers(geoms)
    max_step_m = float(max_segment_km) * _METERS_PER_KM
    features: List[Dict[str, Any]] = []
    for geom, prop in zip(geoms, props):
        utm_g = shapely_transform(to_utm.transform, geom)
        if utm_g.geom_type in ("MultiLineString", "MultiPolygon"):
            new_utm = type(utm_g)([_transform_linear_geom(p, op, int(iterations), max_step_m) for p in utm_g.geoms])
        else:
            new_utm = _transform_linear_geom(utm_g, op, int(iterations), max_step_m)
        new_wgs = shapely_transform(to_wgs.transform, new_utm)
        fprops = dict(prop)
        fprops.update({"geometry_operation": op})
        features.append(_feat(new_wgs, fprops))

    summary = {"projected_crs": f"EPSG:{epsg}", "operation": op, "feature_count": len(features)}
    return json.dumps({"type": "FeatureCollection", "features": features, "summary": summary}, indent=2)


def _extract_geodesic_segment(
    geod: Geod, coords: Sequence[Tuple[float, ...]], start_m: float, end_m: float
) -> List[Tuple[float, float]]:
    cum = 0.0
    out: List[Tuple[float, float]] = []
    for p0, p1 in zip(coords[:-1], coords[1:]):
        lon0, lat0 = float(p0[0]), float(p0[1])
        lon1, lat1 = float(p1[0]), float(p1[1])
        fwd_az, _, seg_len = geod.inv(lon0, lat0, lon1, lat1)
        seg_end = cum + seg_len
        if seg_len > _EPS and seg_end >= start_m - _EPS and cum <= end_m + _EPS:
            a_dist = max(0.0, start_m - cum)
            b_dist = min(seg_len, end_m - cum)
            la, pa, _ = geod.fwd(lon0, lat0, fwd_az, a_dist) if a_dist > _EPS else (lon0, lat0, 0.0)
            lb, pb, _ = geod.fwd(lon0, lat0, fwd_az, b_dist) if b_dist < seg_len - _EPS else (lon1, lat1, 0.0)
            if not out:
                out.append((round(la, 7), round(pa, 7)))
            out.append((round(lb, 7), round(pb, 7)))
        cum = seg_end
    return out


def slice_and_chunk_line(
    geojson_data: Union[str, Dict[str, Any]],
    start_km: float = 0.0,
    stop_km: Optional[float] = None,
    chunk_length_km: Optional[float] = None,
) -> str:
    """Slice LineStrings along geodesic distance intervals or partition into fixed-length chunks."""
    if start_km < 0:
        return _err("start_km must be non-negative.")
    if chunk_length_km is not None and chunk_length_km <= _EPS:
        return _err("chunk_length_km must be positive when provided.")
    try:
        gj = load_geojson_input(geojson_data)
        geoms, props = _extract_geometries_and_props(gj)
    except ValueError as exc:
        return _err(str(exc))

    geod = Geod(ellps="WGS84")
    features: List[Dict[str, Any]] = []
    for src_idx, (geom, prop) in enumerate(zip(geoms, props)):
        line = geom if geom.geom_type == "LineString" else geom.exterior if geom.geom_type == "Polygon" else None
        if line is None:
            continue
        coords = list(line.coords)
        total_m = float(geod.geometry_length(line))
        s_m = float(start_km) * _METERS_PER_KM
        e_m = min(total_m, float(stop_km) * _METERS_PER_KM) if stop_km is not None else total_m
        if e_m <= s_m + _EPS:
            continue
        step_m = float(chunk_length_km) * _METERS_PER_KM if chunk_length_km is not None else (e_m - s_m)
        cursor, c_idx = s_m, 0
        while cursor < e_m - _EPS:
            nxt = min(e_m, cursor + step_m)
            seg_coords = _extract_geodesic_segment(geod, coords, cursor, nxt)
            if len(seg_coords) >= _MIN_LINE_COORDS:
                fprops = dict(prop)
                fprops.update(
                    {
                        "source_index": src_idx,
                        "chunk_index": c_idx,
                        "start_km": round(cursor / _METERS_PER_KM, 6),
                        "end_km": round(nxt / _METERS_PER_KM, 6),
                        "length_km": round((nxt - cursor) / _METERS_PER_KM, 6),
                    }
                )
                features.append(_feat(LineString(seg_coords), fprops))
            cursor = nxt
            c_idx += 1

    if not features:
        return _err("No LineString or Polygon features produced output segments within the requested range.")
    return json.dumps(
        {"type": "FeatureCollection", "features": features, "summary": {"segment_count": len(features)}}, indent=2
    )


def _explode_geom_vertices(geom: Any, src_idx: int, prop: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    rings: List[Tuple[int, Sequence[Tuple[float, ...]]]] = []
    if geom.geom_type == "Point":
        rings.append((0, [(geom.x, geom.y)]))
    elif geom.geom_type in ("MultiPoint", "LineString"):
        pts = [(p.x, p.y) for p in geom.geoms] if geom.geom_type == "MultiPoint" else list(geom.coords)
        rings.append((0, pts))
    elif geom.geom_type == "Polygon":
        rings.append((0, list(geom.exterior.coords)))
        rings.extend((h_idx, list(hole.coords)) for h_idx, hole in enumerate(geom.interiors, start=1))
    elif hasattr(geom, "geoms"):
        for sub in geom.geoms:
            out.extend(_explode_geom_vertices(sub, src_idx, prop))
        return out

    for ring_idx, coords in rings:
        for v_idx, pt in enumerate(coords):
            fprops = dict(prop)
            fprops.update({"source_index": src_idx, "ring_index": ring_idx, "vertex_index": v_idx})
            out.append(_feat(Point(float(pt[0]), float(pt[1])), fprops))
    return out


def _find_line_kinks(line: Any, src_idx: int) -> List[Dict[str, Any]]:
    coords = list(line.coords)
    kinks: List[Dict[str, Any]] = []
    segs = [LineString([coords[i], coords[i + 1]]) for i in range(len(coords) - 1)]
    for i in range(len(segs)):
        for j in range(i + 2, len(segs)):
            if i == 0 and j == len(segs) - 1 and coords[0] == coords[-1]:
                continue
            if segs[i].intersects(segs[j]):
                inter = segs[i].intersection(segs[j])
                pts = [inter] if inter.geom_type == "Point" else list(getattr(inter, "geoms", []))
                for pt in pts:
                    if pt.geom_type == "Point":
                        kinks.append(_feat(pt, {"source_index": src_idx, "segment_a": i, "segment_b": j}))
    return kinks


def topology_ops_explode_and_polygonize(
    geojson_data: Union[str, Dict[str, Any]],
    operation: str = "explode",
) -> str:
    """Perform Turf/PostGIS topology ops: explode vertices, detect kinks, polygonize, or line_merge."""
    op = operation.strip().lower()
    if op not in ("explode", "kinks", "polygonize", "line_merge"):
        return _err("operation must be one of: explode, kinks, polygonize, line_merge.")
    try:
        gj = load_geojson_input(geojson_data)
        geoms, props = _extract_geometries_and_props(gj)
    except ValueError as exc:
        return _err(str(exc))

    features: List[Dict[str, Any]] = []
    if op == "explode":
        for idx, (geom, prop) in enumerate(zip(geoms, props)):
            features.extend(_explode_geom_vertices(geom, idx, prop))
    elif op == "kinks":
        for idx, geom in enumerate(geoms):
            lines = (
                [geom]
                if geom.geom_type == "LineString"
                else (
                    [LineString(geom.exterior.coords)]
                    if geom.geom_type == "Polygon"
                    else list(getattr(geom, "geoms", []))
                )
            )
            for ln in lines:
                if ln.geom_type == "LineString":
                    features.extend(_find_line_kinks(ln, idx))
    elif op == "polygonize":
        noded = unary_union([g.boundary if g.geom_type in ("Polygon", "MultiPolygon") else g for g in geoms])
        geod = Geod(ellps="WGS84")
        for p_idx, poly in enumerate(polygonize(noded)):
            area_km2 = round(_geodesic_area_sq_km(geod, poly), 6)
            features.append(_feat(poly, {"polygon_id": p_idx, "area_sq_km": area_km2}))
    else:
        merged = linemerge(unary_union(geoms))
        lines = [merged] if merged.geom_type == "LineString" else list(getattr(merged, "geoms", []))
        geod = Geod(ellps="WGS84")
        for l_idx, ln in enumerate(lines):
            features.append(
                _feat(ln, {"line_id": l_idx, "length_km": round(float(geod.geometry_length(ln)) / _METERS_PER_KM, 6)})
            )

    summary = {"operation": op, "output_count": len(features)}
    return json.dumps({"type": "FeatureCollection", "features": features, "topology_summary": summary}, indent=2)


def _parse_timestamp_sec(raw: Any) -> float:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    if isinstance(raw, str):
        dt = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    raise ValueError(f"Unsupported timestamp value: {raw!r}")


def _extract_trajectory_points(gj: Dict[str, Any], timestamp_field: str) -> List[Tuple[float, float, float]]:
    pts: List[Tuple[float, float, float]] = []
    for feat in gj.get("features") or []:
        geom = shape(feat["geometry"]) if feat.get("geometry") else None
        props = feat.get("properties") or {}
        if geom is None:
            continue
        if geom.geom_type == "Point":
            if timestamp_field not in props:
                raise ValueError(f"Point feature is missing timestamp field '{timestamp_field}'.")
            if not is_valid_lat_lon(geom.y, geom.x):
                raise ValueError(f"Invalid coordinates ({geom.y}, {geom.x}).")
            pts.append((_parse_timestamp_sec(props[timestamp_field]), float(geom.x), float(geom.y)))
        elif geom.geom_type == "LineString" and isinstance(props.get("timestamps"), list):
            stamps = props["timestamps"]
            if len(stamps) != len(geom.coords):
                raise ValueError("LineString timestamps length must match coordinate count.")
            for coord, ts in zip(geom.coords, stamps):
                pts.append((_parse_timestamp_sec(ts), float(coord[0]), float(coord[1])))
    pts.sort(key=lambda item: item[0])
    return pts


def _detect_trajectory_stops(
    pts: Sequence[Tuple[float, float, float]], geod: Geod, stop_radius_m: float, min_stop_duration_sec: float
) -> List[Dict[str, Any]]:
    stops: List[Dict[str, Any]] = []
    i, n = 0, len(pts)
    while i < n:
        anchor_t, anchor_lon, anchor_lat = pts[i]
        j = i + 1
        while j < n:
            _, _, d_m = geod.inv(anchor_lon, anchor_lat, pts[j][1], pts[j][2])
            if d_m > stop_radius_m:
                break
            j += 1
        dur = pts[j - 1][0] - anchor_t
        if j - i >= 2 and dur >= min_stop_duration_sec - _EPS:
            sub = pts[i:j]
            mlon = sum(p[1] for p in sub) / len(sub)
            mlat = sum(p[2] for p in sub) / len(sub)
            stops.append(
                _feat(
                    {"type": "Point", "coordinates": [round(mlon, 6), round(mlat, 6)]},
                    {
                        "role": "stop",
                        "stop_index": len(stops),
                        "point_count": len(sub),
                        "stop_duration_sec": round(dur, 2),
                        "start_epoch": round(anchor_t, 2),
                        "end_epoch": round(sub[-1][0], 2),
                    },
                )
            )
            i = j
        else:
            i += 1
    return stops


def analyze_gps_trajectory(
    geojson_data: Union[str, Dict[str, Any]],
    timestamp_field: str = "timestamp",
    stop_radius_m: float = _DEFAULT_STOP_RADIUS_M,
    min_stop_duration_sec: float = _DEFAULT_STOP_DURATION_SEC,
) -> str:
    """Compute MovingPandas-style GPS speed, bearing, sinuosity, and dwell stop detections."""
    if stop_radius_m <= _EPS or min_stop_duration_sec <= _EPS:
        return _err("stop_radius_m and min_stop_duration_sec must be positive.")
    try:
        gj = load_geojson_input(geojson_data)
        pts = _extract_trajectory_points(gj, timestamp_field)
    except ValueError as exc:
        return _err(str(exc))
    if len(pts) < _MIN_LINE_COORDS:
        return _err("Need at least 2 timestamped trajectory points.")

    geod = Geod(ellps="WGS84")
    total_m = 0.0
    speeds_kmh: List[float] = []
    seg_features: List[Dict[str, Any]] = []
    for idx in range(len(pts) - 1):
        t0, lon0, lat0 = pts[idx]
        t1, lon1, lat1 = pts[idx + 1]
        dt = t1 - t0
        if dt <= _EPS:
            continue
        az, _, dist_m = geod.inv(lon0, lat0, lon1, lat1)
        speed_kmh = (dist_m / dt) * _MPS_TO_KMH
        total_m += dist_m
        speeds_kmh.append(speed_kmh)
        seg_features.append(
            _feat(
                {"type": "LineString", "coordinates": [[lon0, lat0], [lon1, lat1]]},
                {
                    "role": "segment",
                    "segment_index": idx,
                    "duration_sec": round(dt, 2),
                    "distance_m": round(dist_m, 2),
                    "speed_kmh": round(speed_kmh, 3),
                    "bearing_deg": round((az + _DEG_CIRCLE) % _DEG_CIRCLE, 2),
                },
            )
        )

    stops = _detect_trajectory_stops(pts, geod, float(stop_radius_m), float(min_stop_duration_sec))
    _, _, net_m = geod.inv(pts[0][1], pts[0][2], pts[-1][1], pts[-1][2])
    total_dur = max(_EPS, pts[-1][0] - pts[0][0])
    sinuosity = (total_m / net_m) if net_m > _EPS else math.inf
    summary = {
        "point_count": len(pts),
        "segment_count": len(seg_features),
        "stop_count": len(stops),
        "total_distance_km": round(total_m / _METERS_PER_KM, 6),
        "net_displacement_km": round(net_m / _METERS_PER_KM, 6),
        "sinuosity_index": round(sinuosity, 4) if math.isfinite(sinuosity) else None,
        "total_duration_sec": round(total_dur, 2),
        "mean_speed_kmh": round((total_m / total_dur) * _MPS_TO_KMH, 3),
        "max_segment_speed_kmh": round(max(speeds_kmh), 3) if speeds_kmh else 0.0,
    }
    payload = {"type": "FeatureCollection", "features": seg_features + stops, "trajectory_summary": summary}
    return json.dumps(payload, indent=2)


def _snap_node_id(pt_xy: Tuple[float, float], nodes_xy: List[Tuple[float, float]], tol_m: float) -> int:
    for idx, existing in enumerate(nodes_xy):
        if math.hypot(pt_xy[0] - existing[0], pt_xy[1] - existing[1]) <= tol_m:
            return idx
    nodes_xy.append(pt_xy)
    return len(nodes_xy) - 1


def _dijkstra_shortest_path(adj: Dict[int, List[Tuple[int, float]]], start: int, goal: int) -> Tuple[float, List[int]]:
    dist: Dict[int, float] = {start: 0.0}
    prev: Dict[int, Optional[int]] = {start: None}
    heap: List[Tuple[float, int]] = [(0.0, start)]
    while heap:
        cur_d, u = heapq.heappop(heap)
        if u == goal:
            break
        if cur_d > dist.get(u, math.inf) + _EPS:
            continue
        for v, w in adj.get(u, []):
            cand = cur_d + w
            if cand < dist.get(v, math.inf) - _EPS:
                dist[v], prev[v] = cand, u
                heapq.heappush(heap, (cand, v))
    if goal not in dist:
        return math.inf, []
    path: List[int] = []
    cur: Optional[int] = goal
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    path.reverse()
    return dist[goal], path


def _brandes_centrality_and_components(n_nodes: int, adj: Dict[int, List[Tuple[int, float]]]) -> Tuple[int, float, int]:
    visited = set()
    comp_count = 0
    betweenness = [0.0] * n_nodes
    for src in range(n_nodes):
        if src not in visited:
            comp_count += 1
            queue = [src]
            visited.add(src)
            while queue:
                cur = queue.pop()
                for nxt, _ in adj.get(cur, []):
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append(nxt)

        stack: List[int] = []
        pred: Dict[int, List[int]] = {v: [] for v in range(n_nodes)}
        sigma: Dict[int, float] = {v: 0.0 for v in range(n_nodes)}
        sigma[src] = 1.0
        dist_v: Dict[int, float] = {v: math.inf for v in range(n_nodes)}
        dist_v[src] = 0.0
        heap: List[Tuple[float, int]] = [(0.0, src)]
        while heap:
            d, v = heapq.heappop(heap)
            if d > dist_v[v] + _EPS:
                continue
            stack.append(v)
            for w, weight in adj.get(v, []):
                cand = d + weight
                if cand < dist_v[w] - _EPS:
                    dist_v[w] = cand
                    heapq.heappush(heap, (cand, w))
                    pred[w], sigma[w] = [v], sigma[v]
                elif abs(cand - dist_v[w]) <= _EPS:
                    sigma[w] += sigma[v]
                    pred[w].append(v)

        delta: Dict[int, float] = {v: 0.0 for v in range(n_nodes)}
        while stack:
            w = stack.pop()
            for v in pred[w]:
                if sigma[w] > _EPS:
                    delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w])
            if w != src:
                betweenness[w] += delta[w]

    max_bc = max(betweenness) * 0.5 if betweenness else 0.0
    hub_node = int(np.argmax(betweenness)) if betweenness else 0
    return comp_count, max_bc, hub_node


def analyze_spatial_network_graph(
    geojson_data: Union[str, Dict[str, Any]],
    origin: Optional[List[float]] = None,
    destination: Optional[List[float]] = None,
    weight_field: Optional[str] = None,
    snap_tolerance_m: float = _DEFAULT_SNAP_TOLERANCE_M,
) -> str:
    """Compute OSMnx-style street graph topology, circuity, Brandes centrality, and shortest path."""
    if snap_tolerance_m < 0:
        return _err("snap_tolerance_m must be non-negative.")
    try:
        gj = load_geojson_input(geojson_data)
        geoms, props = _extract_geometries_and_props(gj)
    except ValueError as exc:
        return _err(str(exc))

    line_items: List[Tuple[Any, Dict[str, Any]]] = []
    for g, p in zip(geoms, props):
        if g.geom_type == "LineString":
            line_items.append((g, p))
        elif g.geom_type == "MultiLineString":
            line_items.extend((part, p) for part in g.geoms)
    if not line_items:
        return _err("Input GeoJSON contains no LineString features for network graph analysis.")

    epsg, to_utm, to_wgs = _collection_utm_transformers([item[0] for item in line_items])
    nodes_xy: List[Tuple[float, float]] = []
    adj: Dict[int, List[Tuple[int, float]]] = {}
    circuities: List[float] = []
    total_len_m, edge_count = 0.0, 0

    for line_wgs, prop in line_items:
        line_utm = shapely_transform(to_utm.transform, line_wgs)
        if len(line_utm.coords) < _MIN_LINE_COORDS:
            continue
        p0 = (float(line_utm.coords[0][0]), float(line_utm.coords[0][1]))
        p1 = (float(line_utm.coords[-1][0]), float(line_utm.coords[-1][1]))
        u = _snap_node_id(p0, nodes_xy, float(snap_tolerance_m))
        v = _snap_node_id(p1, nodes_xy, float(snap_tolerance_m))
        length_m = float(line_utm.length)
        straight_m = math.hypot(nodes_xy[u][0] - nodes_xy[v][0], nodes_xy[u][1] - nodes_xy[v][1])
        if straight_m > _EPS:
            circuities.append(length_m / straight_m)
        weight = float(prop[weight_field]) if weight_field and prop.get(weight_field) is not None else length_m
        weight = max(length_m, _EPS) if weight <= _EPS else weight
        adj.setdefault(u, []).append((v, weight))
        adj.setdefault(v, []).append((u, weight))
        total_len_m += length_m
        edge_count += 1

    n_nodes = len(nodes_xy)
    degrees = [len(adj.get(idx, [])) for idx in range(n_nodes)]
    comp_count, max_bc, hub_node = _brandes_centrality_and_components(n_nodes, adj)
    hub_lon, hub_lat = to_wgs.transform(nodes_xy[hub_node][0], nodes_xy[hub_node][1])

    path_info: Optional[Dict[str, Any]] = None
    out_features: List[Dict[str, Any]] = []
    if origin is not None and destination is not None:
        ox, oy = to_utm.transform(float(origin[0]), float(origin[1]))
        dx, dy = to_utm.transform(float(destination[0]), float(destination[1]))
        start_n = int(np.argmin([math.hypot(nx - ox, ny - oy) for nx, ny in nodes_xy]))
        goal_n = int(np.argmin([math.hypot(nx - dx, ny - dy) for nx, ny in nodes_xy]))
        path_cost, node_path = _dijkstra_shortest_path(adj, start_n, goal_n)
        if node_path:
            coords_wgs = [list(to_wgs.transform(nodes_xy[nid][0], nodes_xy[nid][1])) for nid in node_path]
            out_features.append(
                _feat(
                    {"type": "LineString", "coordinates": [[round(c[0], 6), round(c[1], 6)] for c in coords_wgs]},
                    {"role": "shortest_path", "node_count": len(node_path), "path_cost": round(path_cost, 4)},
                )
            )
            path_info = {"reachable": True, "node_path": node_path, "path_cost": round(path_cost, 4)}
        else:
            path_info = {"reachable": False, "node_path": [], "path_cost": None}

    summary = {
        "projected_crs": f"EPSG:{epsg}",
        "node_count": n_nodes,
        "edge_count": edge_count,
        "connected_components": comp_count,
        "total_length_km": round(total_len_m / _METERS_PER_KM, 6),
        "avg_edge_length_m": round(total_len_m / max(1, edge_count), 3),
        "mean_node_degree": round(sum(degrees) / max(1, n_nodes), 4),
        "dead_end_nodes": sum(1 for deg in degrees if deg == 1),
        "intersection_nodes": sum(1 for deg in degrees if deg >= _MIN_RING_COORDS),
        "mean_circuity": round(float(np.mean(circuities)), 4) if circuities else 1.0,
        "hub_node_index": hub_node,
        "hub_betweenness": round(max_bc, 4),
        "hub_coordinate": [round(float(hub_lon), 6), round(float(hub_lat), 6)],
        "shortest_path": path_info,
    }
    return json.dumps({"type": "FeatureCollection", "features": out_features, "network_summary": summary}, indent=2)


def spatial_suitability_mcda(
    geojson_data: Union[str, Dict[str, Any]],
    criteria: List[str],
    weights: Optional[List[float]] = None,
    benefit_flags: Optional[List[bool]] = None,
    top_k: Optional[int] = None,
) -> str:
    """Rank spatial candidate sites using Weighted Linear Combination Multi-Criteria Decision Analysis."""
    if not criteria or len(criteria) > _MAX_MCDA_CRITERIA:
        return _err(f"criteria must list between 1 and {_MAX_MCDA_CRITERIA} numeric fields.")
    m = len(criteria)
    raw_w = [1.0] * m if weights is None else [float(w) for w in weights]
    if len(raw_w) != m or any(w <= _EPS for w in raw_w):
        return _err("weights must match criteria length and contain positive values.")
    norm_w = [w / sum(raw_w) for w in raw_w]
    flags = [True] * m if benefit_flags is None else [bool(b) for b in benefit_flags]
    if len(flags) != m:
        return _err("benefit_flags must match criteria length.")
    try:
        gj = load_geojson_input(geojson_data)
    except ValueError as exc:
        return _err(str(exc))

    valid_rows: List[Tuple[Dict[str, Any], List[float]]] = []
    skipped = 0
    for feat in gj.get("features") or []:
        props = feat.get("properties") or {}
        try:
            row = [float(props[field]) for field in criteria]
            if all(math.isfinite(val) for val in row):
                valid_rows.append((feat, row))
            else:
                skipped += 1
        except (KeyError, TypeError, ValueError):
            skipped += 1
    if not valid_rows:
        return _err(f"No features contained all numeric criteria fields: {criteria}.")

    mat = np.array([row for _, row in valid_rows], dtype=float)
    norm_mat = np.ones_like(mat)
    for col_idx in range(m):
        col = mat[:, col_idx]
        cmin, cmax = float(np.min(col)), float(np.max(col))
        span = cmax - cmin
        if span > _EPS:
            norm_mat[:, col_idx] = ((col - cmin) / span) if flags[col_idx] else ((cmax - col) / span)

    scores = norm_mat @ np.array(norm_w, dtype=float)
    order = np.argsort(-scores)
    limit = min(int(top_k), len(order)) if top_k is not None and top_k > 0 else len(order)
    ranked_features: List[Dict[str, Any]] = []
    for rank, idx in enumerate(order[:limit], start=1):
        feat, _ = valid_rows[int(idx)]
        props = dict(feat.get("properties") or {})
        props.update({"suitability_score": round(float(scores[int(idx)]), 6), "suitability_rank": rank})
        ranked_features.append({"type": "Feature", "geometry": feat.get("geometry"), "properties": props})

    summary = {
        "criteria": criteria,
        "normalized_weights": [round(w, 6) for w in norm_w],
        "benefit_flags": flags,
        "evaluated_count": len(valid_rows),
        "returned_count": len(ranked_features),
        "skipped_features": skipped,
        "max_score": round(float(np.max(scores)), 6),
        "min_score": round(float(np.min(scores)), 6),
    }
    return json.dumps({"type": "FeatureCollection", "features": ranked_features, "mcda_summary": summary}, indent=2)
