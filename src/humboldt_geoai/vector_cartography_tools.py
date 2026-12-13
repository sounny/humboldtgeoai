"""ArcPy & PyQGIS-Parity Vector Cartography Toolbox (Offline).

Implements six metric-projected vector geoprocessing operations using Shapely and PyProj:
- minimum_bounding_geometry: Envelope, oriented rectangle, bounding circle, convex hull.
- offset_lines: Parallel left/right offset curves with configurable join styles.
- snap_geometries: Vertex/edge snapping to reference features within meter tolerance.
- line_intersections: Line-to-line or polygon-boundary intersection point extraction.
- eliminate_sliver_polygons: Merge small sliver polygons into adjacent neighbors.
- merge_layers: Concatenate multiple GeoJSON / @layer inputs with source attribution.
"""

from __future__ import annotations

import functools
import json
import math
from typing import Any, Dict, List, Optional, Tuple

from pyproj import Transformer
from shapely import get_coordinates, minimum_bounding_circle, offset_curve, snap
from shapely.geometry import LineString, MultiLineString, MultiPoint, Point, Polygon, box, mapping, shape
from shapely.ops import transform as shapely_transform, unary_union
from shapely.strtree import STRtree

from humboldt_geoai.tool_common import error_json as _error, features_of as _features_of, round_or_none as _round
from humboldt_geoai.validation import detect_utm_epsg, load_geojson_input

__all__ = [
    "minimum_bounding_geometry",
    "offset_lines",
    "snap_geometries",
    "line_intersections",
    "eliminate_sliver_polygons",
    "merge_layers",
    "register_tools",
]

_SQ_M_PER_SQ_KM = 1_000_000.0
_M_PER_KM = 1000.0
_ROUND_DIGITS = 6
_HALF_CIRCLE_DEG = 180.0
_FULL_CIRCLE_DEG = 360.0
_RECT_MIN_COORDS = 3
_SHIFT_EPS = 1e-6
_MAX_LABEL_LEN = 80

_MBG_TYPES = ("envelope", "oriented_rectangle", "circle", "convex_hull")
_OFFSET_SIDES = ("left", "right")
_JOIN_STYLES = ("round", "mitre", "bevel")
_ELIMINATE_MODES = ("largest_neighbor", "longest_border")


def _to_float(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _build_utm_transformers(shapes: List[Any]) -> Tuple[int, Transformer, Transformer]:
    combined = unary_union(shapes)
    centroid = combined.centroid
    epsg = detect_utm_epsg(float(centroid.y), float(centroid.x))
    fwd = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    inv = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    return epsg, fwd, inv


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


def _rectangle_dims(rect_utm: Any) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    if not isinstance(rect_utm, Polygon):
        return None, None, None
    coords = list(rect_utm.exterior.coords)
    if len(coords) < _RECT_MIN_COORDS:
        return None, None, None
    e1 = (coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
    e2 = (coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
    len1 = math.hypot(e1[0], e1[1])
    len2 = math.hypot(e2[0], e2[1])
    major_vec = e1 if len1 >= len2 else e2
    az = math.degrees(math.atan2(major_vec[0], major_vec[1])) % _HALF_CIRCLE_DEG
    width_m = min(len1, len2)
    length_m = max(len1, len2)
    return _round(width_m, _ROUND_DIGITS), _round(length_m, _ROUND_DIGITS), _round(az, _ROUND_DIGITS)


def _compute_mbg_shape(geom_utm: Any, geom_type: str) -> Any:
    if geom_type == "envelope":
        return box(*geom_utm.bounds)
    if geom_type == "oriented_rectangle":
        return geom_utm.minimum_rotated_rectangle
    if geom_type == "circle":
        return minimum_bounding_circle(geom_utm)
    return geom_utm.convex_hull


def minimum_bounding_geometry(
    geojson: Any,
    geometry_type: str = "oriented_rectangle",
    group_field: Optional[str] = None,
) -> str:
    """Create ArcGIS/QGIS-style minimum bounding geometry polygons in local UTM coordinates."""
    gtype = str(geometry_type or "oriented_rectangle").strip().lower()
    if gtype not in _MBG_TYPES:
        return _error(f"geometry_type must be one of {_MBG_TYPES}.")
    try:
        parsed = load_geojson_input(geojson)
    except ValueError as exc:
        return _error(str(exc))

    items = _extract_valid_shapes(parsed)
    if not items:
        return _error("No valid geometries found in GeoJSON input.")
    epsg, fwd, inv = _build_utm_transformers([g for g, _ in items])

    groups: Dict[str, List[Any]] = {}
    gfield = str(group_field).strip() if group_field else ""
    for geom, props in items:
        key = str(props.get(gfield, "UNGROUPED")) if gfield else "ALL"
        groups.setdefault(key, []).append(shapely_transform(fwd.transform, geom))

    out_features: List[Dict[str, Any]] = []
    for gkey, utm_list in groups.items():
        merged = unary_union(utm_list)
        bound_utm = _compute_mbg_shape(merged, gtype)
        props: Dict[str, Any] = {
            "geometry_type": gtype,
            "utm_epsg": epsg,
            "source_feature_count": len(utm_list),
            "area_km2": _round(bound_utm.area / _SQ_M_PER_SQ_KM, _ROUND_DIGITS),
            "perimeter_km": _round(bound_utm.length / _M_PER_KM, _ROUND_DIGITS),
        }
        if gfield:
            props[gfield] = gkey
        if gtype == "oriented_rectangle":
            w_m, l_m, orient_deg = _rectangle_dims(bound_utm)
            props["width_m"] = w_m
            props["length_m"] = l_m
            props["orientation_deg"] = orient_deg
        wgs = shapely_transform(inv.transform, bound_utm)
        out_features.append({"type": "Feature", "geometry": mapping(wgs), "properties": props})

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": out_features,
            "properties": {
                "operation": "minimum_bounding_geometry",
                "geometry_type": gtype,
                "utm_epsg": epsg,
                "feature_count": len(out_features),
            },
        },
        indent=2,
    )


def _to_line_parts(geom: Any) -> List[LineString]:
    if isinstance(geom, LineString):
        return [geom]
    if isinstance(geom, MultiLineString):
        return list(geom.geoms)
    if isinstance(geom, Polygon):
        return [LineString(geom.exterior.coords)]
    if hasattr(geom, "geoms"):
        lines: List[LineString] = []
        for sub in geom.geoms:
            lines.extend(_to_line_parts(sub))
        return lines
    return []


def offset_lines(
    geojson: Any,
    distance_meters: float,
    side: str = "left",
    join_style: str = "round",
) -> str:
    """Create parallel offset curves along LineStrings in local UTM coordinates."""
    dist_f = _to_float(distance_meters)
    if dist_f is None or dist_f <= 0.0:
        return _error("distance_meters must be a positive number.")
    side_norm = str(side or "left").strip().lower()
    if side_norm not in _OFFSET_SIDES:
        return _error(f"side must be one of {_OFFSET_SIDES}.")
    join_norm = str(join_style or "round").strip().lower()
    if join_norm not in _JOIN_STYLES:
        return _error(f"join_style must be one of {_JOIN_STYLES}.")
    try:
        parsed = load_geojson_input(geojson)
    except ValueError as exc:
        return _error(str(exc))

    items = _extract_valid_shapes(parsed)
    if not items:
        return _error("No valid geometries found in GeoJSON input.")
    epsg, fwd, inv = _build_utm_transformers([g for g, _ in items])
    signed_dist = dist_f if side_norm == "left" else -dist_f

    out_features: List[Dict[str, Any]] = []
    for geom, props in items:
        geom_utm = shapely_transform(fwd.transform, geom)
        parts = _to_line_parts(geom_utm)
        for part in parts:
            curved = offset_curve(part, signed_dist, join_style=join_norm)
            if curved.is_empty:
                continue
            out_props = dict(props)
            out_props["offset_meters"] = signed_dist
            out_props["side"] = side_norm
            out_props["original_length_m"] = _round(part.length, _ROUND_DIGITS)
            out_props["offset_length_m"] = _round(curved.length, _ROUND_DIGITS)
            wgs = shapely_transform(inv.transform, curved)
            out_features.append({"type": "Feature", "geometry": mapping(wgs), "properties": out_props})

    if not out_features:
        return _error("No LineString features produced non-empty offset curves.")
    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": out_features,
            "properties": {
                "operation": "offset_lines",
                "distance_meters": dist_f,
                "side": side_norm,
                "join_style": join_norm,
                "utm_epsg": epsg,
                "feature_count": len(out_features),
            },
        },
        indent=2,
    )


def _count_moved_vertices(before_geom: Any, after_geom: Any) -> int:
    c_before = get_coordinates(before_geom)
    c_after = get_coordinates(after_geom)
    n = min(len(c_before), len(c_after))
    moved = 0
    for idx in range(n):
        dx = float(c_after[idx][0] - c_before[idx][0])
        dy = float(c_after[idx][1] - c_before[idx][1])
        if math.hypot(dx, dy) > _SHIFT_EPS:
            moved += 1
    return moved


def snap_geometries(
    geojson: Any,
    reference_geojson: Any,
    tolerance_meters: float,
) -> str:
    """Snap feature vertices to reference geometries within a UTM meter tolerance."""
    tol_f = _to_float(tolerance_meters)
    if tol_f is None or tol_f <= 0.0:
        return _error("tolerance_meters must be a positive number.")
    try:
        src_parsed = load_geojson_input(geojson)
        ref_parsed = load_geojson_input(reference_geojson)
    except ValueError as exc:
        return _error(str(exc))

    src_items = _extract_valid_shapes(src_parsed)
    ref_items = _extract_valid_shapes(ref_parsed)
    if not src_items:
        return _error("No valid geometries found in input geojson.")
    if not ref_items:
        return _error("No valid geometries found in reference_geojson.")

    epsg, fwd, inv = _build_utm_transformers([g for g, _ in src_items] + [g for g, _ in ref_items])
    ref_utm = unary_union([shapely_transform(fwd.transform, g) for g, _ in ref_items])

    out_features: List[Dict[str, Any]] = []
    moved_total = 0
    for geom, props in src_items:
        src_utm = shapely_transform(fwd.transform, geom)
        snapped_utm = snap(src_utm, ref_utm, tol_f)
        moved = _count_moved_vertices(src_utm, snapped_utm)
        moved_total += moved
        out_props = dict(props)
        out_props["snapped_vertices"] = moved
        wgs = shapely_transform(inv.transform, snapped_utm)
        out_features.append({"type": "Feature", "geometry": mapping(wgs), "properties": out_props})

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": out_features,
            "properties": {
                "operation": "snap_geometries",
                "tolerance_meters": tol_f,
                "utm_epsg": epsg,
                "feature_count": len(out_features),
                "moved_vertices_total": moved_total,
            },
        },
        indent=2,
    )


def _extract_points_from_geom(geom: Any) -> List[Point]:
    if isinstance(geom, Point):
        return [geom]
    if isinstance(geom, MultiPoint):
        return list(geom.geoms)
    if isinstance(geom, LineString):
        return [Point(geom.coords[0])] if len(geom.coords) else []
    if hasattr(geom, "geoms"):
        pts: List[Point] = []
        for sub in geom.geoms:
            pts.extend(_extract_points_from_geom(sub))
        return pts
    return []


def _as_line_feature(geom: Any) -> Optional[Any]:
    if isinstance(geom, (LineString, MultiLineString)):
        return geom
    if isinstance(geom, Polygon) or hasattr(geom, "boundary"):
        b = geom.boundary
        if not b.is_empty and _to_line_parts(b):
            return b
    return None


def _build_line_list(items: List[Tuple[Any, Dict[str, Any]]], fwd: Transformer) -> List[Tuple[Any, int]]:
    out: List[Tuple[Any, int]] = []
    for idx, (geom, _props) in enumerate(items):
        line_geom = _as_line_feature(geom)
        if line_geom is not None:
            out.append((shapely_transform(fwd.transform, line_geom), idx))
    return out


def line_intersections(geojson: Any, other_geojson: Optional[Any] = None) -> str:
    """Extract intersection points between line features (polygons converted to boundaries)."""
    try:
        parsed_a = load_geojson_input(geojson)
        parsed_b = load_geojson_input(other_geojson) if other_geojson is not None else None
    except ValueError as exc:
        return _error(str(exc))

    items_a = _extract_valid_shapes(parsed_a)
    items_b = _extract_valid_shapes(parsed_b) if parsed_b is not None else items_a
    if not items_a or not items_b:
        return _error("No valid geometries found in input line layers.")

    epsg, fwd, inv = _build_utm_transformers([g for g, _ in items_a] + [g for g, _ in items_b])
    lines_a = _build_line_list(items_a, fwd)
    lines_b = lines_a if parsed_b is None else _build_line_list(items_b, fwd)
    if not lines_a or not lines_b:
        return _error("Inputs must contain LineString, MultiLineString, or Polygon boundary geometries.")

    tree_b = STRtree([g for g, _ in lines_b])
    self_mode = parsed_b is None
    out_features: List[Dict[str, Any]] = []
    for g_a, idx_a in lines_a:
        for pos_b in tree_b.query(g_a, predicate="intersects"):
            g_b, idx_b = lines_b[int(pos_b)]
            if self_mode and idx_a >= idx_b:
                continue
            inter = g_a.intersection(g_b)
            for pt in _extract_points_from_geom(inter):
                wgs = shapely_transform(inv.transform, pt)
                out_features.append(
                    {
                        "type": "Feature",
                        "geometry": mapping(wgs),
                        "properties": {"source_a_index": idx_a, "source_b_index": idx_b},
                    }
                )

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": out_features,
            "properties": {
                "operation": "line_intersections",
                "utm_epsg": epsg,
                "self_intersection": self_mode,
                "intersection_count": len(out_features),
            },
        },
        indent=2,
    )


def _pick_neighbor_index(
    sliver_idx: int,
    sliver_geom: Any,
    active: List[Optional[Tuple[Any, Dict[str, Any]]]],
    mode: str,
) -> Optional[int]:
    best_idx: Optional[int] = None
    best_score = -1.0
    for j, entry in enumerate(active):
        if entry is None or j == sliver_idx:
            continue
        nbr_geom = entry[0]
        if not sliver_geom.intersects(nbr_geom):
            continue
        shared_len = sliver_geom.boundary.intersection(nbr_geom.boundary).length
        if shared_len <= 0.0:
            continue
        score = shared_len if mode == "longest_border" else nbr_geom.area
        if score > best_score:
            best_score = score
            best_idx = j
    return best_idx


def _build_sliver_outputs(
    active: List[Optional[Tuple[Any, Dict[str, Any]]]], inv: Transformer
) -> List[Dict[str, Any]]:
    out_features: List[Dict[str, Any]] = []
    for entry in active:
        if entry is None:
            continue
        geom_utm, props = entry
        props["area_m2"] = _round(geom_utm.area, _ROUND_DIGITS)
        wgs = shapely_transform(inv.transform, geom_utm)
        out_features.append({"type": "Feature", "geometry": mapping(wgs), "properties": props})
    return out_features


def eliminate_sliver_polygons(
    geojson: Any,
    max_area_m2: float,
    mode: str = "largest_neighbor",
) -> str:
    """Merge sliver polygons below max_area_m2 into adjacent neighbor polygons in UTM."""
    max_area_f = _to_float(max_area_m2)
    if max_area_f is None or max_area_f <= 0.0:
        return _error("max_area_m2 must be a positive number.")
    mode_norm = str(mode or "largest_neighbor").strip().lower()
    if mode_norm not in _ELIMINATE_MODES:
        return _error(f"mode must be one of {_ELIMINATE_MODES}.")
    try:
        parsed = load_geojson_input(geojson)
    except ValueError as exc:
        return _error(str(exc))

    poly_items = [(g, p) for g, p in _extract_valid_shapes(parsed) if g.geom_type in ("Polygon", "MultiPolygon")]
    if not poly_items:
        return _error("No Polygon or MultiPolygon features found in GeoJSON input.")

    epsg, fwd, inv = _build_utm_transformers([g for g, _ in poly_items])
    active: List[Optional[Tuple[Any, Dict[str, Any]]]] = [
        (shapely_transform(fwd.transform, g), dict(p)) for g, p in poly_items
    ]

    eliminated = 0
    for idx, entry in enumerate(active):
        if entry is None or entry[0].area >= max_area_f:
            continue
        nbr_idx = _pick_neighbor_index(idx, entry[0], active, mode_norm)
        if nbr_idx is None:
            continue
        nbr_entry = active[nbr_idx]
        if nbr_entry is None:
            continue
        nbr_geom, nbr_props = nbr_entry
        nbr_props["merged_sliver_count"] = int(nbr_props.get("merged_sliver_count", 0)) + 1
        active[nbr_idx] = (unary_union([nbr_geom, entry[0]]), nbr_props)
        active[idx] = None
        eliminated += 1

    out_features = _build_sliver_outputs(active, inv)

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": out_features,
            "properties": {
                "operation": "eliminate_sliver_polygons",
                "mode": mode_norm,
                "max_area_m2": max_area_f,
                "utm_epsg": epsg,
                "input_count": len(poly_items),
                "eliminated_count": eliminated,
                "remaining_count": len(out_features),
            },
        },
        indent=2,
    )


def _label_layer_source(item: Any, idx: int) -> str:
    if isinstance(item, str):
        text = item.strip()
        if text.startswith("@"):
            return text
        if len(text) <= _MAX_LABEL_LEN and not text.startswith("{"):
            return text
    return f"layer_{idx}"


def merge_layers(geojson_list: Any, source_field: str = "source_layer") -> str:
    """Merge multiple GeoJSON inputs, files, or @layer handles into one FeatureCollection."""
    items = geojson_list
    if isinstance(items, str):
        try:
            items = json.loads(items)
        except json.JSONDecodeError as exc:
            return _error(f"geojson_list must be a JSON array of GeoJSON inputs or @layers: {exc}")
    if not isinstance(items, list) or not items:
        return _error("geojson_list must be a non-empty list of GeoJSON inputs or @layer handles.")
    src_col = str(source_field or "source_layer").strip() or "source_layer"

    merged_features: List[Dict[str, Any]] = []
    for idx, entry in enumerate(items):
        try:
            parsed = load_geojson_input(entry)
        except ValueError as exc:
            return _error(f"Input layer {idx} invalid: {exc}")
        label = _label_layer_source(entry, idx)
        for feat in _features_of(parsed):
            props = dict(feat.get("properties") or {})
            props[src_col] = label
            merged_features.append({"type": "Feature", "geometry": feat.get("geometry"), "properties": props})

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": merged_features,
            "properties": {
                "operation": "merge_layers",
                "input_layer_count": len(items),
                "feature_count": len(merged_features),
                "source_field": src_col,
            },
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
                kwargs[key] = val
            elif ptype in _CASTS:
                kwargs[key] = _CASTS[ptype](val)
            else:
                kwargs[key] = val
    except (TypeError, ValueError) as exc:
        return _error(f"Invalid argument value: {exc}")
    return func(**kwargs)


def _tool_specs() -> List[Tuple[str, Any, str, Dict[str, Any], List[str]]]:
    return [
        (
            "minimum_bounding_geometry",
            minimum_bounding_geometry,
            "Compute UTM-projected envelope, oriented rectangle, circle, or convex hull polygons.",
            {
                "geojson": _GJ,
                "geometry_type": {
                    "type": "string",
                    "enum": list(_MBG_TYPES),
                    "description": "Bounding geometry shape type.",
                },
                "group_field": _prop("string", "Optional attribute property to group features before enclosing."),
            },
            ["geojson"],
        ),
        (
            "offset_lines",
            offset_lines,
            "Generate left or right parallel offset lines in meters using UTM offset_curve.",
            {
                "geojson": _GJ,
                "distance_meters": _prop("number", "Positive offset distance in meters."),
                "side": {"type": "string", "enum": list(_OFFSET_SIDES), "description": "Offset side (left/right)."},
                "join_style": {
                    "type": "string",
                    "enum": list(_JOIN_STYLES),
                    "description": "Corner join style (round/mitre/bevel).",
                },
            },
            ["geojson", "distance_meters"],
        ),
        (
            "snap_geometries",
            snap_geometries,
            "Snap geometry vertices to reference features within a UTM tolerance in meters.",
            {
                "geojson": _GJ,
                "reference_geojson": _prop("string", "Reference GeoJSON layer, file path, or @layer handle."),
                "tolerance_meters": _prop("number", "Snapping tolerance distance in meters."),
            },
            ["geojson", "reference_geojson", "tolerance_meters"],
        ),
        (
            "line_intersections",
            line_intersections,
            "Find intersection points between two line layers or polygon boundaries (self if omitted).",
            {
                "geojson": _GJ,
                "other_geojson": _prop("string", "Optional second GeoJSON layer/path/@layer for pairwise crossings."),
            },
            ["geojson"],
        ),
        (
            "eliminate_sliver_polygons",
            eliminate_sliver_polygons,
            "Eliminate sliver polygons smaller than max_area_m2 by merging into adjacent neighbors.",
            {
                "geojson": _GJ,
                "max_area_m2": _prop("number", "Maximum sliver polygon area in square meters."),
                "mode": {
                    "type": "string",
                    "enum": list(_ELIMINATE_MODES),
                    "description": "Neighbor merge rule: largest_neighbor or longest_border.",
                },
            },
            ["geojson", "max_area_m2"],
        ),
        (
            "merge_layers",
            merge_layers,
            "Merge multiple GeoJSON datasets or @layer handles into a single attributed layer.",
            {
                "geojson_list": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of GeoJSON/paths/@layers.",
                },
                "source_field": _prop(
                    "string",
                    "Property name storing each source layer label (default 'source_layer').",
                ),
            },
            ["geojson_list"],
        ),
    ]


def register_tools(registry: Any) -> None:
    """Register the 6 vector cartography tools on a ToolRegistry."""
    for name, func, description, properties, required in _tool_specs():
        schema = {"type": "object", "properties": properties, "required": required}
        handler = functools.partial(_dispatch, func, properties, required)
        registry.register_tool(name=name, description=description, parameters=schema, handler=handler)
