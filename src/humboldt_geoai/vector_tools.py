"""OpenArcGIS Vector Geoprocessing Toolbox.

Recreates core ArcGIS Analysis and Data Management vector tools using open standards
(Shapely, PyProj) with zero paid API keys:
- buffer_geometry: Geodesic / projected metric buffering.
- spatial_overlay: Intersection, Union, Difference, Symmetric Difference.
- spatial_join: Spatial point-in-polygon / proximity join using STRtree spatial index.
- clip_features: Spatial clipping of geometries by a mask boundary.
- dissolve_features: Dissolves matching or contiguous polygon/line features.
- convex_hull_and_bbox: Convex hull, bounding box, and oriented envelope.
- generate_tessellation: Hexagonal bins and square fishnet grids.
- filter_features: Attribute, geometry-type, and bbox spatial filtering.
- validate_and_repair_geometries: OGC topology inspection and make_valid repair.
- aggregate_points_in_polygons: STRtree point-in-polygon counts, density, and stats.
- compute_distance_matrix: WGS84 ellipsoidal k-nearest OD distance matrix + spider lines.
- generate_concave_hull_and_tin: Concave hull, Delaunay TIN triangles, and Pole of Inaccessibility.
"""

from __future__ import annotations

import json
import logging
import math
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from pyproj import Geod, Transformer
from shapely import (
    concave_hull,
    delaunay_triangles,
    get_coordinates,
    is_valid_reason,
    make_valid,
    maximum_inscribed_circle,
)
from shapely.geometry import LineString, MultiPoint, MultiPolygon, Point, Polygon, box, mapping, shape
from shapely.ops import orient, transform as shapely_transform, unary_union
from shapely.strtree import STRtree

from humboldt_geoai.validation import detect_utm_epsg, is_valid_lat_lon, load_geojson_input

logger = logging.getLogger(__name__)

MAX_TESSELLATION_CELLS = 5000


def _extract_geometries_and_props(
    geojson_obj: Dict[str, Any], *, keep_null: bool = False
) -> Tuple[List[Any], List[Dict[str, Any]]]:
    """Extract Shapely geometries and attribute property dicts from GeoJSON.

    Features with a null, missing or unparseable geometry are skipped and logged, unless
    ``keep_null`` is set, in which case they are returned as ``None`` geometries so that
    attribute-only operations can keep them.
    """
    geoms: List[Any] = []
    props: List[Dict[str, Any]] = []
    skipped = 0

    def add_feature(feat: Dict[str, Any]) -> int:
        """Append the feature and return 1 when it was skipped, else 0."""
        raw = feat.get("geometry")
        feature_props = dict(feat.get("properties") or {})
        if not raw:
            if keep_null:
                geoms.append(None)
                props.append(feature_props)
                return 0
            return 1
        try:
            geoms.append(shape(raw))
        except Exception:
            return 1
        props.append(feature_props)
        return 0

    gtype = geojson_obj.get("type")
    if gtype == "FeatureCollection":
        for feat in geojson_obj.get("features", []):
            if isinstance(feat, dict):
                skipped += add_feature(feat)
    elif gtype == "Feature":
        skipped += add_feature(geojson_obj)
    elif "coordinates" in geojson_obj or gtype == "GeometryCollection":
        skipped += add_feature({"geometry": geojson_obj, "properties": {}})
    if skipped:
        logger.warning("Skipped %d feature(s) with null or invalid geometry.", skipped)
    return geoms, props


def _to_feature_collection(
    geoms: List[Any], props_list: Optional[List[Dict[str, Any]]] = None
) -> Dict[str, Any]:
    """Build a GeoJSON FeatureCollection from Shapely geometries."""
    features = []
    for idx, g in enumerate(geoms):
        if g is None or g.is_empty:
            continue
        p = (props_list[idx] if props_list and idx < len(props_list) else {}) or {}
        features.append(
            {
                "type": "Feature",
                "geometry": mapping(g),
                "properties": p,
            }
        )
    return {"type": "FeatureCollection", "features": features}


def _transform_geom(geom: Any, transform_func: Any) -> Any:
    """Apply a pyproj coordinate transformation across a Shapely geometry."""
    return shapely_transform(transform_func, geom)


def buffer_geometry(
    geojson_data: Union[str, Dict[str, Any]],
    distance_meters: float,
    cap_style: str = "round",
    quad_segs: int = 16,
) -> str:
    """ArcGIS Equivalent: Analysis Tools -> Proximity -> Buffer.

    Buffers vector geometries by an exact distance in meters. Automatically projects
    WGS84 geometries to the centroid UTM zone, applies the planar metric buffer, and
    reprojects back to WGS84 (EPSG:4326).
    """
    try:
        obj = load_geojson_input(geojson_data)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    if not math.isfinite(distance_meters):
        return json.dumps({"error": "distance_meters must be a finite number."})

    geoms, props = _extract_geometries_and_props(obj)
    if not geoms:
        return json.dumps({"error": "No valid geometries found to buffer."})

    centroid = unary_union(geoms).centroid
    try:
        utm_epsg = detect_utm_epsg(centroid.y, centroid.x)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True)
    to_wgs84 = Transformer.from_crs(f"EPSG:{utm_epsg}", "EPSG:4326", always_xy=True)

    style_map = {"round": 1, "flat": 2, "square": 3}
    cap_val = style_map.get(cap_style.lower(), 1)
    quad_segs = max(1, int(quad_segs))

    buffered_geoms = []
    for g in geoms:
        utm_g = _transform_geom(g, to_utm.transform)
        b_utm = utm_g.buffer(distance_meters, quad_segs=quad_segs, cap_style=cap_val)
        b_wgs84 = _transform_geom(b_utm, to_wgs84.transform)
        buffered_geoms.append(b_wgs84)

    fc = _to_feature_collection(buffered_geoms, props)
    fc["properties"] = {
        "operation": "buffer",
        "distance_meters": distance_meters,
        "cap_style": cap_style.lower(),
        "utm_projection_used": f"EPSG:{utm_epsg}",
        "feature_count": len(fc["features"]),
    }
    return json.dumps(fc, indent=2)


def spatial_overlay(
    layer_a_data: Union[str, Dict[str, Any]],
    layer_b_data: Union[str, Dict[str, Any]],
    operation: str = "intersection",
) -> str:
    """ArcGIS Equivalent: Analysis Tools -> Overlay -> Intersect / Union / Erase.

    Performs geometric boolean set operations between two layers:
    - intersection: Common spatial extent.
    - union: All areas from both layers.
    - difference (erase): Area of Layer A with Layer B removed.
    - sym_difference: Areas of A and B that do not overlap.
    """
    try:
        obj_a = load_geojson_input(layer_a_data)
        obj_b = load_geojson_input(layer_b_data)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    geoms_a, _ = _extract_geometries_and_props(obj_a)
    geoms_b, _ = _extract_geometries_and_props(obj_b)

    if not geoms_a or not geoms_b:
        return json.dumps({"error": "Both input layers must contain valid geometries."})

    union_a = unary_union(geoms_a)
    union_b = unary_union(geoms_b)

    op = operation.lower()
    if op in ("intersection", "intersect"):
        result_geom = union_a.intersection(union_b)
    elif op == "union":
        result_geom = union_a.union(union_b)
    elif op in ("difference", "erase"):
        result_geom = union_a.difference(union_b)
    elif op in ("sym_difference", "symmetric_difference", "xor"):
        result_geom = union_a.symmetric_difference(union_b)
    else:
        return json.dumps(
            {
                "error": f"Unsupported overlay operation '{operation}'. "
                "Use intersection, union, difference, or sym_difference."
            }
        )

    geoms_out = [result_geom] if not hasattr(result_geom, "geoms") else list(result_geom.geoms)
    fc = _to_feature_collection(geoms_out)
    fc["properties"] = {
        "operation": f"overlay_{op}",
        "is_empty": result_geom.is_empty,
        "geometry_type": result_geom.geom_type,
        "feature_count": len(fc["features"]),
    }
    return json.dumps(fc, indent=2)


def spatial_join(
    target_data: Union[str, Dict[str, Any]],
    join_data: Union[str, Dict[str, Any]],
    predicate: str = "intersects",
) -> str:
    """ArcGIS Equivalent: Analysis Tools -> Overlay -> Spatial Join.

    Appends attributes from Join Features to Target Features based on spatial relationship
    ('intersects', 'contains', 'within', 'nearest') using an R-tree / STRtree index.
    """
    try:
        obj_t = load_geojson_input(target_data)
        obj_j = load_geojson_input(join_data)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    geoms_t, props_t = _extract_geometries_and_props(obj_t)
    geoms_j, props_j = _extract_geometries_and_props(obj_j)

    if not geoms_t or not geoms_j:
        return json.dumps({"error": "Both target and join layers must have valid geometries."})

    pred = predicate.lower()
    if pred not in ("intersects", "intersect", "contains", "within", "nearest"):
        return json.dumps(
            {
                "error": f"Unsupported spatial join predicate '{predicate}'. "
                "Use intersects, contains, within, or nearest."
            }
        )

    tree = STRtree(geoms_j)
    joined_features = []

    for i, t_geom in enumerate(geoms_t):
        t_props = dict(props_t[i])
        matched_j_indices: List[int] = []

        if pred == "nearest":
            nearest_res = tree.nearest(t_geom)
            if nearest_res is not None:
                if isinstance(nearest_res, (int,)) or hasattr(nearest_res, "__index__"):
                    matched_j_indices.append(int(nearest_res))
                else:
                    for j_idx, jg in enumerate(geoms_j):
                        if jg.equals(nearest_res):
                            matched_j_indices.append(j_idx)
                            break
        else:
            candidates = tree.query(t_geom)
            for cand in candidates:
                j_idx = int(cand) if (isinstance(cand, int) or hasattr(cand, "__index__")) else None
                if j_idx is None:
                    continue
                j_geom = geoms_j[j_idx]
                match = False
                if pred in ("intersects", "intersect"):
                    match = t_geom.intersects(j_geom)
                elif pred == "contains":
                    match = t_geom.contains(j_geom)
                elif pred == "within":
                    match = t_geom.within(j_geom)
                if match:
                    matched_j_indices.append(j_idx)

        t_props["_join_count"] = len(matched_j_indices)
        if matched_j_indices:
            first_match_props = props_j[matched_j_indices[0]]
            for k, v in first_match_props.items():
                t_props[f"join_{k}"] = v

        joined_features.append(
            {
                "type": "Feature",
                "geometry": mapping(t_geom),
                "properties": t_props,
            }
        )

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": joined_features,
            "properties": {
                "operation": "spatial_join",
                "predicate": pred,
                "target_count": len(geoms_t),
                "matched_count": sum(
                    1 for f in joined_features if f["properties"].get("_join_count", 0) > 0
                ),
            },
        },
        indent=2,
    )


def clip_features(
    input_data: Union[str, Dict[str, Any]],
    clip_mask_data: Union[str, Dict[str, Any]],
) -> str:
    """ArcGIS Equivalent: Analysis Tools -> Extract -> Clip.

    Cuts an input feature layer using one or more polygon clip boundary features.
    """
    try:
        obj_in = load_geojson_input(input_data)
        obj_mask = load_geojson_input(clip_mask_data)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    geoms_in, props_in = _extract_geometries_and_props(obj_in)
    mask_geoms, _ = _extract_geometries_and_props(obj_mask)

    if not geoms_in or not mask_geoms:
        return json.dumps({"error": "Both input and clip mask must have valid geometries."})

    mask_union = unary_union(mask_geoms)
    clipped_geoms = []
    clipped_props = []

    for g, p in zip(geoms_in, props_in):
        if g.intersects(mask_union):
            inter = g.intersection(mask_union)
            if not inter.is_empty:
                clipped_geoms.append(inter)
                clipped_props.append(p)

    fc = _to_feature_collection(clipped_geoms, clipped_props)
    fc["properties"] = {"operation": "clip", "clipped_feature_count": len(fc["features"])}
    return json.dumps(fc, indent=2)


def dissolve_features(
    geojson_data: Union[str, Dict[str, Any]],
    attribute_field: Optional[str] = None,
) -> str:
    """ArcGIS Equivalent: Data Management Tools -> Generalization -> Dissolve.

    Aggregates features based on specified attributes or merges all features into a single geometry.
    """
    try:
        obj = load_geojson_input(geojson_data)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    geoms, props = _extract_geometries_and_props(obj)
    if not geoms:
        return json.dumps({"error": "No valid geometries found to dissolve."})

    if not attribute_field:
        dissolved = unary_union(geoms)
        out_geoms = [dissolved] if not hasattr(dissolved, "geoms") else list(dissolved.geoms)
        fc = _to_feature_collection(out_geoms, [{"dissolved_all": True}] * len(out_geoms))
        fc["properties"] = {"operation": "dissolve_all", "input_count": len(geoms)}
        return json.dumps(fc, indent=2)

    groups: Dict[Any, List[Any]] = {}
    for g, p in zip(geoms, props):
        val = p.get(attribute_field)
        groups.setdefault(val, []).append(g)

    out_features = []
    for val, g_list in groups.items():
        dissolved_geom = unary_union(g_list)
        out_features.append(
            {
                "type": "Feature",
                "geometry": mapping(dissolved_geom),
                "properties": {attribute_field: val, "merged_feature_count": len(g_list)},
            }
        )

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": out_features,
            "properties": {
                "operation": "dissolve_by_attribute",
                "attribute_field": attribute_field,
                "unique_groups": len(groups),
            },
        },
        indent=2,
    )


def convex_hull_and_bbox(geojson_data: Union[str, Dict[str, Any]]) -> str:
    """ArcGIS Equivalent: Data Management Tools -> Features -> Minimum Bounding Geometry.

    Computes the Minimum Bounding Box (axis-aligned), Oriented Minimum Bounding Box,
    and Convex Hull envelope for a set of features.
    """
    try:
        obj = load_geojson_input(geojson_data)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    geoms, _ = _extract_geometries_and_props(obj)
    if not geoms:
        return json.dumps({"error": "No valid geometries found."})

    u = unary_union(geoms)
    hull = u.convex_hull
    minx, miny, maxx, maxy = u.bounds
    axis_bbox = Polygon([(minx, miny), (maxx, miny), (maxx, maxy), (minx, maxy), (minx, miny)])
    oriented_bbox = u.minimum_rotated_rectangle

    features = [
        {"type": "Feature", "geometry": mapping(hull), "properties": {"type": "Convex Hull"}},
        {
            "type": "Feature",
            "geometry": mapping(axis_bbox),
            "properties": {
                "type": "Axis-Aligned Bounding Box",
                "bounds": [minx, miny, maxx, maxy],
            },
        },
        {
            "type": "Feature",
            "geometry": mapping(oriented_bbox),
            "properties": {"type": "Minimum Rotated Rectangle"},
        },
    ]
    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": features,
            "properties": {"operation": "minimum_bounding_geometries"},
        },
        indent=2,
    )


def generate_tessellation(
    bbox: List[float],
    shape_type: str = "hexagon",
    cell_size_km: float = 5.0,
) -> str:
    """ArcGIS Equivalent: Data Management Tools -> Sampling -> Generate Tessellation.

    Generates a regular grid of polygons covering [min_lon, min_lat, max_lon, max_lat]:
    - 'hexagon': Hexagonal binning grid.
    - 'square': Square fishnet grid.
    """
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return json.dumps({"error": "bbox must be [min_lon, min_lat, max_lon, max_lat]."})

    if not math.isfinite(cell_size_km) or cell_size_km <= 0:
        return json.dumps({"error": "cell_size_km must be a positive number."})

    min_lon, min_lat, max_lon, max_lat = map(float, bbox)
    if not (is_valid_lat_lon(min_lat, min_lon) and is_valid_lat_lon(max_lat, max_lon)):
        return json.dumps({"error": "bbox coordinates are out of WGS84 bounds."})
    if min_lon >= max_lon or min_lat >= max_lat:
        return json.dumps({"error": "bbox must satisfy min_lon < max_lon and min_lat < max_lat."})

    stype = shape_type.lower()
    if stype not in ("hexagon", "square"):
        return json.dumps({"error": f"Unsupported shape_type '{shape_type}'. Use 'hexagon' or 'square'."})

    center_lat = (min_lat + max_lat) / 2.0
    center_lon = (min_lon + max_lon) / 2.0

    utm_epsg = detect_utm_epsg(center_lat, center_lon)
    to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True)
    to_wgs84 = Transformer.from_crs(f"EPSG:{utm_epsg}", "EPSG:4326", always_xy=True)

    ux_min, uy_min = to_utm.transform(min_lon, min_lat)
    ux_max, uy_max = to_utm.transform(max_lon, max_lat)

    ux0, ux1 = min(ux_min, ux_max), max(ux_min, ux_max)
    uy0, uy1 = min(uy_min, uy_max), max(uy_min, uy_max)

    d_meters = cell_size_km * 1000.0

    # Estimate cell count before allocating to avoid accidental OOM
    width_m = max(ux1 - ux0, d_meters)
    height_m = max(uy1 - uy0, d_meters)
    est_cells = int(math.ceil(width_m / d_meters + 2) * math.ceil(height_m / d_meters + 2))
    if est_cells > MAX_TESSELLATION_CELLS:
        return json.dumps(
            {
                "error": f"Requested tessellation would generate ~{est_cells} cells "
                f"(max {MAX_TESSELLATION_CELLS}). Increase cell_size_km or narrow bbox."
            }
        )

    polys = []
    if stype == "hexagon":
        r = d_meters / math.sqrt(3)
        h_spacing = math.sqrt(3) * r
        v_spacing = 1.5 * r

        row = 0
        y = uy0
        while y <= uy1 + r:
            x_offset = (h_spacing / 2.0) if (row % 2 == 1) else 0.0
            x = ux0 - h_spacing + x_offset
            while x <= ux1 + h_spacing:
                angles = [math.radians(30 + 60 * k) for k in range(6)]
                pts = [(x + r * math.cos(a), y + r * math.sin(a)) for a in angles]
                pts.append(pts[0])
                poly_utm = Polygon(pts)
                polys.append(_transform_geom(poly_utm, to_wgs84.transform))
                x += h_spacing
            y += v_spacing
            row += 1
    else:
        x = ux0
        while x < ux1:
            y = uy0
            while y < uy1:
                pts = [
                    (x, y),
                    (x + d_meters, y),
                    (x + d_meters, y + d_meters),
                    (x, y + d_meters),
                    (x, y),
                ]
                poly_utm = Polygon(pts)
                polys.append(_transform_geom(poly_utm, to_wgs84.transform))
                y += d_meters
            x += d_meters

    fc = _to_feature_collection(polys)
    fc["properties"] = {
        "operation": "generate_tessellation",
        "shape_type": stype,
        "cell_size_km": cell_size_km,
        "utm_projection_used": f"EPSG:{utm_epsg}",
        "count": len(fc["features"]),
    }
    return json.dumps(fc, indent=2)


def _to_finite_float(val: Any) -> Optional[float]:
    if isinstance(val, bool) or val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _matches_attribute_filter(props: Dict[str, Any], field: str, op: str, target: Any) -> bool:
    if op == "exists":
        return field in props and props[field] is not None
    if op == "not_exists":
        return field not in props or props[field] is None
    if field not in props:
        return False

    fval = props[field]
    if op == "eq":
        if isinstance(fval, bool) or isinstance(target, bool):
            return fval is target if (isinstance(fval, bool) and isinstance(target, bool)) else False
        num_a = _to_finite_float(fval)
        num_b = _to_finite_float(target)
        if num_a is not None and num_b is not None:
            return num_a == num_b
        return fval == target
    if op == "ne":
        return not _matches_attribute_filter(props, field, "eq", target)
    if op in ("gt", "gte", "lt", "lte"):
        num_a = _to_finite_float(fval)
        num_b = _to_finite_float(target)
        if num_a is None or num_b is None:
            return False
        if op == "gt":
            return num_a > num_b
        if op == "gte":
            return num_a >= num_b
        if op == "lt":
            return num_a < num_b
        return num_a <= num_b
    if op == "contains":
        if fval is None or target is None:
            return False
        if isinstance(fval, (list, tuple, set)):
            target_str = str(target).lower()
            return target in fval or any(str(item).lower() == target_str for item in fval)
        return str(target).lower() in str(fval).lower()
    if op == "in":
        if isinstance(target, (list, tuple, set)):
            return any(
                _matches_attribute_filter(props, field, "eq", candidate) for candidate in target
            )
    return False


def filter_features(
    geojson_data: Union[str, Dict[str, Any]],
    field: Optional[str] = None,
    operator: str = "eq",
    value: Any = None,
    geometry_type: Optional[str] = None,
    bbox: Optional[List[float]] = None,
) -> str:
    """ArcGIS Equivalent: Analysis Tools -> Extract -> Select.

    Filters vector features by attribute predicate, geometry type, and/or WGS84 bbox.
    """
    try:
        obj = load_geojson_input(geojson_data)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    op = (operator or "eq").strip().lower()
    valid_ops = {"eq", "ne", "gt", "gte", "lt", "lte", "contains", "in", "exists", "not_exists"}
    if field is not None and str(field).strip():
        if op not in valid_ops:
            return json.dumps(
                {
                    "error": (
                        f"Unsupported operator '{operator}'. Use one of: "
                        + ", ".join(sorted(valid_ops))
                    )
                }
            )
        if op == "in" and not isinstance(value, (list, tuple, set)):
            return json.dumps({"error": "Operator 'in' requires 'value' to be a JSON array."})

    bbox_poly = None
    if bbox is not None:
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            return json.dumps({"error": "bbox must be [min_lon, min_lat, max_lon, max_lat]."})
        min_lon, min_lat, max_lon, max_lat = map(float, bbox)
        if not (is_valid_lat_lon(min_lat, min_lon) and is_valid_lat_lon(max_lat, max_lon)):
            return json.dumps({"error": "bbox coordinates are out of WGS84 bounds."})
        if min_lon >= max_lon or min_lat >= max_lat:
            return json.dumps({"error": "bbox must satisfy min_lon < max_lon and min_lat < max_lat."})
        bbox_poly = box(min_lon, min_lat, max_lon, max_lat)

    geoms, props = _extract_geometries_and_props(obj, keep_null=True)
    spatial_filter = bbox_poly is not None or bool(
        isinstance(geometry_type, str) and geometry_type.strip()
    )
    if not geoms or (spatial_filter and not any(g is not None for g in geoms)):
        return json.dumps({"error": "No valid geometries found to filter."})
    null_geometry_count = sum(1 for g in geoms if g is None)

    gtype_filter = geometry_type.strip().lower() if isinstance(geometry_type, str) and geometry_type.strip() else None
    field_name = field.strip() if isinstance(field, str) and field.strip() else None

    matched_geoms = []
    matched_props = []
    for g, p in zip(geoms, props):
        if g is None:
            if spatial_filter:
                continue
        else:
            if bbox_poly is not None and not g.intersects(bbox_poly):
                continue
            if gtype_filter and g.geom_type.lower() != gtype_filter:
                continue
        if field_name and not _matches_attribute_filter(p, field_name, op, value):
            continue
        matched_geoms.append(g)
        matched_props.append(p)

    features = [
        {"type": "Feature", "geometry": None if g is None else mapping(g), "properties": p}
        for g, p in zip(matched_geoms, matched_props)
        if g is None or not g.is_empty
    ]
    fc = {"type": "FeatureCollection", "features": features}
    fc["properties"] = {
        "operation": "filter_features",
        "input_count": len(geoms),
        "matched_count": len(fc["features"]),
        "filtered_out_count": len(geoms) - len(fc["features"]),
        "null_geometry_count": null_geometry_count,
        "filters_applied": {
            "field": field_name,
            "operator": op if field_name else None,
            "value": value if field_name else None,
            "geometry_type": gtype_filter,
            "bbox": list(map(float, bbox)) if bbox is not None else None,
        },
    }
    return json.dumps(fc, indent=2)


def validate_and_repair_geometries(
    geojson_data: Union[str, Dict[str, Any]],
    repair: bool = True,
    explode_collections: bool = False,
) -> str:
    """ArcGIS Equivalent: Data Management -> Features -> Check Geometry / Repair Geometry.

    Inspects OGC validity (self-intersections, unclosed rings, etc.) and repairs invalid
    geometries using Shapely's `make_valid`.
    """
    try:
        obj = load_geojson_input(geojson_data)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    gtype = obj.get("type")
    if gtype == "FeatureCollection":
        raw_features = [f for f in obj.get("features", []) if isinstance(f, dict)]
    elif gtype == "Feature":
        raw_features = [obj]
    elif "coordinates" in obj or gtype == "GeometryCollection":
        raw_features = [{"type": "Feature", "geometry": obj, "properties": {}}]
    else:
        raw_features = []

    if not raw_features:
        return json.dumps({"error": "No features found to validate."})

    out_features: List[Dict[str, Any]] = []
    issues: List[Dict[str, Any]] = []
    valid_count = 0
    invalid_count = 0
    repaired_count = 0
    empty_count = 0

    for idx, feat in enumerate(raw_features):
        geom_raw = feat.get("geometry")
        props = dict(feat.get("properties") or {})
        if not geom_raw:
            empty_count += 1
            if len(issues) < 20:
                issues.append({"feature_index": idx, "reason": "Missing or null geometry"})
            continue

        try:
            s_geom = shape(geom_raw)
        except Exception as exc:
            invalid_count += 1
            if len(issues) < 20:
                issues.append({"feature_index": idx, "reason": f"Unparseable geometry: {exc}"})
            continue

        if s_geom.is_empty:
            empty_count += 1
            if len(issues) < 20:
                issues.append({"feature_index": idx, "reason": "Empty geometry"})
            continue

        was_valid = bool(s_geom.is_valid)
        issue_reason = None if was_valid else str(is_valid_reason(s_geom))
        repaired_flag = False
        final_geom = s_geom

        if was_valid:
            valid_count += 1
        else:
            invalid_count += 1
            if len(issues) < 20:
                issues.append({"feature_index": idx, "reason": issue_reason})
            if repair:
                final_geom = make_valid(s_geom)
                repaired_flag = not final_geom.is_empty and bool(final_geom.is_valid)
                if repaired_flag:
                    repaired_count += 1

        if final_geom.is_empty:
            empty_count += 1
            continue

        emit_geoms = (
            [g for g in final_geom.geoms if not g.is_empty]
            if (explode_collections and hasattr(final_geom, "geoms"))
            else [final_geom]
        )
        for member in emit_geoms:
            p_out = dict(props)
            p_out["_was_valid"] = was_valid
            p_out["_validity_issue"] = issue_reason
            p_out["_repaired"] = repaired_flag
            out_features.append(
                {
                    "type": "Feature",
                    "geometry": mapping(member),
                    "properties": p_out,
                }
            )

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": out_features,
            "properties": {
                "operation": "validate_and_repair_geometries",
                "repair_enabled": bool(repair),
                "explode_collections": bool(explode_collections),
                "input_count": len(raw_features),
                "output_count": len(out_features),
                "valid_count": valid_count,
                "invalid_count": invalid_count,
                "repaired_count": repaired_count,
                "empty_count": empty_count,
                "issues": issues,
            },
        },
        indent=2,
    )


def _geodesic_area_sq_km(geod: Geod, geom: Any) -> float:
    if isinstance(geom, Polygon):
        oriented = orient(geom, sign=1.0)
    elif isinstance(geom, MultiPolygon):
        oriented = MultiPolygon([orient(p, sign=1.0) for p in geom.geoms])
    else:
        return 0.0
    area_m2, _ = geod.geometry_area_perimeter(oriented)
    return abs(area_m2) / 1_000_000.0


def aggregate_points_in_polygons(
    polygons_geojson: Union[str, Dict[str, Any]],
    points_geojson: Union[str, Dict[str, Any]],
    value_field: Optional[str] = None,
    keep_empty: bool = True,
) -> str:
    """ArcGIS Equivalent: Analysis Tools -> Summarize Within.

    Aggregates point counts, true WGS84 area density (points/km²), and optional numeric
    attribute summaries (sum, mean, min, max, median, std) into polygon features.
    """
    try:
        poly_obj = load_geojson_input(polygons_geojson)
        pt_obj = load_geojson_input(points_geojson)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    raw_poly_geoms, raw_poly_props = _extract_geometries_and_props(poly_obj)
    polys: List[Any] = []
    poly_props: List[Dict[str, Any]] = []
    for g, p in zip(raw_poly_geoms, raw_poly_props):
        if g.geom_type in ("Polygon", "MultiPolygon") and not g.is_empty:
            polys.append(g)
            poly_props.append(p)
    if not polys:
        return json.dumps({"error": "polygons_geojson must contain at least one Polygon or MultiPolygon."})

    raw_pt_geoms, raw_pt_props = _extract_geometries_and_props(pt_obj)
    if not raw_pt_geoms:
        return json.dumps({"error": "points_geojson must contain at least one valid geometry."})

    pt_geoms = [g if g.geom_type == "Point" else g.centroid for g in raw_pt_geoms]
    tree = STRtree(pt_geoms)
    geod = Geod(ellps="WGS84")
    vfield = value_field.strip() if isinstance(value_field, str) and value_field.strip() else None

    out_features: List[Dict[str, Any]] = []
    matched_pt_indices: set[int] = set()

    for poly, props in zip(polys, poly_props):
        candidates = tree.query(poly)
        matched_indices: List[int] = []
        for cand in candidates:
            j = int(cand) if (isinstance(cand, int) or hasattr(cand, "__index__")) else None
            if j is None:
                continue
            if poly.covers(pt_geoms[j]):
                matched_indices.append(j)

        count = len(matched_indices)
        if not keep_empty and count == 0:
            continue
        matched_pt_indices.update(matched_indices)

        area_km2 = _geodesic_area_sq_km(geod, poly)
        density = round(count / area_km2, 4) if area_km2 > 0 else 0.0

        p_out = dict(props)
        p_out["point_count"] = count
        p_out["area_sq_km"] = round(area_km2, 6)
        p_out["point_density_per_sq_km"] = density

        if vfield:
            vals: List[float] = []
            for j in matched_indices:
                val = _to_finite_float(raw_pt_props[j].get(vfield))
                if val is not None:
                    vals.append(val)
            p_out[f"{vfield}_count"] = len(vals)
            if vals:
                arr = np.array(vals, dtype=float)
                p_out[f"{vfield}_sum"] = round(float(np.sum(arr)), 4)
                p_out[f"{vfield}_mean"] = round(float(np.mean(arr)), 4)
                p_out[f"{vfield}_min"] = round(float(np.min(arr)), 4)
                p_out[f"{vfield}_max"] = round(float(np.max(arr)), 4)
                p_out[f"{vfield}_median"] = round(float(np.median(arr)), 4)
                p_out[f"{vfield}_std"] = round(float(np.std(arr)), 4)
            else:
                for suffix in ("sum", "mean", "min", "max", "median", "std"):
                    p_out[f"{vfield}_{suffix}"] = None

        out_features.append(
            {
                "type": "Feature",
                "geometry": mapping(poly),
                "properties": p_out,
            }
        )

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": out_features,
            "properties": {
                "operation": "aggregate_points_in_polygons",
                "input_polygon_count": len(polys),
                "output_polygon_count": len(out_features),
                "input_point_count": len(pt_geoms),
                "total_points_matched": len(matched_pt_indices),
                "value_field": vfield,
                "keep_empty": bool(keep_empty),
            },
        },
        indent=2,
    )


def compute_distance_matrix(
    origins_geojson: Union[str, Dict[str, Any]],
    destinations_geojson: Optional[Union[str, Dict[str, Any]]] = None,
    k_nearest: int = 1,
    max_distance_km: Optional[float] = None,
    origin_id_field: Optional[str] = None,
    destination_id_field: Optional[str] = None,
) -> str:
    """ArcGIS Equivalent: Analysis Tools -> Proximity -> Generate Near Table / Point Distance.

    Computes exact WGS84 ellipsoidal distances and forward bearings for the k-nearest
    destinations from each origin, emitting connecting geodesic-ready spider LineStrings.
    """
    try:
        obj_o = load_geojson_input(origins_geojson)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    geoms_o, props_o = _extract_geometries_and_props(obj_o)
    if not geoms_o:
        return json.dumps({"error": "origins_geojson must contain at least one valid geometry."})

    same_layer = destinations_geojson is None or (
        isinstance(destinations_geojson, str) and not destinations_geojson.strip()
    )
    if same_layer:
        geoms_d, props_d = geoms_o, props_o
        if len(geoms_o) < 2:
            return json.dumps({"error": "Self-distance matrix requires at least 2 origin features."})
    else:
        try:
            obj_d = load_geojson_input(destinations_geojson)
        except ValueError as exc:
            return json.dumps({"error": str(exc)})
        geoms_d, props_d = _extract_geometries_and_props(obj_d)
        if not geoms_d:
            return json.dumps({"error": "destinations_geojson must contain at least one valid geometry."})

    k = max(1, min(10, int(k_nearest)))
    if max_distance_km is not None:
        if not math.isfinite(float(max_distance_km)) or float(max_distance_km) <= 0:
            return json.dumps({"error": "max_distance_km must be a positive finite number."})
        max_distance_km = float(max_distance_km)

    n_o = len(geoms_o)
    n_d = len(geoms_d)
    if n_o * n_d > 250_000:
        return json.dumps(
            {
                "error": f"Origin-destination matrix size ({n_o} x {n_d} = {n_o * n_d}) exceeds 250,000 pairs."
            }
        )

    o_coords = np.array([(g.centroid.x, g.centroid.y) for g in geoms_o], dtype=float)
    d_coords = np.array([(g.centroid.x, g.centroid.y) for g in geoms_d], dtype=float)

    o_lon_r = np.radians(o_coords[:, 0])[:, None]
    o_lat_r = np.radians(o_coords[:, 1])[:, None]
    d_lon_r = np.radians(d_coords[:, 0])[None, :]
    d_lat_r = np.radians(d_coords[:, 1])[None, :]

    dlat = d_lat_r - o_lat_r
    dlon = d_lon_r - o_lon_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(o_lat_r) * np.cos(d_lat_r) * np.sin(dlon / 2.0) ** 2
    a = np.clip(a, 0.0, 1.0)
    hav_km = 6371.0088 * 2.0 * np.arcsin(np.sqrt(a))
    if same_layer:
        np.fill_diagonal(hav_km, np.inf)

    geod = Geod(ellps="WGS84")
    candidate_pool = min(n_d, k + 5) if n_d > k + 5 else n_d
    links: List[Dict[str, Any]] = []
    rank1_km: List[float] = []

    for i in range(n_o):
        o_lon, o_lat = float(o_coords[i, 0]), float(o_coords[i, 1])
        row = hav_km[i]
        cand_indices = np.argsort(row)[:candidate_pool]

        exact_candidates: List[Tuple[float, float, int]] = []
        for j_np in cand_indices:
            j = int(j_np)
            if same_layer and j == i:
                continue
            d_lon, d_lat = float(d_coords[j, 0]), float(d_coords[j, 1])
            fwd_az, _, dist_m = geod.inv(o_lon, o_lat, d_lon, d_lat)
            dist_km = dist_m / 1000.0
            if max_distance_km is not None and dist_km > max_distance_km:
                continue
            bearing = (fwd_az + 360.0) % 360.0
            exact_candidates.append((dist_m, bearing, j))

        exact_candidates.sort(key=lambda item: item[0])
        for rank_idx, (dist_m, bearing, j) in enumerate(exact_candidates[:k], start=1):
            d_lon, d_lat = float(d_coords[j, 0]), float(d_coords[j, 1])
            dist_km = dist_m / 1000.0
            if rank_idx == 1:
                rank1_km.append(dist_km)
            props: Dict[str, Any] = {
                "origin_index": i,
                "destination_index": j,
                "rank": rank_idx,
                "distance_m": round(dist_m, 2),
                "distance_km": round(dist_km, 4),
                "bearing_deg": round(bearing, 2),
            }
            if origin_id_field and origin_id_field in props_o[i]:
                props["origin_id"] = props_o[i][origin_id_field]
            if destination_id_field and destination_id_field in props_d[j]:
                props["destination_id"] = props_d[j][destination_id_field]
            links.append(
                {
                    "type": "Feature",
                    "geometry": mapping(LineString([(o_lon, o_lat), (d_lon, d_lat)])),
                    "properties": props,
                }
            )

    stats = None
    if rank1_km:
        arr = np.array(rank1_km, dtype=float)
        stats = {
            "min_km": round(float(np.min(arr)), 4),
            "mean_km": round(float(np.mean(arr)), 4),
            "median_km": round(float(np.median(arr)), 4),
            "max_km": round(float(np.max(arr)), 4),
        }

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": links,
            "properties": {
                "operation": "compute_distance_matrix",
                "ellipsoid": "WGS84",
                "self_matrix": same_layer,
                "origin_count": n_o,
                "destination_count": n_d,
                "k_nearest": k,
                "max_distance_km": max_distance_km,
                "link_count": len(links),
                "nearest_distance_km_stats": stats,
            },
        },
        indent=2,
    )


def generate_concave_hull_and_tin(
    geojson_data: Union[str, Dict[str, Any]],
    mode: str = "concave_hull",
    ratio: float = 0.3,
    tolerance_meters: float = 10.0,
) -> str:
    """ArcGIS Equivalent: Minimum Bounding Geometry (Concave Hull), Create TIN, Feature To Point (Pole).

    Computes UTM-projected concave hulls, Delaunay Triangulated Irregular Networks (TIN), or
    maximum inscribed circle centers (Pole of Inaccessibility) for polygons.
    """
    try:
        obj = load_geojson_input(geojson_data)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    mode_key = (mode or "concave_hull").strip().lower()
    if mode_key not in ("concave_hull", "delaunay_tin", "pole_of_inaccessibility"):
        return json.dumps(
            {
                "error": (
                    f"Unsupported mode '{mode}'. Use 'concave_hull', "
                    "'delaunay_tin', or 'pole_of_inaccessibility'."
                )
            }
        )
    if not math.isfinite(float(ratio)) or not (0.0 <= float(ratio) <= 1.0):
        return json.dumps({"error": "ratio must be between 0.0 and 1.0."})
    if not math.isfinite(float(tolerance_meters)) or float(tolerance_meters) <= 0:
        return json.dumps({"error": "tolerance_meters must be a positive number."})

    geoms, props = _extract_geometries_and_props(obj)
    if not geoms:
        return json.dumps({"error": "No valid geometries found."})

    centroid = unary_union(geoms).centroid
    try:
        utm_epsg = detect_utm_epsg(centroid.y, centroid.x)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True)
    to_wgs84 = Transformer.from_crs(f"EPSG:{utm_epsg}", "EPSG:4326", always_xy=True)

    features: List[Dict[str, Any]] = []
    extra_meta: Dict[str, Any] = {}

    if mode_key == "concave_hull":
        utm_geoms = [_transform_geom(g, to_utm.transform) for g in geoms]
        union_utm = unary_union(utm_geoms)
        coords_arr = get_coordinates(union_utm)
        if len(coords_arr) < 3:
            return json.dumps({"error": "concave_hull requires at least 3 vertices/points."})
        hull_utm = concave_hull(union_utm, ratio=float(ratio))
        convex_utm = union_utm.convex_hull
        concave_km2 = hull_utm.area / 1_000_000.0
        convex_km2 = convex_utm.area / 1_000_000.0
        area_ratio = round(concave_km2 / convex_km2, 4) if convex_km2 > 0 else None
        hull_wgs = _transform_geom(hull_utm, to_wgs84.transform)
        features.append(
            {
                "type": "Feature",
                "geometry": mapping(hull_wgs),
                "properties": {
                    "type": "Concave Hull",
                    "ratio": float(ratio),
                    "concave_area_sq_km": round(concave_km2, 6),
                    "convex_area_sq_km": round(convex_km2, 6),
                    "area_ratio_to_convex": area_ratio,
                },
            }
        )
        extra_meta = {
            "ratio": float(ratio),
            "concave_area_sq_km": round(concave_km2, 6),
            "convex_area_sq_km": round(convex_km2, 6),
            "area_ratio_to_convex": area_ratio,
        }

    elif mode_key == "delaunay_tin":
        utm_geoms = [_transform_geom(g, to_utm.transform) for g in geoms]
        raw_pts = []
        seen = set()
        for ug in utm_geoms:
            for x, y in get_coordinates(ug):
                key = (round(float(x), 4), round(float(y), 4))
                if key not in seen:
                    seen.add(key)
                    raw_pts.append((float(x), float(y)))
        if len(raw_pts) < 3:
            return json.dumps({"error": "delaunay_tin requires at least 3 unique vertices/points."})
        mp_utm = MultiPoint(raw_pts)
        if mp_utm.convex_hull.area <= 0:
            return json.dumps({"error": "delaunay_tin requires non-collinear vertices/points."})
        tin = delaunay_triangles(mp_utm)
        for idx, tri in enumerate(tin.geoms):
            if tri.is_empty:
                continue
            tri_wgs = _transform_geom(tri, to_wgs84.transform)
            features.append(
                {
                    "type": "Feature",
                    "geometry": mapping(tri_wgs),
                    "properties": {
                        "triangle_index": idx,
                        "area_sq_km": round(tri.area / 1_000_000.0, 6),
                        "perimeter_m": round(tri.length, 2),
                    },
                }
            )
        extra_meta = {"vertex_count": len(raw_pts), "triangle_count": len(features)}

    else:  # pole_of_inaccessibility
        poly_inputs = [(g, p) for g, p in zip(geoms, props) if g.geom_type in ("Polygon", "MultiPolygon")]
        if not poly_inputs:
            return json.dumps(
                {"error": "pole_of_inaccessibility requires at least one Polygon or MultiPolygon feature."}
            )
        for idx, (g, p) in enumerate(poly_inputs):
            poly_utm = _transform_geom(g, to_utm.transform)
            if not poly_utm.is_valid:
                poly_utm = make_valid(poly_utm)
            if poly_utm.geom_type == "MultiPolygon":
                poly_utm = max(poly_utm.geoms, key=lambda part: part.area)
            if poly_utm.geom_type != "Polygon" or poly_utm.area <= 0:
                continue
            mic_line = maximum_inscribed_circle(poly_utm, tolerance=float(tolerance_meters))
            cx, cy = mic_line.coords[0]
            center_wgs = _transform_geom(Point(cx, cy), to_wgs84.transform)
            radius_m = float(mic_line.length)
            p_out = dict(p)
            p_out["feature_index"] = idx
            p_out["inscribed_radius_m"] = round(radius_m, 2)
            p_out["inscribed_diameter_m"] = round(radius_m * 2.0, 2)
            p_out["tolerance_meters"] = float(tolerance_meters)
            features.append(
                {
                    "type": "Feature",
                    "geometry": mapping(center_wgs),
                    "properties": p_out,
                }
            )
        extra_meta = {"tolerance_meters": float(tolerance_meters), "pole_count": len(features)}

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": features,
            "properties": {
                "operation": "generate_concave_hull_and_tin",
                "mode": mode_key,
                "utm_projection_used": f"EPSG:{utm_epsg}",
                "feature_count": len(features),
                **extra_meta,
            },
        },
        indent=2,
    )
