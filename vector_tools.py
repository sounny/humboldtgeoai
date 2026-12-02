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
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple, Union

from pyproj import Transformer
from shapely.geometry import Polygon, mapping, shape
from shapely.ops import transform as shapely_transform, unary_union
from shapely.strtree import STRtree

from validation import detect_utm_epsg, is_valid_lat_lon, load_geojson_input

MAX_TESSELLATION_CELLS = 5000


def _extract_geometries_and_props(
    geojson_obj: Dict[str, Any],
) -> Tuple[List[Any], List[Dict[str, Any]]]:
    """Extract Shapely geometries and attribute property dicts from GeoJSON."""
    geoms = []
    props = []

    gtype = geojson_obj.get("type")
    if gtype == "FeatureCollection":
        for feat in geojson_obj.get("features", []):
            if not isinstance(feat, dict):
                continue
            g = feat.get("geometry")
            if g:
                try:
                    geoms.append(shape(g))
                    props.append(dict(feat.get("properties") or {}))
                except Exception:
                    continue
    elif gtype == "Feature":
        g = geojson_obj.get("geometry")
        if g:
            geoms.append(shape(g))
            props.append(dict(geojson_obj.get("properties") or {}))
    elif "coordinates" in geojson_obj or gtype == "GeometryCollection":
        geoms.append(shape(geojson_obj))
        props.append({})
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
