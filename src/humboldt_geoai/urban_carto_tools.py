"""Urban Accessibility, Spatial Interaction, Segregation & Geodesic Arcs Toolbox.

Open-standards quantitative urban & human geography tools (NumPy, Shapely, PyProj only):
- calculate_two_step_fca_accessibility: Two-Step Floating Catchment Area (2SFCA / E2SFCA) accessibility score.
- compute_huff_gravity_model: Huff Spatial Interaction / Gravity Model patronage probabilities & market capture.
- calculate_spatial_segregation_indices: Duncan Dissimilarity (D), Interaction (xPy*), Isolation (xPx*), Entropy, LQs.
- generate_great_circle_arcs: Smooth WGS84 geodesic great-circle arcs with antimeridian splitting.

All outputs derive strictly from caller-supplied layers and coordinates. Nothing is fabricated.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from pyproj import Geod
from shapely.geometry import LineString, MultiLineString, mapping, shape

from humboldt_geoai.tool_common import (
    error_json as _err,
    features_of as _features_of,
    haversine_matrix_km,
    round_or_none as _clean,
    to_float,
)
from humboldt_geoai.validation import is_valid_lat_lon, load_geojson_input

__all__ = [
    "calculate_two_step_fca_accessibility",
    "compute_huff_gravity_model",
    "calculate_spatial_segregation_indices",
    "generate_great_circle_arcs",
    "register_tools",
]

_EPS = 1e-12
_METERS_PER_KM = 1000.0
_DECAY_FUNCTIONS = ("binary", "gaussian", "inverse")
_MIN_ARC_POINTS = 4
_MAX_ARC_POINTS = 256
_DEFAULT_ARC_POINTS = 32
_MAX_ARC_PAIRS = 500
_ANTIMERIDIAN_JUMP_DEG = 180.0
_MIN_DIST_KM = 0.05
_FULL_CIRCLE_DEG = 360.0
_MIN_SEG_UNITS = 2


def _extract_centroids_and_field(
    geojson_data: Any,
    field: Optional[str],
    label: str,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]], List[Any]]:
    feats = _features_of(load_geojson_input(geojson_data))
    coords, vals, props_list, geoms = [], [], [], []
    for feat in feats:
        geom = shape(feat["geometry"]) if feat.get("geometry") else None
        if geom is None or geom.is_empty:
            continue
        props = dict(feat.get("properties") or {})
        val = 1.0
        if field:
            parsed = to_float(props.get(field))
            if parsed is None or parsed < 0:
                continue
            val = parsed
        c = geom.centroid
        coords.append([float(c.x), float(c.y)])
        vals.append(val)
        props_list.append(props)
        geoms.append(feat["geometry"])
    if not coords:
        raise ValueError(f"No valid {label} features with non-negative '{field or 'geometry'}'.")
    return np.array(coords, dtype=float), np.array(vals, dtype=float), props_list, geoms


def _fca_weights(dist_km: np.ndarray, catchment_km: float, decay: str) -> np.ndarray:
    inside = dist_km <= catchment_km
    if decay == "binary":
        return inside.astype(float)
    if decay == "gaussian":
        sigma = catchment_km / 2.0
        w = np.exp(-0.5 * (dist_km / max(sigma, _EPS)) ** 2)
        return np.where(inside, w, 0.0)
    # inverse linear taper within catchment: (1 - d / D)
    return np.where(inside, np.maximum(0.0, 1.0 - dist_km / max(catchment_km, _EPS)), 0.0)


def calculate_two_step_fca_accessibility(
    demand_geojson: Union[str, Dict[str, Any]],
    supply_geojson: Union[str, Dict[str, Any]],
    demand_weight_field: str,
    supply_capacity_field: str,
    catchment_km: float = 5.0,
    decay_function: str = "gaussian",
) -> str:
    """ArcGIS Equivalent: Network/Spatial Accessibility -> Two-Step Floating Catchment Area (2SFCA).

    Step 1: Computes supply-to-demand ratio R_j = S_j / sum_k(P_k * w(d_kj)) for every supply point j.
    Step 2: Sums weighted ratios A_i = sum_j(R_j * w(d_ij)) for every demand location i.
    """
    decay = (decay_function or "gaussian").strip().lower()
    if decay not in _DECAY_FUNCTIONS:
        return _err(f"decay_function must be one of {list(_DECAY_FUNCTIONS)}.")
    if float(catchment_km) <= _EPS:
        return _err("catchment_km must be positive.")
    if not demand_weight_field or not supply_capacity_field:
        return _err("demand_weight_field and supply_capacity_field are required.")
    try:
        d_xy, d_pop, d_props, d_geoms = _extract_centroids_and_field(demand_geojson, demand_weight_field, "demand")
        s_xy, s_cap, _, _ = _extract_centroids_and_field(supply_geojson, supply_capacity_field, "supply")
    except ValueError as exc:
        return _err(str(exc))

    dist = haversine_matrix_km(d_xy, s_xy)
    w = _fca_weights(dist, float(catchment_km), decay)
    weighted_demand = d_pop @ w
    ratios = np.where(weighted_demand > _EPS, s_cap / np.maximum(weighted_demand, _EPS), 0.0)
    scores = w @ ratios
    supply_counts = (w > _EPS).sum(axis=1)

    features = []
    for geom, props, score, cnt in zip(d_geoms, d_props, scores, supply_counts):
        out = dict(props)
        out["accessibility_score"] = _clean(float(score), 6)
        out["supply_within_catchment"] = int(cnt)
        features.append({"type": "Feature", "geometry": geom, "properties": out})

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": features,
            "properties": {
                "operation": "calculate_two_step_fca_accessibility",
                "decay_function": decay,
                "catchment_km": float(catchment_km),
                "demand_count": len(d_pop),
                "supply_count": len(s_cap),
                "mean_accessibility": _clean(float(np.mean(scores)), 6),
                "max_accessibility": _clean(float(np.max(scores)), 6),
                "zero_access_count": int(np.sum(scores <= _EPS)),
            },
        },
        indent=2,
    )


def compute_huff_gravity_model(
    demand_geojson: Union[str, Dict[str, Any]],
    centers_geojson: Union[str, Dict[str, Any]],
    attractiveness_field: str,
    distance_decay_beta: float = 2.0,
    demand_field: Optional[str] = None,
) -> str:
    """ArcGIS Equivalent: Business Analyst -> Huff Spatial Interaction / Trade Area Gravity Model.

    Computes P_ij = (A_j / d_ij^beta) / sum_k(A_k / d_ik^beta) from every demand centroid to competing
    service/retail centers, assigning dominant center probabilities and expected captured demand.
    """
    beta = float(distance_decay_beta)
    if not math.isfinite(beta) or beta <= 0:
        return _err("distance_decay_beta must be positive.")
    if not attractiveness_field:
        return _err("attractiveness_field is required.")
    try:
        d_xy, d_w, d_props, d_geoms = _extract_centroids_and_field(demand_geojson, demand_field, "demand")
        c_xy, c_attr, c_props, _ = _extract_centroids_and_field(centers_geojson, attractiveness_field, "center")
    except ValueError as exc:
        return _err(str(exc))

    dist = np.maximum(haversine_matrix_km(d_xy, c_xy), _MIN_DIST_KM)
    utility = c_attr[None, :] / (dist ** beta)
    row_sums = utility.sum(axis=1, keepdims=True)
    probs = np.where(row_sums > _EPS, utility / np.maximum(row_sums, _EPS), 0.0)

    best_idx = np.argmax(probs, axis=1)
    best_prob = np.max(probs, axis=1)
    features = []
    for i, (geom, props) in enumerate(zip(d_geoms, d_props)):
        c_idx = int(best_idx[i])
        out = dict(props)
        center_label = c_props[c_idx].get("name") or c_props[c_idx].get("id") or f"center_{c_idx}"
        out["dominant_center_index"] = c_idx
        out["dominant_center"] = str(center_label)
        out["dominant_probability"] = _clean(float(best_prob[i]), 5)
        out["dominant_distance_km"] = _clean(float(dist[i, c_idx]), 4)
        features.append({"type": "Feature", "geometry": geom, "properties": out})

    captured = d_w @ probs
    total_cap = float(captured.sum())
    center_summary = [
        {
            "center_index": j,
            "name": str(c_props[j].get("name") or c_props[j].get("id") or f"center_{j}"),
            "attractiveness": _clean(float(c_attr[j]), 4),
            "expected_demand": _clean(float(captured[j]), 4),
            "market_share_pct": _clean(100.0 * float(captured[j]) / total_cap, 3) if total_cap > _EPS else 0.0,
        }
        for j in range(len(c_attr))
    ]
    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": features,
            "properties": {
                "operation": "compute_huff_gravity_model",
                "distance_decay_beta": beta,
                "demand_count": len(d_w),
                "center_count": len(c_attr),
                "total_demand": _clean(total_cap, 4),
                "centers": center_summary,
            },
        },
        indent=2,
    )


def calculate_spatial_segregation_indices(
    geojson: Union[str, Dict[str, Any]],
    group_a_field: str,
    group_b_field: str,
) -> str:
    """Compute quantitative spatial segregation metrics across areal units.

    Reports Duncan Dissimilarity Index (D), Interaction (xPy*), Isolation (xPx*), Shannon Entropy Index (H),
    and per-unit Location Quotients (LQ_a, LQ_b).
    """
    if not group_a_field or not group_b_field:
        return _err("group_a_field and group_b_field are required.")
    try:
        feats = _features_of(load_geojson_input(geojson))
    except ValueError as exc:
        return _err(str(exc))

    a_vals, b_vals, valid_feats = [], [], []
    for feat in feats:
        props = dict(feat.get("properties") or {})
        va = to_float(props.get(group_a_field))
        vb = to_float(props.get(group_b_field))
        if va is None or vb is None or va < 0 or vb < 0:
            continue
        a_vals.append(va)
        b_vals.append(vb)
        valid_feats.append(feat)
    if len(valid_feats) < _MIN_SEG_UNITS:
        return _err(f"Need at least {_MIN_SEG_UNITS} spatial units with valid non-negative counts.")

    a = np.array(a_vals, dtype=float)
    b = np.array(b_vals, dtype=float)
    t = a + b
    a_tot = float(a.sum())
    b_tot = float(b.sum())
    grand = a_tot + b_tot
    if a_tot <= _EPS or b_tot <= _EPS:
        return _err("Both groups must have positive total population across the study area.")

    dissim = 0.5 * float(np.sum(np.abs(a / a_tot - b / b_tot)))
    pos = t > _EPS
    interaction = float(np.sum((a[pos] / a_tot) * (b[pos] / t[pos])))
    isolation = float(np.sum((a[pos] / a_tot) * (a[pos] / t[pos])))
    p_a_global = a_tot / grand
    p_b_global = b_tot / grand
    e_global = -(p_a_global * math.log(p_a_global) + p_b_global * math.log(p_b_global))

    p_i = np.where(pos, a / np.maximum(t, _EPS), 0.0)
    q_i = np.where(pos, b / np.maximum(t, _EPS), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        e_i = -(
            np.where(p_i > _EPS, p_i * np.log(np.maximum(p_i, _EPS)), 0.0)
            + np.where(q_i > _EPS, q_i * np.log(np.maximum(q_i, _EPS)), 0.0)
        )
    h_index = float(np.sum((t / grand) * (e_global - e_i) / max(e_global, _EPS)))

    lq_a = np.where(pos, (a / np.maximum(t, _EPS)) / p_a_global, 0.0)
    lq_b = np.where(pos, (b / np.maximum(t, _EPS)) / p_b_global, 0.0)
    out_features = []
    for feat, val_a, val_b in zip(valid_feats, lq_a, lq_b):
        out_props = dict(feat.get("properties") or {})
        out_props["lq_group_a"] = _clean(float(val_a), 4)
        out_props["lq_group_b"] = _clean(float(val_b), 4)
        out_features.append({"type": "Feature", "geometry": feat.get("geometry"), "properties": out_props})

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": out_features,
            "properties": {
                "operation": "calculate_spatial_segregation_indices",
                "unit_count": len(valid_feats),
                "group_a_field": group_a_field,
                "group_b_field": group_b_field,
                "total_group_a": _clean(a_tot, 2),
                "total_group_b": _clean(b_tot, 2),
                "dissimilarity_index_d": _clean(dissim, 6),
                "interaction_index_xpy": _clean(interaction, 6),
                "isolation_index_xpx": _clean(isolation, 6),
                "shannon_entropy_index_h": _clean(h_index, 6),
            },
        },
        indent=2,
    )


def _build_arc_geometry(points: Sequence[Tuple[float, float]]) -> Any:
    segments: List[List[Tuple[float, float]]] = [[points[0]]]
    for pt in points[1:]:
        prev_lon = segments[-1][-1][0]
        if abs(pt[0] - prev_lon) > _ANTIMERIDIAN_JUMP_DEG:
            segments.append([pt])
        else:
            segments[-1].append(pt)
    valid_segs = [seg for seg in segments if len(seg) > 1]
    if len(valid_segs) == 1:
        return LineString(valid_segs[0])
    if len(valid_segs) > 1:
        return MultiLineString(valid_segs)
    return LineString(points)


def generate_great_circle_arcs(
    pairs: Sequence[Dict[str, Any]],
    num_points: int = _DEFAULT_ARC_POINTS,
) -> str:
    """ArcGIS Equivalent: Defense / Cartography -> Geodesic Great-Circle Flight/Shipping Arcs.

    Generates smooth WGS84 ellipsoidal great-circle arcs (`pyproj.Geod.npts`) with automatic antimeridian
    splitting (`MultiLineString` when crossing +/-180 longitude), geodesic distance, and azimuths.
    """
    if not isinstance(pairs, (list, tuple)) or not pairs:
        return _err("pairs must be a non-empty list of {from_lat, from_lon, to_lat, to_lon} objects.")
    if len(pairs) > _MAX_ARC_PAIRS:
        return _err(f"At most {_MAX_ARC_PAIRS} arc pairs are supported per call.")
    n_pts = max(_MIN_ARC_POINTS, min(_MAX_ARC_POINTS, int(num_points)))
    geod = Geod(ellps="WGS84")
    features: List[Dict[str, Any]] = []

    for idx, item in enumerate(pairs):
        if not isinstance(item, dict):
            return _err(f"Pair {idx} must be an object.")
        try:
            lat1, lon1 = float(item["from_lat"]), float(item["from_lon"])
            lat2, lon2 = float(item["to_lat"]), float(item["to_lon"])
        except (KeyError, TypeError, ValueError):
            return _err(f"Pair {idx} requires numeric from_lat, from_lon, to_lat, to_lon.")
        if not (is_valid_lat_lon(lat1, lon1) and is_valid_lat_lon(lat2, lon2)):
            return _err(f"Pair {idx} coordinates out of WGS84 bounds.")

        fwd, back, dist_m = geod.inv(lon1, lat1, lon2, lat2)
        interior = geod.npts(lon1, lat1, lon2, lat2, n_pts - 2)
        pts = [(round(lon1, 6), round(lat1, 6))]
        pts.extend((round(lo, 6), round(la, 6)) for lo, la in interior)
        pts.append((round(lon2, 6), round(lat2, 6)))
        geom = _build_arc_geometry(pts)
        props: Dict[str, Any] = {
            "arc_index": idx,
            "name": item.get("name") or f"arc_{idx + 1}",
            "distance_km": _clean(dist_m / _METERS_PER_KM, 4),
            "forward_azimuth_deg": _clean(fwd % _FULL_CIRCLE_DEG, 3),
            "back_azimuth_deg": _clean(back % _FULL_CIRCLE_DEG, 3),
            "crosses_antimeridian": geom.geom_type == "MultiLineString",
        }
        features.append({"type": "Feature", "geometry": mapping(geom), "properties": props})

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": features,
            "properties": {
                "operation": "generate_great_circle_arcs",
                "arc_count": len(features),
                "total_distance_km": _clean(sum(f["properties"]["distance_km"] for f in features), 3),
                "vertices_per_arc": n_pts,
            },
        },
        indent=2,
    )


def register_tools(registry: Any) -> None:
    """Register urban accessibility, spatial interaction, segregation, and arc tools."""
    registry.register_tool(
        name="calculate_two_step_fca_accessibility",
        description=(
            "Two-Step Floating Catchment Area (2SFCA/E2SFCA) spatial accessibility with binary, Gaussian, "
            "or inverse decay"
        ),
        parameters={
            "type": "object",
            "properties": {
                "demand_geojson": {"description": "Demand centroids/polygons GeoJSON, path, or @layer"},
                "supply_geojson": {"description": "Supply facility GeoJSON, path, or @layer"},
                "demand_weight_field": {"type": "string", "description": "Population/demand field on demand features"},
                "supply_capacity_field": {"type": "string", "description": "Capacity field on supply features"},
                "catchment_km": {"type": "number", "default": 5.0},
                "decay_function": {"type": "string", "enum": list(_DECAY_FUNCTIONS), "default": "gaussian"},
            },
            "required": ["demand_geojson", "supply_geojson", "demand_weight_field", "supply_capacity_field"],
        },
        handler=lambda args: calculate_two_step_fca_accessibility(
            args.get("demand_geojson", ""),
            args.get("supply_geojson", ""),
            str(args.get("demand_weight_field", "")),
            str(args.get("supply_capacity_field", "")),
            float(args.get("catchment_km", 5.0)),
            str(args.get("decay_function", "gaussian")),
        ),
    )
    registry.register_tool(
        name="compute_huff_gravity_model",
        description=(
            "Huff spatial interaction gravity model computing facility patronage probabilities and market share"
        ),
        parameters={
            "type": "object",
            "properties": {
                "demand_geojson": {"description": "Demand locations GeoJSON, path, or @layer"},
                "centers_geojson": {"description": "Competing centers GeoJSON, path, or @layer"},
                "attractiveness_field": {"type": "string"},
                "distance_decay_beta": {"type": "number", "default": 2.0},
                "demand_field": {"type": "string", "description": "Optional demand weight field"},
            },
            "required": ["demand_geojson", "centers_geojson", "attractiveness_field"],
        },
        handler=lambda args: compute_huff_gravity_model(
            args.get("demand_geojson", ""),
            args.get("centers_geojson", ""),
            str(args.get("attractiveness_field", "")),
            float(args.get("distance_decay_beta", 2.0)),
            args.get("demand_field"),
        ),
    )
    registry.register_tool(
        name="calculate_spatial_segregation_indices",
        description="Duncan Dissimilarity (D), Interaction, Isolation, Shannon Entropy, and Location Quotients",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"description": "Areal units GeoJSON, path, or @layer handle"},
                "group_a_field": {"type": "string"},
                "group_b_field": {"type": "string"},
            },
            "required": ["geojson", "group_a_field", "group_b_field"],
        },
        handler=lambda args: calculate_spatial_segregation_indices(
            args.get("geojson", ""),
            str(args.get("group_a_field", "")),
            str(args.get("group_b_field", "")),
        ),
    )
    registry.register_tool(
        name="generate_great_circle_arcs",
        description="Generate smooth WGS84 great-circle geodesic arcs with automatic antimeridian splitting",
        parameters={
            "type": "object",
            "properties": {
                "pairs": {
                    "type": "array",
                    "description": "List of {from_lat, from_lon, to_lat, to_lon, name?} objects",
                    "items": {"type": "object"},
                },
                "num_points": {"type": "integer", "default": _DEFAULT_ARC_POINTS},
            },
            "required": ["pairs"],
        },
        handler=lambda args: generate_great_circle_arcs(
            args.get("pairs") or [],
            int(args.get("num_points", _DEFAULT_ARC_POINTS)),
        ),
    )
