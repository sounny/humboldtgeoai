"""Spatial Relationships Toolbox: Geary's C autocorrelation and Near-feature proximity tables.

Open-standards equivalents of ArcGIS Spatial Statistics and Analysis proximity tools:
- spatial_autocorrelation_gearys_c: global Geary's C with row-standardized KNN/distance-band/Queen/Rook weights,
  z-scores under normality and randomization (Cliff & Ord 1981), and optional seeded permutation inference.
- find_nearest_features: Generate Near Table (k nearest features by geodesic distance, with connector lines,
  distances, azimuths, and attributes).

Results derive only from the supplied features. Nothing is fabricated.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import shapely
from pyproj import CRS, Geod, Transformer
from shapely.geometry import LineString, Point, mapping, shape
from shapely.ops import nearest_points, transform as shapely_transform

from humboldt_geoai.pysal_stats_tools import build_spatial_weights_contiguity
from humboldt_geoai.tool_common import (
    error_json as _err,
    features_of as _features_of,
    haversine_matrix_km,
    json_safe as _json_safe,
    round_or_none as _clean,
    to_float,
)
from humboldt_geoai.validation import load_geojson_input

__all__ = ["spatial_autocorrelation_gearys_c", "find_nearest_features", "register_tools"]

_EPS = 1e-12
_MIN_FEATURES = 4
_MAX_GEARY_FEATURES = 3000
_MAX_PERMUTATION_FEATURES = 1500
_MAX_PERMUTATIONS = 999
_DEFAULT_SEED = 42
_DEFAULT_KNN = 8
_SIGNIFICANCE = 0.05
_MAX_NEAR_PAIRS = 4_000_000
_MAX_K = 20
_MAX_SPAN_KM = 6000.0
_METERS_PER_KM = 1000.0
_WEIGHT_TYPES = ("knn", "distance_band", "queen", "rook")


# ---------------------------------------------------------------------------
# Geary's C
# ---------------------------------------------------------------------------


def _row_standardize(adj: np.ndarray) -> np.ndarray:
    sums = adj.sum(axis=1)
    out = np.zeros_like(adj, dtype=float)
    nonzero = sums > _EPS
    out[nonzero] = adj[nonzero] / sums[nonzero][:, None]
    return out


def _knn_adjacency(dist: np.ndarray, k: int) -> np.ndarray:
    n = dist.shape[0]
    adj = np.zeros((n, n))
    masked = dist + np.diag(np.full(n, np.inf))
    nearest = np.argsort(masked, axis=1)[:, :k]
    adj[np.repeat(np.arange(n), k), nearest.ravel()] = 1.0
    return adj


def _contiguity_adjacency(geojson: Any, criterion: str, n: int) -> np.ndarray:
    payload = json.loads(build_spatial_weights_contiguity(geojson, criterion))
    if "error" in payload:
        raise ValueError(payload["error"])
    adj = np.zeros((n, n))
    for key, neighbors in payload["neighbors"].items():
        for j in neighbors:
            adj[int(key), int(j)] = 1.0
    return adj


def _build_adjacency(
    kind: str, coords: np.ndarray, k_neighbors: int, threshold_km: Optional[float], geojson: Any
) -> np.ndarray:
    n = len(coords)
    if kind in ("queen", "rook"):
        return _contiguity_adjacency(geojson, kind, n)
    dist = haversine_matrix_km(coords, coords)
    if kind == "knn":
        if not 1 <= k_neighbors < n:
            raise ValueError(f"k_neighbors must be between 1 and {n - 1}.")
        return _knn_adjacency(dist, k_neighbors)
    if threshold_km is None or float(threshold_km) <= 0:
        raise ValueError("distance_threshold_km must be positive for distance_band weights.")
    return ((dist > 0) & (dist <= float(threshold_km))).astype(float)


def _geary_numerator(x: np.ndarray, w: np.ndarray) -> float:
    """Return sum_ij w_ij (x_i - x_j)^2 using row/column sums and one quadratic form."""
    return float((x**2) @ (w.sum(axis=1) + w.sum(axis=0)) - 2.0 * x @ w @ x)


def _geary_moments(x: np.ndarray, w: np.ndarray) -> Dict[str, float]:
    """Geary's C with its expectation and variances under normality and randomization (Cliff & Ord)."""
    n = len(x)
    z = x - x.mean()
    s0 = float(w.sum())
    s1 = 0.5 * float(((w + w.T) ** 2).sum())
    s2 = float(((w.sum(axis=1) + w.sum(axis=0)) ** 2).sum())
    m2 = float((z**2).sum())
    c = (n - 1) * _geary_numerator(x, w) / (2.0 * s0 * m2)
    kurt = n * float((z**4).sum()) / m2**2
    var_norm = ((2.0 * s1 + s2) * (n - 1) - 4.0 * s0**2) / (2.0 * (n + 1) * s0**2)
    num = (
        (n - 1) * s1 * (n**2 - 3 * n + 3 - (n - 1) * kurt)
        - 0.25 * (n - 1) * s2 * (n**2 + 3 * n - 6 - (n**2 - n + 2) * kurt)
        + s0**2 * (n**2 - 3 - (n - 1) ** 2 * kurt)
    )
    var_rand = num / (n * (n - 2) * (n - 3) * s0**2)
    return {"c": c, "var_normality": var_norm, "var_randomization": var_rand, "s0": s0, "m2": m2}


def _permutation_p(x: np.ndarray, w: np.ndarray, moments: Dict[str, float], perms: int, seed: int) -> Dict[str, Any]:
    n = len(x)
    rng = np.random.default_rng(seed)
    order = np.argsort(rng.random((perms, n)), axis=1)
    xp = x[order]
    rc = w.sum(axis=1) + w.sum(axis=0)
    quad = np.einsum("ij,ij->i", xp @ w, xp)
    num = (xp**2) @ rc - 2.0 * quad
    c_sim = (n - 1) * num / (2.0 * moments["s0"] * moments["m2"])
    extreme = int(np.sum(np.abs(c_sim - 1.0) >= abs(moments["c"] - 1.0) - _EPS))
    return {
        "permutations": perms,
        "seed": seed,
        "p_value_two_sided": _clean((extreme + 1) / (perms + 1), 6),
        "simulated_mean": _clean(float(c_sim.mean()), 6),
        "simulated_variance": _clean(float(c_sim.var(ddof=1)), 8),
    }


def _p_from_z(z_score: float) -> float:
    return math.erfc(abs(z_score) / math.sqrt(2.0))


def _geary_inputs_error(kind: str, perms: int, n: int) -> Optional[str]:
    if kind not in _WEIGHT_TYPES:
        return f"weights must be one of {list(_WEIGHT_TYPES)}."
    if perms < 0 or perms > _MAX_PERMUTATIONS:
        return f"permutations must be between 0 and {_MAX_PERMUTATIONS}."
    if n < _MIN_FEATURES:
        return f"Geary's C needs at least {_MIN_FEATURES} features with finite values (got {n})."
    if n > _MAX_GEARY_FEATURES or (perms and n > _MAX_PERMUTATION_FEATURES):
        return f"Too many features for this analysis (got {n}); reduce the layer or set permutations to 0."
    return None


def _geary_samples(gj: Dict[str, Any], field: str, contiguity: bool) -> Tuple[np.ndarray, np.ndarray]:
    """Return centroids and values; contiguity weights need every feature to be usable to keep indices aligned."""
    coords, vals, skipped = [], [], 0
    feats = _features_of(gj)
    for feat in feats:
        value = to_float((feat.get("properties") or {}).get(field))
        geom = shape(feat["geometry"]) if feat.get("geometry") else None
        if value is None or geom is None or geom.is_empty:
            skipped += 1
            continue
        coords.append([float(geom.centroid.x), float(geom.centroid.y)])
        vals.append(value)
    if contiguity and skipped:
        raise ValueError("Queen/Rook weights need every feature to have a geometry and a finite value.")
    return np.array(coords, dtype=float), np.array(vals, dtype=float)


def spatial_autocorrelation_gearys_c(
    geojson_data: Union[str, Dict[str, Any]],
    value_field: str,
    weights: str = "knn",
    k_neighbors: int = _DEFAULT_KNN,
    distance_threshold_km: Optional[float] = None,
    permutations: int = 0,
    seed: int = _DEFAULT_SEED,
) -> str:
    """ArcGIS Equivalent: PySAL esda.Geary (complements Global Moran's I; more sensitive to local differences).

    Global Geary's C = (n-1) * sum_ij w_ij (x_i - x_j)^2 / (2 * S0 * sum (x_i - mean)^2) with row-standardized
    weights. E[C] = 1; C < 1 means positive spatial autocorrelation (similar neighbors), C > 1 negative. Reports
    z-scores and two-sided p-values under normality and randomization; set `permutations` (<= 999) for a seeded
    permutation p-value. `weights`: knn, distance_band (km), queen, or rook (polygons).
    """
    if not value_field:
        return _err("value_field is required.")
    kind = (weights or "knn").strip().lower()
    try:
        gj = load_geojson_input(geojson_data)
        coords, values = _geary_samples(gj, value_field, kind in ("queen", "rook"))
        problem = _geary_inputs_error(kind, int(permutations), len(values))
        if problem:
            raise ValueError(problem)
        if float(np.ptp(values)) <= _EPS:
            raise ValueError("All values are identical; Geary's C is undefined.")
        adj = _build_adjacency(kind, coords, int(k_neighbors), distance_threshold_km, gj)
    except ValueError as exc:
        return _err(str(exc))

    islands = int(np.sum(adj.sum(axis=1) <= _EPS))
    if islands == len(values):
        return _err("Weights matrix has no neighbor links; increase k_neighbors or distance_threshold_km.")
    w = _row_standardize(adj)
    mom = _geary_moments(values, w)
    result: Dict[str, Any] = {
        "operation": "spatial_autocorrelation_gearys_c",
        "value_field": value_field,
        "weights": kind,
        "feature_count": len(values),
        "island_count": islands,
        "gearys_c": _clean(mom["c"], 6),
        "expected_c": 1.0,
    }
    for label, var in (("normality", mom["var_normality"]), ("randomization", mom["var_randomization"])):
        z_score = (mom["c"] - 1.0) / math.sqrt(var) if var > _EPS else None
        result[f"z_score_{label}"] = _clean(z_score, 5) if z_score is not None else None
        result[f"p_value_{label}"] = _clean(_p_from_z(z_score), 6) if z_score is not None else None
    z_rand = result["z_score_randomization"]
    significant = z_rand is not None and _p_from_z(z_rand) < _SIGNIFICANCE
    pattern = "positive spatial autocorrelation (clustered)" if mom["c"] < 1.0 else "negative spatial autocorrelation"
    result["interpretation"] = (
        f"C = {mom['c']:.4f}: {pattern}, significant at 0.05 (randomization)."
        if significant
        else f"C = {mom['c']:.4f}: not significantly different from spatial randomness at 0.05 (randomization)."
    )
    if int(permutations) > 0:
        result["permutation_test"] = _permutation_p(values, w, mom, int(permutations), int(seed))
    return json.dumps(result, indent=2)


# ---------------------------------------------------------------------------
# find_nearest_features
# ---------------------------------------------------------------------------


def _geometry_list(geojson_data: Any, label: str) -> Tuple[List[Any], List[Dict[str, Any]]]:
    geoms, props = [], []
    for feat in _features_of(load_geojson_input(geojson_data)):
        geom = shape(feat["geometry"]) if feat.get("geometry") else None
        if geom is not None and not geom.is_empty:
            geoms.append(geom)
            props.append(dict(feat.get("properties") or {}))
    if not geoms:
        raise ValueError(f"{label} contains no valid geometries.")
    return geoms, props


def _aeqd(geoms: Sequence[Any]) -> Tuple[Transformer, Transformer]:
    xs, ys = [], []
    for g in geoms:
        minx, miny, maxx, maxy = g.bounds
        xs.extend([minx, maxx])
        ys.extend([miny, maxy])
    lon0, lat0 = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
    span = float(haversine_matrix_km(np.array([[min(xs), min(ys)]]), np.array([[max(xs), max(ys)]]))[0, 0])
    if span > _MAX_SPAN_KM:
        raise ValueError(f"Layers span {span:.0f} km; subset them to a regional extent (<= {_MAX_SPAN_KM:.0f} km).")
    crs = CRS.from_proj4(f"+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m +no_defs")
    return (
        Transformer.from_crs("EPSG:4326", crs, always_xy=True),
        Transformer.from_crs(crs, "EPSG:4326", always_xy=True),
    )


def _prefixed(props: Dict[str, Any], prefix: str) -> Dict[str, Any]:
    return {f"{prefix}{key}": _json_safe(value) for key, value in props.items()}


def _near_feature(
    geod: Geod, inv: Transformer, p_in: Any, p_near: Any, meta: Dict[str, Any], extra: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    lon1, lat1 = inv.transform(p_in.x, p_in.y)
    lon2, lat2 = inv.transform(p_near.x, p_near.y)
    az, _, dist_m = geod.inv(lon1, lat1, lon2, lat2)
    if meta["max_m"] is not None and dist_m > meta["max_m"]:
        return None
    geometry = (
        mapping(Point(lon1, lat1)) if dist_m <= _EPS else mapping(LineString([(lon1, lat1), (lon2, lat2)]))
    )
    props = {
        "input_index": meta["input_index"],
        "near_index": meta["near_index"],
        "rank": meta["rank"],
        "distance_m": _clean(dist_m, 3),
        "distance_km": _clean(dist_m / _METERS_PER_KM, 6),
        "azimuth_deg": _clean(az % 360.0, 4),
    }
    props.update(extra)
    return {"type": "Feature", "geometry": geometry, "properties": props}


def find_nearest_features(
    input_geojson: Union[str, Dict[str, Any]],
    near_geojson: Union[str, Dict[str, Any]],
    k_nearest: int = 1,
    max_distance_km: Optional[float] = None,
    include_attributes: bool = True,
) -> str:
    """ArcGIS Equivalent: Analysis Tools -> Proximity -> Generate Near Table.

    For every input feature, finds the `k_nearest` features in the near layer. Candidates are ranked by planar
    distance in a local azimuthal equidistant projection, and each reported distance and azimuth is the geodesic
    (WGS84) distance between the two closest points of the feature pair. Returns connector lines (points when the
    features touch) with rank, distance_m, distance_km, azimuth_deg and optional `from_*`/`near_*` attributes.
    Optional `max_distance_km` drops farther matches.
    """
    k = int(k_nearest)
    if k < 1 or k > _MAX_K:
        return _err(f"k_nearest must be between 1 and {_MAX_K}.")
    if max_distance_km is not None and float(max_distance_km) <= 0:
        return _err("max_distance_km must be positive.")
    try:
        in_geoms, in_props = _geometry_list(input_geojson, "input_geojson")
        near_geoms, near_props = _geometry_list(near_geojson, "near_geojson")
        if len(in_geoms) * len(near_geoms) > _MAX_NEAR_PAIRS:
            raise ValueError(f"input x near feature pairs exceed {_MAX_NEAR_PAIRS}; reduce one of the layers.")
        fwd, inv = _aeqd(in_geoms + near_geoms)
    except ValueError as exc:
        return _err(str(exc))

    proj_in = [shapely_transform(fwd.transform, g) for g in in_geoms]
    proj_near = [shapely_transform(fwd.transform, g) for g in near_geoms]
    near_arr = np.array(proj_near, dtype=object)
    geod = Geod(ellps="WGS84")
    max_m = float(max_distance_km) * _METERS_PER_KM if max_distance_km is not None else None
    features: List[Dict[str, Any]] = []
    unmatched = 0
    for i, g in enumerate(proj_in):
        order = np.argsort(shapely.distance(g, near_arr))[:k]
        found = 0
        for rank, j in enumerate(order, start=1):
            p_in, p_near = nearest_points(g, proj_near[int(j)])
            extra = {}
            if include_attributes:
                extra = {**_prefixed(in_props[i], "from_"), **_prefixed(near_props[int(j)], "near_")}
            meta = {"input_index": i, "near_index": int(j), "rank": rank, "max_m": max_m}
            feat = _near_feature(geod, inv, p_in, p_near, meta, extra)
            if feat is not None:
                features.append(feat)
                found += 1
        unmatched += 0 if found else 1
    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": features,
            "properties": {
                "operation": "find_nearest_features",
                "input_count": len(in_geoms),
                "near_count": len(near_geoms),
                "k_nearest": k,
                "max_distance_km": max_distance_km,
                "match_count": len(features),
                "inputs_without_match": unmatched,
                "mean_distance_km": _clean(
                    float(np.mean([f["properties"]["distance_km"] for f in features])), 6
                )
                if features
                else None,
            },
        },
        indent=2,
    )


def register_tools(registry: Any) -> None:
    """Register this toolbox's tools on a ToolRegistry."""
    registry.register_tool(
        name="spatial_autocorrelation_gearys_c",
        description="Global Geary's C spatial autocorrelation with KNN/distance-band/Queen/Rook weights, z-scores, "
        "and optional permutation p-value",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"description": "GeoJSON features, path, or @layer handle"},
                "value_field": {"type": "string"},
                "weights": {"type": "string", "enum": list(_WEIGHT_TYPES), "default": "knn"},
                "k_neighbors": {"type": "integer", "default": _DEFAULT_KNN},
                "distance_threshold_km": {"type": "number", "description": "Required for distance_band weights"},
                "permutations": {"type": "integer", "default": 0, "description": "0-999 seeded permutations"},
                "seed": {"type": "integer", "default": _DEFAULT_SEED},
            },
            "required": ["geojson", "value_field"],
        },
        handler=lambda args: spatial_autocorrelation_gearys_c(
            args.get("geojson", ""),
            str(args.get("value_field", "")),
            str(args.get("weights", "knn")),
            int(args.get("k_neighbors", _DEFAULT_KNN)),
            float(args["distance_threshold_km"]) if args.get("distance_threshold_km") is not None else None,
            int(args.get("permutations", 0)),
            int(args.get("seed", _DEFAULT_SEED)),
        ),
    )
    registry.register_tool(
        name="find_nearest_features",
        description="Generate Near Table: k nearest features in a second layer with geodesic distances, azimuths, "
        "connector lines, and attributes",
        parameters={
            "type": "object",
            "properties": {
                "input_geojson": {"description": "Input features, path, or @layer handle"},
                "near_geojson": {"description": "Candidate near features, path, or @layer handle"},
                "k_nearest": {"type": "integer", "default": 1, "description": "Matches per input feature (1-20)"},
                "max_distance_km": {"type": "number", "description": "Drop matches farther than this"},
                "include_attributes": {"type": "boolean", "default": True},
            },
            "required": ["input_geojson", "near_geojson"],
        },
        handler=lambda args: find_nearest_features(
            args.get("input_geojson", ""),
            args.get("near_geojson", ""),
            int(args.get("k_nearest", 1)),
            float(args["max_distance_km"]) if args.get("max_distance_km") is not None else None,
            bool(args.get("include_attributes", True)),
        ),
    )
