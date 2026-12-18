"""Geometry Shape Metrics & Sampling Design Toolbox.

Open-standards equivalents of ArcGIS geometry attribute and sampling tools:
- calculate_shape_metrics: Compactness (Polsby-Popper, Schwartzberg, Reock), convexity, FRAGSTATS SHAPE/FRAC.
- generate_sampling_locations: Create Random Points / Spatial Sampling Locations (random, systematic, stratified).

Outputs derive only from caller-supplied features. Sampling locations are a reproducible, seeded survey *design*,
not simulated observations.
"""

from __future__ import annotations

import json
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import shapely
from pyproj import Geod, Transformer
from shapely.geometry import Point, box, mapping, shape
from shapely.ops import transform as shapely_transform, unary_union

from humboldt_geoai.tool_common import (
    error_json as _err,
    features_of as _features_of,
    geodesic_polygon_area_m2 as _geodesic_polygon_area_m2,
    geometry_parts as _geometry_parts,
    round_or_none as _clean,
)
from humboldt_geoai.validation import detect_utm_epsg, load_geojson_input

__all__ = ["calculate_shape_metrics", "generate_sampling_locations"]

_EPS = 1e-12
_METERS_PER_KM = 1000.0
_SQ_METERS_PER_SQ_KM = 1_000_000.0
_MAX_SAMPLES = 10000
_MAX_SAMPLE_ATTEMPTS_FACTOR = 200
_MAX_SPACING_ITER = 40
_MIN_BATCH = 64
_MIN_FRAC_AREA_M2 = 1.0
_SPACING_LOW_FACTOR = 0.25
_SPACING_HIGH_FACTOR = 4.0
_DEFAULT_SEED = 42


# ---------------------------------------------------------------------------
# calculate_shape_metrics
# ---------------------------------------------------------------------------


def _shape_properties(geom: Any, geod: Geod) -> Dict[str, Any]:
    kind = geom.geom_type
    props: Dict[str, Any] = {"geometry_type": kind}
    if kind in ("Polygon", "MultiPolygon"):
        props.update(_polygon_metrics(geom, geod))
        props["vertex_count"] = int(shapely.get_num_coordinates(geom))
        props["hole_count"] = sum(len(p.interiors) for p in _geometry_parts(geom))
    elif kind in ("LineString", "MultiLineString"):
        props.update(_line_metrics(geom, geod))
        props["vertex_count"] = int(shapely.get_num_coordinates(geom))
    return props


def _utm_transformer(geom: Any) -> Transformer:
    centroid = geom.centroid
    epsg = detect_utm_epsg(float(centroid.y), float(centroid.x))
    return Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)


def _polygon_metrics(geom: Any, geod: Geod) -> Dict[str, Any]:
    area_m2 = _geodesic_polygon_area_m2(geod, geom)
    perimeter_m = 0.0
    for part in _geometry_parts(geom):
        perimeter_m += float(geod.geometry_length(part.boundary))
    metrics: Dict[str, Any] = {
        "area_km2": _clean(area_m2 / _SQ_METERS_PER_SQ_KM, 9),
        "perimeter_km": _clean(perimeter_m / _METERS_PER_KM, 9),
    }
    if area_m2 <= _EPS or perimeter_m <= _EPS:
        return metrics
    projected = shapely_transform(_utm_transformer(geom).transform, geom)
    proj_area = float(projected.area)
    hull_area = float(projected.convex_hull.area)
    circle_area = math.pi * float(shapely.minimum_bounding_radius(projected)) ** 2
    rect = shapely.minimum_rotated_rectangle(projected)
    xs, ys = rect.exterior.coords.xy
    sides = sorted(
        [math.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i]) for i in range(2)]
    )
    metrics.update(
        {
            "polsby_popper": _clean(4.0 * math.pi * area_m2 / perimeter_m**2),
            "schwartzberg": _clean(2.0 * math.sqrt(math.pi * area_m2) / perimeter_m),
            "reock": _clean(proj_area / circle_area) if circle_area > _EPS else None,
            "convexity_solidity": _clean(proj_area / hull_area) if hull_area > _EPS else None,
            "elongation": _clean(1.0 - sides[0] / sides[1]) if sides[1] > _EPS else None,
            "shape_index": _clean(0.25 * perimeter_m / math.sqrt(area_m2)),
            "fractal_dimension": _clean(2.0 * math.log(0.25 * perimeter_m) / math.log(area_m2))
            if area_m2 > _MIN_FRAC_AREA_M2
            else None,
        }
    )
    return metrics


def _line_metrics(geom: Any, geod: Geod) -> Dict[str, Any]:
    length_m = float(geod.geometry_length(geom))
    metrics: Dict[str, Any] = {"length_km": _clean(length_m / _METERS_PER_KM, 9)}
    parts = list(_geometry_parts(geom))
    if len(parts) == 1 and length_m > _EPS:
        coords = list(parts[0].coords)
        chord = geod.inv(coords[0][0], coords[0][1], coords[-1][0], coords[-1][1])[2]
        metrics["sinuosity"] = _clean(length_m / chord) if chord > _EPS else None
    return metrics


def calculate_shape_metrics(geojson_data: Union[str, Dict[str, Any]]) -> str:
    """ArcGIS Equivalent: Data Management Tools -> Features -> Add Geometry Attributes (+ compactness indices).

    Per feature: geodesic area/perimeter or length plus shape indices. Polygons: Polsby-Popper (4*pi*A/P^2),
    Schwartzberg (2*sqrt(pi*A)/P), Reock (A / minimum bounding circle), convexity/solidity (A / convex hull),
    elongation (1 - short/long side of the minimum rotated rectangle), FRAGSTATS SHAPE (0.25*P/sqrt(A)) and
    FRAC (2*ln(0.25*P)/ln(A)). Lines: length and sinuosity. Ratios use a per-feature UTM projection.
    """
    try:
        feats = _features_of(load_geojson_input(geojson_data))
    except ValueError as exc:
        return _err(str(exc))
    if not feats:
        return _err("No features found.")
    geod = Geod(ellps="WGS84")
    out_features: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    for feat in feats:
        geom = shape(feat["geometry"]) if feat.get("geometry") else None
        if geom is None or geom.is_empty:
            continue
        counts[geom.geom_type] = counts.get(geom.geom_type, 0) + 1
        props = dict(feat.get("properties") or {})
        props.update(_shape_properties(geom, geod))
        out_features.append({"type": "Feature", "geometry": feat["geometry"], "properties": props})
    if not out_features:
        return _err("No non-empty geometries found.")
    pp_values = [
        f["properties"]["polsby_popper"] for f in out_features if f["properties"].get("polsby_popper") is not None
    ]
    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": out_features,
            "properties": {
                "operation": "calculate_shape_metrics",
                "feature_count": len(out_features),
                "geometry_type_counts": counts,
                "mean_polsby_popper": _clean(float(np.mean(pp_values))) if pp_values else None,
            },
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# generate_sampling_locations
# ---------------------------------------------------------------------------


def _allocate_counts(areas: Sequence[float], total: int) -> List[int]:
    """Largest-remainder allocation of `total` samples proportional to polygon areas."""
    weights = np.array(areas, dtype=float)
    shares = weights / weights.sum() * total
    counts = np.floor(shares).astype(int)
    for idx in np.argsort(-(shares - counts))[: total - int(counts.sum())]:
        counts[idx] += 1
    return [int(c) for c in counts]


def _far_enough(x: float, y: float, taken: List[Tuple[float, float]], min_dist: Optional[float]) -> bool:
    if not min_dist or not taken:
        return True
    pts = np.array(taken)
    return bool(np.min(np.hypot(pts[:, 0] - x, pts[:, 1] - y)) >= min_dist)


def _sample_random(geom: Any, n: int, rng: np.random.Generator, min_dist: Optional[float]) -> List[Tuple[float, float]]:
    minx, miny, maxx, maxy = geom.bounds
    taken: List[Tuple[float, float]] = []
    drawn = 0
    limit = max(n, 1) * _MAX_SAMPLE_ATTEMPTS_FACTOR
    while len(taken) < n and drawn < limit:
        batch = max(_MIN_BATCH, n * 4)
        xs = rng.uniform(minx, maxx, batch)
        ys = rng.uniform(miny, maxy, batch)
        drawn += batch
        inside = shapely.contains_xy(geom, xs, ys)
        for x, y in zip(xs[inside], ys[inside]):
            if len(taken) >= n:
                break
            if _far_enough(float(x), float(y), taken, min_dist):
                taken.append((float(x), float(y)))
    return taken


def _grid_points(geom: Any, spacing: float, ox: float, oy: float) -> List[Tuple[float, float]]:
    minx, miny, maxx, maxy = geom.bounds
    xs = np.arange(minx + ox * spacing, maxx, spacing)
    ys = np.arange(miny + oy * spacing, maxy, spacing)
    gx, gy = np.meshgrid(xs, ys)
    inside = shapely.contains_xy(geom, gx.ravel(), gy.ravel())
    return [(float(x), float(y)) for x, y in zip(gx.ravel()[inside], gy.ravel()[inside])]


def _sample_systematic(
    geom: Any, n: int, rng: np.random.Generator, _min_dist: Optional[float]
) -> List[Tuple[float, float]]:
    ox, oy = float(rng.uniform()), float(rng.uniform())
    spacing = math.sqrt(geom.area / max(n, 1))
    lo, hi = spacing * _SPACING_LOW_FACTOR, spacing * _SPACING_HIGH_FACTOR
    best = _grid_points(geom, spacing, ox, oy)
    for _ in range(_MAX_SPACING_ITER):
        if len(best) == n:
            break
        if len(best) > n:
            lo = spacing
        else:
            hi = spacing
        spacing = 0.5 * (lo + hi)
        best = _grid_points(geom, spacing, ox, oy)
    return best


def _sample_stratified(
    geom: Any, n: int, rng: np.random.Generator, _min_dist: Optional[float]
) -> List[Tuple[float, float]]:
    minx, miny, maxx, maxy = geom.bounds
    side = math.sqrt(geom.area / max(n, 1))
    cols = max(1, int(math.ceil((maxx - minx) / side)))
    rows = max(1, int(math.ceil((maxy - miny) / side)))
    dx, dy = (maxx - minx) / cols, (maxy - miny) / rows
    cells: List[Tuple[float, Any]] = []
    for r in range(rows):
        for c in range(cols):
            piece = geom.intersection(box(minx + c * dx, miny + r * dy, minx + (c + 1) * dx, miny + (r + 1) * dy))
            if not piece.is_empty and piece.area > _EPS:
                cells.append((float(piece.area), piece))
    cells.sort(key=lambda item: -item[0])
    points: List[Tuple[float, float]] = []
    for _, piece in cells[:n]:
        picked = _sample_random(piece, 1, rng, None)
        points.extend(picked)
    return points


_SAMPLERS: Dict[str, Callable[..., List[Tuple[float, float]]]] = {
    "random": _sample_random,
    "systematic": _sample_systematic,
    "stratified": _sample_stratified,
}


def _polygon_units(feats: Sequence[Dict[str, Any]]) -> List[Tuple[int, Any]]:
    units: List[Tuple[int, Any]] = []
    for idx, feat in enumerate(feats):
        if not feat.get("geometry"):
            continue
        geom = shape(feat["geometry"])
        if geom.geom_type in ("Polygon", "MultiPolygon") and not geom.is_empty and geom.area > 0:
            units.append((idx, geom))
    return units


def _check_sampling_args(n_points: Any, method: str, min_distance_m: Optional[float]) -> Optional[str]:
    if method not in _SAMPLERS:
        return f"method must be one of {sorted(_SAMPLERS)}."
    try:
        total = int(n_points)
    except (TypeError, ValueError):
        return "n_points must be an integer."
    if total < 1 or total > _MAX_SAMPLES:
        return f"n_points must be between 1 and {_MAX_SAMPLES}."
    if min_distance_m is not None and float(min_distance_m) < 0:
        return "min_distance_m must be non-negative."
    return None


def _run_sampler(
    projected: Sequence[Tuple[int, Any]],
    counts: Sequence[int],
    sampler: Callable[..., List[Tuple[float, float]]],
    rng: np.random.Generator,
    min_dist: Optional[float],
) -> List[Tuple[int, float, float]]:
    """Run `sampler` per polygon, returning (source_feature_index, x, y) tuples in projected metres."""
    points: List[Tuple[int, float, float]] = []
    for (src_idx, geom), count in zip(projected, counts):
        if count >= 1:
            points.extend((src_idx, x, y) for x, y in sampler(geom, count, rng, min_dist))
    return points


def generate_sampling_locations(
    geojson_data: Union[str, Dict[str, Any]],
    n_points: int,
    method: str = "random",
    seed: Optional[int] = 42,
    min_distance_m: Optional[float] = None,
    per_feature: bool = False,
) -> str:
    """ArcGIS Equivalent: Data Management Tools -> Sampling -> Create Random Points / Create Spatial Sampling Locations.

    Generates survey sample points inside polygon features in a local UTM projection. `method`: 'random'
    (uniform, optional `min_distance_m` dart-throwing), 'systematic' (regular grid with random offset, spacing
    tuned toward `n_points`), or 'stratified' (one random point per grid stratum). `n_points` is split across
    polygons proportional to area, or applied to each polygon when `per_feature` is true. Results are seeded and
    reproducible (`seed`); this is a sampling design, not simulated data.
    """
    kind = (method or "random").strip().lower()
    problem = _check_sampling_args(n_points, kind, min_distance_m)
    if problem:
        return _err(problem)
    total = int(n_points)
    try:
        units = _polygon_units(_features_of(load_geojson_input(geojson_data)))
    except ValueError as exc:
        return _err(str(exc))
    if not units:
        return _err("No Polygon/MultiPolygon features with positive area found.")

    centroid = unary_union([g for _, g in units]).centroid
    epsg = detect_utm_epsg(float(centroid.y), float(centroid.x))
    fwd = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    inv = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    projected = [(idx, shapely_transform(fwd.transform, g)) for idx, g in units]
    total_requested = total * len(projected) if per_feature else total
    if total_requested > _MAX_SAMPLES:
        return _err(f"Requested {total_requested} samples exceeds the cap of {_MAX_SAMPLES}.")
    counts = [total] * len(projected) if per_feature else _allocate_counts([g.area for _, g in projected], total)

    rng = np.random.default_rng(int(seed) if seed is not None else _DEFAULT_SEED)
    min_dist = float(min_distance_m) if min_distance_m else None
    features: List[Dict[str, Any]] = []
    for src_idx, x, y in _run_sampler(projected, counts, _SAMPLERS[kind], rng, min_dist):
        lon, lat = inv.transform(x, y)
        features.append(
            {
                "type": "Feature",
                "geometry": mapping(Point(lon, lat)),
                "properties": {
                    "sample_id": len(features) + 1,
                    "source_feature_index": src_idx,
                    "method": kind,
                    "lon": round(lon, 7),
                    "lat": round(lat, 7),
                },
            }
        )
    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": features,
            "properties": {
                "operation": "generate_sampling_locations",
                "method": kind,
                "seed": int(seed) if seed is not None else _DEFAULT_SEED,
                "projection_epsg": epsg,
                "requested_points": total_requested,
                "generated_points": len(features),
                "polygon_count": len(projected),
                "min_distance_m": min_dist,
                "per_feature": bool(per_feature),
            },
        },
        indent=2,
    )


def register_tools(registry: Any) -> None:
    """Register this toolbox's tools on a ToolRegistry."""
    registry.register_tool(
        name="calculate_shape_metrics",
        description=(
            "Geodesic area/perimeter/length plus compactness indices (Polsby-Popper, Schwartzberg, Reock), "
            "convexity, elongation, FRAGSTATS SHAPE/FRAC and line sinuosity per feature"
        ),
        parameters={
            "type": "object",
            "properties": {"geojson": {"description": "GeoJSON polygons/lines, file path, or @layer handle"}},
            "required": ["geojson"],
        },
        handler=lambda args: calculate_shape_metrics(args.get("geojson", "")),
    )
    registry.register_tool(
        name="generate_sampling_locations",
        description=(
            "Generate reproducible survey sample points inside polygons (random with optional minimum spacing, "
            "systematic grid, or stratified)"
        ),
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"description": "Polygon GeoJSON, file path, or @layer handle"},
                "n_points": {"type": "integer", "description": "Number of sample points (max 10000)"},
                "method": {"type": "string", "enum": ["random", "systematic", "stratified"], "default": "random"},
                "seed": {"type": "integer", "default": 42, "description": "Random seed for reproducibility"},
                "min_distance_m": {"type": "number", "description": "Minimum spacing between random points (meters)"},
                "per_feature": {"type": "boolean", "default": False, "description": "Apply n_points to each polygon"},
            },
            "required": ["geojson", "n_points"],
        },
        handler=lambda args: generate_sampling_locations(
            args.get("geojson", ""),
            int(args.get("n_points", 0)),
            str(args.get("method", "random")),
            int(args["seed"]) if args.get("seed") is not None else _DEFAULT_SEED,
            float(args["min_distance_m"]) if args.get("min_distance_m") is not None else None,
            bool(args.get("per_feature", False)),
        ),
    )
