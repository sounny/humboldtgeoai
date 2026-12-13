"""PySAL-inspired spatial statistics, LISA, choropleth classification, and clustering tools."""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import transform as shapely_transform
from shapely.strtree import STRtree

from humboldt_geoai.spatial_stats import _extract_features_and_centroids, _haversine_distance_matrix_km
from humboldt_geoai.validation import detect_utm_epsg, load_geojson_input

__all__ = [
    "local_morans_i_lisa",
    "classify_choropleth_breaks",
    "ripleys_k_function",
    "build_spatial_weights_contiguity",
    "spatial_clustering_kmeans",
]

_EPS = 1e-12
_METERS_PER_KM = 1000.0
_SQ_METERS_PER_SQ_KM = 1_000_000.0
_MIN_LISA_FEATURES = 4
_DEFAULT_KNN = 4
_DEFAULT_PERMUTATIONS = 999
_MAX_PERMUTATIONS = 4999
_DEFAULT_SIG = 0.05
_HALF = 0.5
_MIN_CLASSES = 2
_MAX_CLASSES = 12
_DEFAULT_CLASSES = 5
_MIN_RIPLEY_POINTS = 4
_DEFAULT_RIPLEY_STEPS = 10
_MAX_RIPLEY_STEPS = 50
_DEFAULT_RIPLEY_PERMS = 99
_MAX_RIPLEY_PERMS = 499
_MIN_CLUSTER_COUNT = 2
_DEFAULT_CLUSTERS = 5
_MAX_KMEANS_ITER = 300
_MIN_CONTIGUITY_NEIGHBORS = 1
_DEFAULT_TOLERANCE_KM = 0.05
_HEAD_TAIL_SPLIT = 0.4
_CHOROPLETH_PALETTE = (
    "#eff3ff",
    "#c6dbef",
    "#9ecae1",
    "#6baed6",
    "#4292c6",
    "#2171b5",
    "#08519c",
    "#08306b",
    "#041f4a",
    "#02132e",
    "#010a1a",
    "#00040c",
)
_STD_DEV_STEPS = (-2.0, -1.0, 0.0, 1.0, 2.0)


def _error_json(message: str, **extra: Any) -> str:
    payload: Dict[str, Any] = {"error": message}
    payload.update(extra)
    return json.dumps(payload, indent=2)


def _build_lisa_weights(
    dist_km: np.ndarray,
    distance_threshold_km: Optional[float],
    k_neighbors: Optional[int],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    n = dist_km.shape[0]
    w = np.zeros((n, n), dtype=float)
    if distance_threshold_km is not None:
        thresh = float(distance_threshold_km)
        if thresh <= _EPS:
            raise ValueError("distance_threshold_km must be positive.")
        mask = (dist_km > _EPS) & (dist_km <= thresh)
        w[mask] = 1.0
        scheme = f"distance_band_{thresh:.4g}km"
    else:
        k_val = int(k_neighbors) if k_neighbors is not None else min(_DEFAULT_KNN, n - 1)
        if k_val < 1 or k_val >= n:
            raise ValueError(f"k_neighbors must be between 1 and {n - 1}.")
        for i in range(n):
            row = dist_km[i].copy()
            row[i] = math.inf
            nn_idx = np.argsort(row)[:k_val]
            w[i, nn_idx] = 1.0
        scheme = f"knn_{k_val}"

    row_sums = w.sum(axis=1)
    islands = [int(idx) for idx in np.where(row_sums <= _EPS)[0]]
    nonzero = row_sums > _EPS
    w[nonzero] = w[nonzero] / row_sums[nonzero, np.newaxis]
    return w, {"scheme": scheme, "islands": islands, "island_count": len(islands)}


def _classify_lisa_quadrant(z_val: float, lag_val: float) -> str:
    if z_val >= 0 and lag_val >= 0:
        return "HH"
    if z_val < 0 and lag_val >= 0:
        return "LH"
    if z_val < 0 and lag_val < 0:
        return "LL"
    return "HL"


def _lisa_permutation_p_values(
    z: np.ndarray,
    w: np.ndarray,
    local_i: np.ndarray,
    permutations: int,
    rng: np.random.Generator,
) -> np.ndarray:
    n = z.shape[0]
    all_idx = np.arange(n)
    p_vals = np.ones(n, dtype=float)
    for i in range(n):
        row_w = w[i]
        nz_cols = np.where(row_w > _EPS)[0]
        if not nz_cols.size:
            continue
        nz_weights = row_w[nz_cols]
        pool = all_idx[all_idx != i]
        k_nz = nz_cols.shape[0]
        draws = np.array([rng.choice(pool, size=k_nz, replace=False) for _ in range(permutations)])
        z_lags = z[draws] @ nz_weights
        m2_approx = float(np.mean(z * z))
        sim_i = (z[i] / m2_approx) * z_lags
        ge_count = int(np.sum(sim_i >= local_i[i] - _EPS))
        le_count = int(np.sum(sim_i <= local_i[i] + _EPS))
        folded = min(ge_count, le_count)
        p_vals[i] = min(1.0, (2.0 * (folded + 1)) / (permutations + 1))
    return p_vals


def local_morans_i_lisa(
    geojson_data: Union[str, Dict[str, Any]],
    value_field: str,
    distance_threshold_km: Optional[float] = None,
    k_neighbors: Optional[int] = None,
    permutations: int = _DEFAULT_PERMUTATIONS,
    significance_level: float = _DEFAULT_SIG,
    random_seed: int = 42,
) -> str:
    """Compute Anselin Local Moran's I (LISA) hot spots, cold spots, and spatial outliers."""
    if permutations < 1 or permutations > _MAX_PERMUTATIONS:
        return _error_json(f"permutations must be between 1 and {_MAX_PERMUTATIONS}.")
    if significance_level <= _EPS or significance_level >= 1:
        return _error_json("significance_level must be strictly between 0 and 1.")

    try:
        coords, values_map, valid_feats, _props, skipped = _extract_features_and_centroids(
            geojson_data, [value_field]
        )
    except ValueError as exc:
        return _error_json(str(exc))

    n = coords.shape[0]
    if n < _MIN_LISA_FEATURES:
        return _error_json(f"Need at least {_MIN_LISA_FEATURES} valid features for LISA (got {n}).")

    x = values_map[value_field]
    z = x - float(np.mean(x))
    m2 = float(np.mean(z * z))
    if m2 <= _EPS:
        return _error_json(f"Field '{value_field}' has zero variance across valid features.")

    dist_km = _haversine_distance_matrix_km(coords, coords)
    try:
        w, weight_info = _build_lisa_weights(dist_km, distance_threshold_km, k_neighbors)
    except ValueError as exc:
        return _error_json(str(exc))

    lag = w @ z
    local_i = (z / m2) * lag
    rng = np.random.default_rng(int(random_seed))
    p_vals = _lisa_permutation_p_values(z, w, local_i, int(permutations), rng)

    cluster_counts = {"HH": 0, "LL": 0, "HL": 0, "LH": 0, "NS": 0}
    enriched_features: List[Dict[str, Any]] = []
    for i, feat in enumerate(valid_feats):
        quad = _classify_lisa_quadrant(float(z[i]), float(lag[i]))
        is_island = i in weight_info["islands"]
        cluster = "NS" if is_island or float(p_vals[i]) >= significance_level else quad
        cluster_counts[cluster] = cluster_counts[cluster] + 1
        props = dict(feat.get("properties") or {})
        props.update(
            {
                "lisa_i": round(float(local_i[i]), 6),
                "lisa_lag": round(float(lag[i]), 6),
                "lisa_z": round(float(z[i]), 6),
                "lisa_p": round(float(p_vals[i]), 6),
                "lisa_quadrant": quad,
                "lisa_cluster": cluster,
            }
        )
        enriched_features.append(
            {
                "type": "Feature",
                "geometry": feat.get("geometry"),
                "properties": props,
            }
        )

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": enriched_features,
            "lisa_summary": {
                "value_field": value_field,
                "feature_count": n,
                "skipped_features": skipped,
                "weight_scheme": weight_info["scheme"],
                "islands": weight_info["islands"],
                "permutations": int(permutations),
                "significance_level": significance_level,
                "mean_local_morans_i": round(float(np.mean(local_i)), 6),
                "cluster_counts": cluster_counts,
            },
        },
        indent=2,
    )


def _fisher_jenks_breaks(sorted_vals: np.ndarray, k: int) -> List[float]:
    n = sorted_vals.shape[0]
    prefix = np.concatenate(([0.0], np.cumsum(sorted_vals)))
    prefix_sq = np.concatenate(([0.0], np.cumsum(sorted_vals * sorted_vals)))

    def seg_sse(start: int, end: int) -> float:
        count = end - start + 1
        s1 = float(prefix[end + 1] - prefix[start])
        s2 = float(prefix_sq[end + 1] - prefix_sq[start])
        return max(0.0, s2 - (s1 * s1) / count)

    dp = np.full((k + 1, n), math.inf, dtype=float)
    back = np.zeros((k + 1, n), dtype=int)
    for j in range(n):
        dp[1, j] = seg_sse(0, j)

    for c in range(2, k + 1):
        for j in range(c - 1, n):
            best_cost = math.inf
            best_split = c - 2
            for split in range(c - 2, j):
                cost = float(dp[c - 1, split]) + seg_sse(split + 1, j)
                if cost < best_cost:
                    best_cost = cost
                    best_split = split
            dp[c, j] = best_cost
            back[c, j] = best_split

    upper_bounds = [float(sorted_vals[-1])]
    idx = n - 1
    for c in range(k, 1, -1):
        split = int(back[c, idx])
        upper_bounds.append(float(sorted_vals[split]))
        idx = split
    upper_bounds.reverse()
    return upper_bounds


def _head_tail_breaks(values: np.ndarray, max_classes: int) -> List[float]:
    subset = values.copy()
    breaks: List[float] = []
    while subset.shape[0] > 1 and len(breaks) + 1 < max_classes:
        mu = float(np.mean(subset))
        breaks.append(mu)
        head = subset[subset > mu]
        if not head.size or float(head.shape[0]) / subset.shape[0] > _HEAD_TAIL_SPLIT:
            break
        subset = head
    breaks.append(float(np.max(values)))
    return sorted(set(breaks))


def _compute_breaks_for_method(
    values: np.ndarray,
    method: str,
    num_classes: int,
) -> Tuple[List[float], str]:
    vmin = float(np.min(values))
    vmax = float(np.max(values))
    if vmax - vmin <= _EPS:
        return [vmax], "single_value"

    sorted_vals = np.sort(values)
    unique_count = int(np.unique(sorted_vals).shape[0])
    k = max(1, min(num_classes, unique_count))
    norm = method.strip().lower()

    if norm in ("fisher_jenks", "jenks", "natural_breaks"):
        return _fisher_jenks_breaks(sorted_vals, k), "fisher_jenks"
    if norm == "quantile":
        qs = np.linspace(0, 100, k + 1)[1:]
        raw = [float(np.percentile(sorted_vals, q)) for q in qs]
        raw[-1] = vmax
        return raw, "quantile"
    if norm == "equal_interval":
        step = (vmax - vmin) / k
        return [vmin + step * idx for idx in range(1, k)] + [vmax], "equal_interval"
    if norm == "std_mean":
        mu = float(np.mean(values))
        sd = float(np.std(values))
        bounds = [mu + factor * sd for factor in _STD_DEV_STEPS if vmin < mu + factor * sd < vmax]
        bounds.append(vmax)
        return sorted(set(bounds)), "std_mean"
    if norm == "head_tail":
        return _head_tail_breaks(values, k), "head_tail"
    raise ValueError(
        "Unsupported method. Choose from: fisher_jenks, quantile, equal_interval, std_mean, head_tail."
    )


def _assign_class_bins(
    values: np.ndarray,
    upper_bounds: Sequence[float],
    vmin: float,
) -> Tuple[List[int], List[Dict[str, Any]], float]:
    classes: List[int] = []
    counts = [0 for _ in upper_bounds]
    bins_vals: List[List[float]] = [[] for _ in upper_bounds]
    for v in values:
        val = float(v)
        chosen = len(upper_bounds) - 1
        for idx, bound in enumerate(upper_bounds):
            if val <= bound + _EPS:
                chosen = idx
                break
        classes.append(chosen)
        counts[chosen] = counts[chosen] + 1
        bins_vals[chosen].append(val)

    mu_all = float(np.mean(values))
    sdam = float(np.sum((values - mu_all) ** 2))
    sdcm = 0.0
    bin_table: List[Dict[str, Any]] = []
    lower = vmin
    for idx, upper in enumerate(upper_bounds):
        arr = np.array(bins_vals[idx], dtype=float)
        if arr.size:
            bin_mean = float(np.mean(arr))
            sdcm += float(np.sum((arr - bin_mean) ** 2))
        palette_idx = min(idx, len(_CHOROPLETH_PALETTE) - 1)
        bin_table.append(
            {
                "class_index": idx,
                "lower_bound": round(lower, 6),
                "upper_bound": round(float(upper), 6),
                "count": counts[idx],
                "color": _CHOROPLETH_PALETTE[palette_idx],
            }
        )
        lower = float(upper)
    gvf = 1.0 - (sdcm / sdam) if sdam > _EPS else 1.0
    return classes, bin_table, gvf


def classify_choropleth_breaks(
    geojson_data: Union[str, Dict[str, Any]],
    value_field: str,
    method: str = "fisher_jenks",
    num_classes: int = _DEFAULT_CLASSES,
) -> str:
    """Classify numeric attribute values for choropleth mapping (Fisher-Jenks, Quantile, Equal, Std, Head-Tail)."""
    if num_classes < _MIN_CLASSES or num_classes > _MAX_CLASSES:
        return _error_json(f"num_classes must be between {_MIN_CLASSES} and {_MAX_CLASSES}.")
    try:
        _, values_map, valid_feats, _props, skipped = _extract_features_and_centroids(
            geojson_data, [value_field]
        )
    except ValueError as exc:
        return _error_json(str(exc))

    values = values_map[value_field]
    try:
        upper_bounds, resolved_method = _compute_breaks_for_method(values, method, int(num_classes))
    except ValueError as exc:
        return _error_json(str(exc))

    vmin = float(np.min(values))
    classes, bin_table, gvf = _assign_class_bins(values, upper_bounds, vmin)
    enriched: List[Dict[str, Any]] = []
    for i, feat in enumerate(valid_feats):
        c_idx = classes[i]
        b_info = bin_table[c_idx]
        props = dict(feat.get("properties") or {})
        props.update(
            {
                "class_index": c_idx,
                "class_label": f"[{b_info['lower_bound']:.4g}, {b_info['upper_bound']:.4g}]",
                "class_color": b_info["color"],
            }
        )
        enriched.append({"type": "Feature", "geometry": feat.get("geometry"), "properties": props})

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": enriched,
            "classification_summary": {
                "value_field": value_field,
                "method": resolved_method,
                "requested_classes": int(num_classes),
                "actual_classes": len(upper_bounds),
                "goodness_of_variance_fit_gvf": round(gvf, 6),
                "skipped_features": skipped,
                "upper_bounds": [round(b, 6) for b in upper_bounds],
                "bins": bin_table,
            },
        },
        indent=2,
    )


def _simulate_ripley_envelope(
    pts_m: np.ndarray,
    hull_geom: Any,
    area_m2: float,
    radii_m: np.ndarray,
    permutations: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = pts_m.shape[0]
    minx, miny, maxx, maxy = hull_geom.bounds
    sim_l = np.zeros((permutations, radii_m.shape[0]), dtype=float)
    for perm_idx in range(permutations):
        generated: List[Tuple[float, float]] = []
        attempts = 0
        max_attempts = n * _MAX_KMEANS_ITER
        while len(generated) < n and attempts < max_attempts:
            batch_x = rng.uniform(minx, maxx, size=n * 2)
            batch_y = rng.uniform(miny, maxy, size=n * 2)
            for px, py in zip(batch_x, batch_y):
                attempts += 1
                if hull_geom.covers(shape({"type": "Point", "coordinates": [float(px), float(py)]})):
                    generated.append((float(px), float(py)))
                    if len(generated) == n:
                        break
        sim_pts = np.array(generated, dtype=float) if len(generated) == n else pts_m
        diff = sim_pts[:, np.newaxis, :] - sim_pts[np.newaxis, :, :]
        dmat = np.sqrt(np.sum(diff * diff, axis=2))
        np.fill_diagonal(dmat, math.inf)
        for r_idx, rad in enumerate(radii_m):
            pairs = int(np.sum(dmat <= rad))
            k_val = (area_m2 * pairs) / (n * (n - 1))
            sim_l[perm_idx, r_idx] = math.sqrt(k_val / math.pi)
    return (
        np.min(sim_l, axis=0),
        np.max(sim_l, axis=0),
        np.mean(sim_l, axis=0),
    )


def ripleys_k_function(
    geojson_data: Union[str, Dict[str, Any]],
    distances_km: Optional[List[float]] = None,
    num_steps: int = _DEFAULT_RIPLEY_STEPS,
    max_distance_km: Optional[float] = None,
    study_area_sq_km: Optional[float] = None,
    permutations: int = _DEFAULT_RIPLEY_PERMS,
    random_seed: int = 42,
) -> str:
    """Compute Ripley's K(d), Besag's L(d)-d, and CSR simulation envelopes for point patterns."""
    if num_steps < 2 or num_steps > _MAX_RIPLEY_STEPS:
        return _error_json(f"num_steps must be between 2 and {_MAX_RIPLEY_STEPS}.")
    if permutations < 1 or permutations > _MAX_RIPLEY_PERMS:
        return _error_json(f"permutations must be between 1 and {_MAX_RIPLEY_PERMS}.")

    try:
        coords, _vals, _feats, _props, skipped = _extract_features_and_centroids(geojson_data, [])
    except ValueError as exc:
        return _error_json(str(exc))

    n = coords.shape[0]
    if n < _MIN_RIPLEY_POINTS:
        return _error_json(f"Need at least {_MIN_RIPLEY_POINTS} valid features for Ripley's K (got {n}).")

    mean_lat = float(np.mean(coords[:, 0]))
    mean_lon = float(np.mean(coords[:, 1]))
    utm_epsg = detect_utm_epsg(mean_lat, mean_lon)
    to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True)
    xs, ys = to_utm.transform(coords[:, 1], coords[:, 0])
    pts_m = np.column_stack((xs, ys))

    multipoint = shape({"type": "MultiPoint", "coordinates": [(float(x), float(y)) for x, y in pts_m]})
    hull = multipoint.convex_hull
    area_m2 = (
        float(study_area_sq_km) * _SQ_METERS_PER_SQ_KM
        if study_area_sq_km is not None and study_area_sq_km > _EPS
        else float(hull.area)
    )
    if area_m2 <= _EPS:
        return _error_json("Study area is zero (collinear points). Provide a positive study_area_sq_km.")

    diff = pts_m[:, np.newaxis, :] - pts_m[np.newaxis, :, :]
    dmat_m = np.sqrt(np.sum(diff * diff, axis=2))
    np.fill_diagonal(dmat_m, math.inf)

    if distances_km:
        radii_m = np.sort(np.array([float(d) * _METERS_PER_KM for d in distances_km if float(d) > _EPS]))
    else:
        max_r_m = (
            float(max_distance_km) * _METERS_PER_KM
            if max_distance_km is not None and max_distance_km > _EPS
            else float(np.max(dmat_m[np.isfinite(dmat_m)])) * _HALF
        )
        radii_m = np.linspace(max_r_m / num_steps, max_r_m, int(num_steps))

    if not radii_m.size:
        return _error_json("No valid positive distance radii provided.")

    rng = np.random.default_rng(int(random_seed))
    env_low_m, env_high_m, env_mean_m = _simulate_ripley_envelope(
        pts_m, hull, area_m2, radii_m, int(permutations), rng
    )

    curve: List[Dict[str, Any]] = []
    for idx, rad_m in enumerate(radii_m):
        pairs = int(np.sum(dmat_m <= rad_m))
        k_m2 = (area_m2 * pairs) / (n * (n - 1))
        l_m = math.sqrt(k_m2 / math.pi)
        l_diff_km = (l_m - float(rad_m)) / _METERS_PER_KM
        low_km = float(env_low_m[idx] - rad_m) / _METERS_PER_KM
        high_km = float(env_high_m[idx] - rad_m) / _METERS_PER_KM
        if l_diff_km > high_km + _EPS:
            regime = "clustered"
        elif l_diff_km < low_km - _EPS:
            regime = "dispersed"
        else:
            regime = "csr_consistent"
        curve.append(
            {
                "distance_km": round(float(rad_m) / _METERS_PER_KM, 6),
                "k_sq_km": round(k_m2 / _SQ_METERS_PER_SQ_KM, 6),
                "l_km": round(l_m / _METERS_PER_KM, 6),
                "l_minus_d_km": round(l_diff_km, 6),
                "envelope_low_l_minus_d_km": round(low_km, 6),
                "envelope_high_l_minus_d_km": round(high_km, 6),
                "envelope_mean_l_minus_d_km": round(float(env_mean_m[idx] - rad_m) / _METERS_PER_KM, 6),
                "csr_regime": regime,
            }
        )

    return json.dumps(
        {
            "point_count": n,
            "skipped_features": skipped,
            "projected_crs": f"EPSG:{utm_epsg}",
            "study_area_sq_km": round(area_m2 / _SQ_METERS_PER_SQ_KM, 6),
            "intensity_pts_per_sq_km": round(n / (area_m2 / _SQ_METERS_PER_SQ_KM), 6),
            "permutations": int(permutations),
            "curve": curve,
        },
        indent=2,
    )


def _contiguity_neighbors(
    geoms: List[Any],
    criterion: str,
    tolerance_m: float,
) -> Dict[int, List[int]]:
    n = len(geoms)
    tree = STRtree(geoms)
    neighbors: Dict[int, List[int]] = {i: [] for i in range(n)}
    for i, geom in enumerate(geoms):
        search_geom = geom.buffer(tolerance_m) if tolerance_m > _EPS else geom
        cand_indices = tree.query(search_geom)
        for j_raw in cand_indices:
            j = int(j_raw)
            if j <= i:
                continue
            other = geoms[j]
            if criterion == "rook":
                inter = geom.boundary.intersection(other.boundary)
                connected = float(inter.length) > _EPS or (tolerance_m > _EPS and geom.distance(other) <= tolerance_m)
            else:
                connected = geom.intersects(other) or geom.touches(other) or (
                    tolerance_m > _EPS and geom.distance(other) <= tolerance_m
                )
            if connected:
                neighbors[i].append(j)
                neighbors[j].append(i)
    return {k: sorted(v) for k, v in neighbors.items()}


def _distance_neighbors(
    coords: np.ndarray,
    criterion: str,
    k_neighbors: Optional[int],
    distance_threshold_km: Optional[float],
) -> Dict[int, List[int]]:
    n = coords.shape[0]
    dist_km = _haversine_distance_matrix_km(coords, coords)
    neighbors: Dict[int, List[int]] = {i: [] for i in range(n)}
    if criterion == "knn":
        k_val = int(k_neighbors) if k_neighbors is not None else min(_DEFAULT_KNN, n - 1)
        if k_val < _MIN_CONTIGUITY_NEIGHBORS or k_val >= n:
            raise ValueError(f"k_neighbors must be between 1 and {n - 1}.")
        for i in range(n):
            row = dist_km[i].copy()
            row[i] = math.inf
            neighbors[i] = sorted(int(idx) for idx in np.argsort(row)[:k_val])
        return neighbors

    if distance_threshold_km is None or distance_threshold_km <= _EPS:
        raise ValueError("distance_threshold_km must be positive for distance_band criterion.")
    thresh = float(distance_threshold_km)
    for i in range(n):
        neighbors[i] = [int(j) for j in range(n) if j != i and float(dist_km[i, j]) <= thresh]
    return neighbors


def build_spatial_weights_contiguity(
    geojson_data: Union[str, Dict[str, Any]],
    criterion: str = "queen",
    k_neighbors: Optional[int] = None,
    distance_threshold_km: Optional[float] = None,
    tolerance_km: float = _DEFAULT_TOLERANCE_KM,
) -> str:
    """Build libpysal-style spatial weights (Queen, Rook, KNN, DistanceBand) and connectivity diagnostics."""
    norm = criterion.strip().lower()
    if norm not in ("queen", "rook", "knn", "distance_band"):
        return _error_json("criterion must be one of: queen, rook, knn, distance_band.")

    try:
        gj = load_geojson_input(geojson_data)
    except ValueError as exc:
        return _error_json(str(exc))

    feats = gj.get("features") or []
    if len(feats) < 2:
        return _error_json("Need at least 2 features to construct spatial weights.")

    if norm in ("queen", "rook"):
        geoms_4326 = [shape(f["geometry"]) for f in feats if f.get("geometry")]
        if len(geoms_4326) < 2:
            return _error_json("Need at least 2 valid geometries for Queen/Rook contiguity.")
        pts = np.array([(g.centroid.y, g.centroid.x) for g in geoms_4326], dtype=float)
        utm_epsg = detect_utm_epsg(float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1])))
        to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True)
        geoms_utm = [shapely_transform(to_utm.transform, g) for g in geoms_4326]
        adj = _contiguity_neighbors(geoms_utm, norm, max(0.0, float(tolerance_km)) * _METERS_PER_KM)
    else:
        try:
            coords, _vals, _feats, _props, _skipped = _extract_features_and_centroids(gj, [])
            adj = _distance_neighbors(coords, norm, k_neighbors, distance_threshold_km)
        except ValueError as exc:
            return _error_json(str(exc))

    n = len(adj)
    cardinalities = [len(v) for v in adj.values()]
    islands = [idx for idx, deg in enumerate(cardinalities) if deg == 0]
    total_links = sum(cardinalities)
    return json.dumps(
        {
            "criterion": norm,
            "feature_count": n,
            "island_indices": islands,
            "island_count": len(islands),
            "min_neighbors": min(cardinalities),
            "max_neighbors": max(cardinalities),
            "mean_neighbors": round(total_links / n, 6),
            "total_directed_links": total_links,
            "pct_nonzero": round((100.0 * total_links) / (n * n), 4),
            "neighbors": {str(k): v for k, v in adj.items()},
        },
        indent=2,
    )


def _kmeans_plus_plus_init(matrix: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = matrix.shape[0]
    centers = [matrix[int(rng.integers(0, n))].copy()]
    for _ in range(1, k):
        c_arr = np.array(centers, dtype=float)
        sq_dists = np.min(np.sum((matrix[:, np.newaxis, :] - c_arr[np.newaxis, :, :]) ** 2, axis=2), axis=1)
        total = float(np.sum(sq_dists))
        if total <= _EPS:
            centers.append(matrix[int(rng.integers(0, n))].copy())
        else:
            probs = sq_dists / total
            chosen = int(rng.choice(n, p=probs))
            centers.append(matrix[chosen].copy())
    return np.array(centers, dtype=float)


def spatial_clustering_kmeans(
    geojson_data: Union[str, Dict[str, Any]],
    n_clusters: int = _DEFAULT_CLUSTERS,
    value_fields: Optional[List[str]] = None,
    spatial_weight: float = 1.0,
    random_seed: int = 42,
    max_iter: int = 100,
) -> str:
    """Partition spatial features into k spatially coherent clusters via k-means++."""
    if n_clusters < _MIN_CLUSTER_COUNT:
        return _error_json(f"n_clusters must be at least {_MIN_CLUSTER_COUNT}.")
    if spatial_weight < 0:
        return _error_json("spatial_weight must be non-negative.")

    fields = list(value_fields or [])
    try:
        coords, values_map, valid_feats, _props, skipped = _extract_features_and_centroids(
            geojson_data, fields
        )
    except ValueError as exc:
        return _error_json(str(exc))

    n = coords.shape[0]
    k = min(int(n_clusters), n)
    if k < _MIN_CLUSTER_COUNT:
        return _error_json(f"Need at least {_MIN_CLUSTER_COUNT} valid features for clustering.")

    utm_epsg = detect_utm_epsg(float(np.mean(coords[:, 0])), float(np.mean(coords[:, 1])))
    to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True)
    xs, ys = to_utm.transform(coords[:, 1], coords[:, 0])
    xy = np.column_stack((xs, ys))
    xy_std = np.std(xy, axis=0)
    xy_std[xy_std <= _EPS] = 1.0
    xy_norm = ((xy - np.mean(xy, axis=0)) / xy_std) * float(spatial_weight)

    cols = [xy_norm]
    for fld in fields:
        col = values_map[fld]
        col_sd = float(np.std(col))
        norm_col = (col - float(np.mean(col))) / col_sd if col_sd > _EPS else np.zeros(n, dtype=float)
        cols.append(norm_col[:, np.newaxis])
    feat_matrix = np.hstack(cols)

    rng = np.random.default_rng(int(random_seed))
    centers = _kmeans_plus_plus_init(feat_matrix, k, rng)
    labels = np.zeros(n, dtype=int)
    for _ in range(max(1, min(int(max_iter), _MAX_KMEANS_ITER))):
        d2 = np.sum((feat_matrix[:, np.newaxis, :] - centers[np.newaxis, :, :]) ** 2, axis=2)
        new_labels = np.argmin(d2, axis=1)
        if np.array_equal(new_labels, labels) and np.any(labels > 0):
            break
        labels = new_labels
        for cid in range(k):
            mask = labels == cid
            if np.any(mask):
                centers[cid] = np.mean(feat_matrix[mask], axis=0)

    to_wgs = Transformer.from_crs(f"EPSG:{utm_epsg}", "EPSG:4326", always_xy=True)
    cluster_summaries: List[Dict[str, Any]] = []
    centroid_coords = np.zeros((k, 2), dtype=float)
    for cid in range(k):
        mask = labels == cid
        members_xy = xy[mask]
        cx_m, cy_m = np.mean(members_xy, axis=0) if members_xy.size else (0.0, 0.0)
        clon, clat = to_wgs.transform(float(cx_m), float(cy_m))
        centroid_coords[cid] = (cx_m, cy_m)
        cluster_summaries.append(
            {
                "cluster_id": cid,
                "member_count": int(np.sum(mask)),
                "centroid": [round(float(clon), 6), round(float(clat), 6)],
            }
        )

    enriched: List[Dict[str, Any]] = []
    inertia = 0.0
    for i, feat in enumerate(valid_feats):
        cid = int(labels[i])
        dist_m = float(np.linalg.norm(xy[i] - centroid_coords[cid]))
        inertia += float(np.sum((feat_matrix[i] - centers[cid]) ** 2))
        props = dict(feat.get("properties") or {})
        props.update({"cluster_id": cid, "distance_to_centroid_km": round(dist_m / _METERS_PER_KM, 4)})
        enriched.append({"type": "Feature", "geometry": feat.get("geometry"), "properties": props})

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": enriched,
            "clustering_summary": {
                "n_clusters": k,
                "feature_count": n,
                "skipped_features": skipped,
                "value_fields": fields,
                "spatial_weight": spatial_weight,
                "inertia_sse": round(inertia, 6),
                "clusters": cluster_summaries,
            },
        },
        indent=2,
    )
