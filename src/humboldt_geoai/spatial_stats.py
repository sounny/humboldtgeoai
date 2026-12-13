"""OpenArcGIS Spatial Statistics Toolbox.

Recreates ArcGIS Spatial Statistics tools using open scientific standards (NumPy, Shapely):
- spatial_autocorrelation_morans_i: Global Moran's I test for spatial clustering vs. dispersion.
- directional_distribution_ellipse: Mean center, median center, and Standard Deviational Ellipse.
- kernel_density_estimation: Metric 2D Gaussian Kernel Density Estimation (KDE) surface & hotspot peak.
- spatial_clustering_dbscan: Density-based spatial clustering of point events with noise isolation.
- hot_spot_analysis_getis_ord: Local Getis-Ord Gi* hot/cold spot significance mapping.
- idw_spatial_interpolation: Inverse Distance Weighted surface grid interpolation + LOOCV.
- spatial_regression_ols: Ordinary Least Squares spatial regression with VIF & residual Moran's I.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from shapely.geometry import Point, Polygon, box, mapping, shape

from humboldt_geoai.validation import load_geojson_input


def _ensure_points_and_values(
    geojson_data: Union[str, Dict[str, Any]],
    value_field: Optional[str] = None,
    require_value: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]], int]:
    """Parse GeoJSON input and extract point coordinates, numeric values, properties, and skipped count."""
    obj = load_geojson_input(geojson_data)

    coords = []
    vals = []
    props = []
    skipped_missing = 0

    features = []
    if obj.get("type") == "FeatureCollection":
        features = obj.get("features", [])
    elif obj.get("type") == "Feature":
        features = [obj]

    for f in features:
        if not isinstance(f, dict):
            continue
        geom = f.get("geometry")
        if not geom or geom.get("type") != "Point":
            continue
        c = geom.get("coordinates")
        if not c or len(c) < 2:
            continue
        p = dict(f.get("properties") or {})

        val = 1.0
        if value_field:
            if value_field not in p or p[value_field] is None:
                if require_value:
                    skipped_missing += 1
                    continue
            else:
                try:
                    val = float(p[value_field])
                    if not math.isfinite(val):
                        raise ValueError("non-finite")
                except (ValueError, TypeError):
                    if require_value:
                        skipped_missing += 1
                        continue
                    val = 1.0

        coords.append([float(c[0]), float(c[1])])  # [lon, lat]
        vals.append(val)
        props.append(p)

    arr_coords = np.array(coords, dtype=float) if coords else np.empty((0, 2), dtype=float)
    arr_vals = np.array(vals, dtype=float) if vals else np.empty((0,), dtype=float)
    return arr_coords, arr_vals, props, skipped_missing


def spatial_autocorrelation_morans_i(
    geojson_data: Union[str, Dict[str, Any]],
    value_field: str,
    distance_threshold_km: Optional[float] = None,
) -> str:
    """ArcGIS Equivalent: Spatial Statistics Tools -> Analyzing Patterns -> Global Moran's I.

    Evaluates whether the pattern expressed is clustered, dispersed, or random across space.
    Calculates Moran's I Index, Expected Index, Variance, z-score, and two-tailed p-value.
    """
    if not value_field or not value_field.strip():
        return json.dumps({"error": "value_field is required for Moran's I."})

    try:
        coords, vals, _, skipped_missing = _ensure_points_and_values(
            geojson_data, value_field=value_field, require_value=True
        )
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    n = len(coords)
    if n < 5:
        return json.dumps(
            {
                "error": f"Moran's I requires at least 5 point features with numeric '{value_field}' "
                f"(found {n}, skipped {skipped_missing} missing/non-numeric)."
            }
        )

    z = vals - np.mean(vals)
    s2 = float(np.sum(z**2))
    if s2 == 0.0:
        return json.dumps(
            {
                "error": f"Zero variance in value_field '{value_field}'. All values are identical."
            }
        )

    deg_to_km = 111.32
    lons = coords[:, 0]
    lats = coords[:, 1]
    dx = (lons[:, None] - lons[None, :]) * np.cos(np.radians(np.mean(lats))) * deg_to_km
    dy = (lats[:, None] - lats[None, :]) * deg_to_km
    dist_matrix = np.sqrt(dx**2 + dy**2)

    if distance_threshold_km is None or distance_threshold_km <= 0:
        diag_inf = dist_matrix.copy()
        np.fill_diagonal(diag_inf, np.inf)
        nn_dists = np.min(diag_inf, axis=1)
        median_nn = float(np.median(nn_dists))
        distance_threshold_km = median_nn * 3.0 if median_nn > 0 else float(np.max(dist_matrix))

    with np.errstate(divide="ignore"):
        w = 1.0 / np.where(dist_matrix == 0, np.inf, dist_matrix)
    w[dist_matrix > distance_threshold_km] = 0.0
    np.fill_diagonal(w, 0.0)

    row_sums = w.sum(axis=1)
    row_sums[row_sums == 0] = 1.0
    w = w / row_sums[:, None]

    s0 = float(np.sum(w))
    if s0 == 0.0:
        return json.dumps(
            {
                "error": "No spatial neighbors found within the specified distance threshold. Increase threshold."
            }
        )

    numerator = float(np.sum(w * np.outer(z, z)))
    moran_i = float((n / s0) * (numerator / s2))
    expected_i = -1.0 / (n - 1)

    s1 = float(0.5 * np.sum((w + w.T) ** 2))
    s2_w = float(np.sum((w.sum(axis=1) + w.sum(axis=0)) ** 2))
    b2 = float((n * np.sum(z**4)) / (s2**2))

    A = n * ((n**2 - 3 * n + 3) * s1 - n * s2_w + 3 * (s0**2))
    B = b2 * ((n**2 - n) * s1 - 2 * n * s2_w + 6 * (s0**2))
    C = (n - 1) * (n - 2) * (n - 3) * (s0**2)

    var_i = float((A - B) / C - (expected_i**2)) if C != 0 else 0.01
    var_i = max(var_i, 1e-9)
    z_score = float((moran_i - expected_i) / math.sqrt(var_i))
    p_value = float(math.erfc(abs(z_score) / math.sqrt(2.0)))

    if p_value < 0.05:
        pattern = (
            "Clustered (Positive Spatial Autocorrelation)"
            if z_score > 0
            else "Dispersed (Negative Spatial Autocorrelation)"
        )
    else:
        pattern = "Random (No statistically significant spatial autocorrelation)"

    return json.dumps(
        {
            "operation": "spatial_autocorrelation_morans_i",
            "value_field": value_field,
            "sample_size": n,
            "skipped_missing_values": skipped_missing,
            "morans_i_index": round(moran_i, 4),
            "expected_index": round(expected_i, 4),
            "variance": round(var_i, 6),
            "z_score": round(z_score, 4),
            "p_value": round(p_value, 6),
            "distance_threshold_km": round(distance_threshold_km, 2),
            "pattern_verdict": pattern,
        },
        indent=2,
    )


def directional_distribution_ellipse(
    geojson_data: Union[str, Dict[str, Any]],
    confidence_level: float = 0.68,
) -> str:
    """ArcGIS Equivalent: Spatial Statistics -> Directional Distribution (Standard Deviational Ellipse).

    Computes Mean Center, Median Center, and Standard Deviational Ellipse polygon demonstrating
    spatial orientation, dispersion, and elongation.
    """
    try:
        coords, _, _, _ = _ensure_points_and_values(geojson_data)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    n = len(coords)
    if n < 3:
        return json.dumps({"error": "Directional distribution requires at least 3 points."})

    if not (0.0 < confidence_level < 1.0):
        return json.dumps({"error": "confidence_level must be strictly between 0 and 1 (e.g. 0.68 or 0.95)."})

    lons = coords[:, 0]
    lats = coords[:, 1]

    mean_lon = float(np.mean(lons))
    mean_lat = float(np.mean(lats))
    median_lon = float(np.median(lons))
    median_lat = float(np.median(lats))

    x = lons - mean_lon
    y = lats - mean_lat

    sum_x2 = float(np.sum(x**2))
    sum_y2 = float(np.sum(y**2))
    sum_xy = float(np.sum(x * y))

    if abs(sum_xy) < 1e-15:
        theta_rad = math.pi / 2.0 if sum_y2 > sum_x2 else 0.0
    else:
        term1 = sum_x2 - sum_y2
        term2 = math.sqrt(term1**2 + 4.0 * (sum_xy**2))
        tan_theta = (term1 + term2) / (2.0 * sum_xy)
        theta_rad = math.atan(tan_theta)

    theta_deg = math.degrees(theta_rad)

    sigma_x = math.sqrt(float(np.sum((x * math.cos(theta_rad) + y * math.sin(theta_rad)) ** 2)) / n)
    sigma_y = math.sqrt(float(np.sum((-x * math.sin(theta_rad) + y * math.cos(theta_rad)) ** 2)) / n)

    # Exact 2D confidence ellipse scale factor: chi2(df=2) PPF is -2 * ln(1 - p)
    scale = math.sqrt(-2.0 * math.log(1.0 - confidence_level))

    num_pts = 65
    angles = np.linspace(0, 2 * math.pi, num_pts)
    ellipse_pts = []
    for a in angles:
        ex = scale * sigma_x * math.cos(a)
        ey = scale * sigma_y * math.sin(a)
        rot_x = ex * math.cos(theta_rad) - ey * math.sin(theta_rad)
        rot_y = ex * math.sin(theta_rad) + ey * math.cos(theta_rad)
        ellipse_pts.append([mean_lon + rot_x, mean_lat + rot_y])

    ellipse_poly = Polygon(ellipse_pts)
    major = max(sigma_x, sigma_y)
    minor = min(sigma_x, sigma_y)
    eccentricity = math.sqrt(max(0.0, 1.0 - (minor / major) ** 2)) if major > 0 else 0.0

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": mapping(Point(mean_lon, mean_lat)),
                    "properties": {"feature_type": "Mean Center", "lat": mean_lat, "lon": mean_lon},
                },
                {
                    "type": "Feature",
                    "geometry": mapping(Point(median_lon, median_lat)),
                    "properties": {"feature_type": "Median Center", "lat": median_lat, "lon": median_lon},
                },
                {
                    "type": "Feature",
                    "geometry": mapping(ellipse_poly),
                    "properties": {
                        "feature_type": "Standard Deviational Ellipse",
                        "rotation_degrees": round(theta_deg, 2),
                        "semi_major_axis_degrees": round(major, 5),
                        "semi_minor_axis_degrees": round(minor, 5),
                        "eccentricity": round(eccentricity, 4),
                        "confidence_level": confidence_level,
                        "chi2_scale_factor": round(scale, 4),
                    },
                },
            ],
            "properties": {
                "operation": "directional_distribution_ellipse",
                "point_count": n,
                "mean_center": [mean_lon, mean_lat],
                "rotation_angle": round(theta_deg, 2),
            },
        },
        indent=2,
    )


def kernel_density_estimation(
    geojson_data: Union[str, Dict[str, Any]],
    bandwidth_km: float = 10.0,
    grid_size: int = 40,
) -> str:
    """ArcGIS Equivalent: Spatial Analyst -> Density -> Kernel Density.

    Computes a true metric 2D isotropic Gaussian Kernel Density Estimation (KDE) surface
    in points per square kilometer over the spatial extent of input points.
    """
    try:
        coords, _, _, _ = _ensure_points_and_values(geojson_data)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    if len(coords) < 2:
        return json.dumps({"error": "Kernel density estimation requires at least 2 points."})
    if not math.isfinite(bandwidth_km) or bandwidth_km <= 0:
        return json.dumps({"error": "bandwidth_km must be a positive number."})

    grid_size = max(5, min(200, int(grid_size)))
    lons = coords[:, 0]
    lats = coords[:, 1]

    minx, maxx = float(np.min(lons)), float(np.max(lons))
    miny, maxy = float(np.min(lats)), float(np.max(lats))
    mean_lat = float(np.mean(lats))
    cos_lat = max(math.cos(math.radians(mean_lat)), 1e-6)

    pad_x = max((maxx - minx) * 0.15, (bandwidth_km / (111.32 * cos_lat)))
    pad_y = max((maxy - miny) * 0.15, (bandwidth_km / 111.32))

    xi = np.linspace(minx - pad_x, maxx + pad_x, grid_size)
    yi = np.linspace(miny - pad_y, maxy + pad_y, grid_size)
    grid_x, grid_y = np.meshgrid(xi, yi)

    # Exact 2D isotropic Gaussian kernel in km (points / km^2)
    gx_flat = grid_x.ravel()[:, None]
    gy_flat = grid_y.ravel()[:, None]
    dx_km = (gx_flat - lons[None, :]) * 111.32 * cos_lat
    dy_km = (gy_flat - lats[None, :]) * 111.32
    dist2_km = dx_km**2 + dy_km**2

    norm_factor = 1.0 / (2.0 * math.pi * (bandwidth_km**2))
    density = (norm_factor * np.sum(np.exp(-0.5 * dist2_km / (bandwidth_km**2)), axis=1)).reshape(
        grid_x.shape
    )

    max_density = float(np.max(density))
    mean_density = float(np.mean(density))
    hotspot_idx = np.unravel_index(int(np.argmax(density)), density.shape)
    hotspot_lon = float(xi[hotspot_idx[1]])
    hotspot_lat = float(yi[hotspot_idx[0]])

    return json.dumps(
        {
            "operation": "kernel_density_estimation",
            "units": "points_per_sq_km",
            "point_count": len(coords),
            "bandwidth_km": bandwidth_km,
            "grid_resolution": f"{grid_size}x{grid_size}",
            "max_density": round(max_density, 6),
            "mean_density": round(mean_density, 6),
            "hotspot_peak": {
                "latitude": round(hotspot_lat, 5),
                "longitude": round(hotspot_lon, 5),
            },
            "bounding_extent": {
                "min_lon": round(minx - pad_x, 4),
                "min_lat": round(miny - pad_y, 4),
                "max_lon": round(maxx + pad_x, 4),
                "max_lat": round(maxy + pad_y, 4),
            },
        },
        indent=2,
    )


def spatial_clustering_dbscan(
    geojson_data: Union[str, Dict[str, Any]],
    eps_km: float = 25.0,
    min_samples: int = 3,
) -> str:
    """ArcGIS Equivalent: Spatial Statistics Tools -> Mapping Clusters -> Density-based Clustering (DBSCAN).

    Clusters point events based on spatial proximity (great-circle distances), isolating clusters and noise.
    """
    try:
        coords, _, props, _ = _ensure_points_and_values(geojson_data)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    if not math.isfinite(eps_km) or eps_km <= 0:
        return json.dumps({"error": "eps_km must be a positive number."})
    min_samples = max(1, int(min_samples))

    n = len(coords)
    if n < min_samples:
        return json.dumps({"error": f"DBSCAN requires at least {min_samples} points (got {n})."})

    lons = np.radians(coords[:, 0])
    lats = np.radians(coords[:, 1])

    dlat = lats[:, None] - lats[None, :]
    dlon = lons[:, None] - lons[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lats[:, None]) * np.cos(lats[None, :]) * np.sin(dlon / 2.0) ** 2
    a = np.clip(a, 0.0, 1.0)
    c = 2.0 * np.arcsin(np.sqrt(a))
    dist_matrix_km = 6371.0088 * c

    visited = np.zeros(n, dtype=bool)
    labels = np.full(n, -1, dtype=int)
    cluster_id = 0

    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        neighbors = np.where(dist_matrix_km[i] <= eps_km)[0]

        if len(neighbors) < min_samples:
            labels[i] = -1
        else:
            labels[i] = cluster_id
            seed_set = list(int(idx) for idx in neighbors if idx != i)
            in_seed = set(seed_set)
            pos = 0
            while pos < len(seed_set):
                s = seed_set[pos]
                pos += 1
                if not visited[s]:
                    visited[s] = True
                    s_neighbors = np.where(dist_matrix_km[s] <= eps_km)[0]
                    if len(s_neighbors) >= min_samples:
                        for sn in s_neighbors:
                            sn_int = int(sn)
                            if sn_int not in in_seed:
                                seed_set.append(sn_int)
                                in_seed.add(sn_int)
                if labels[s] == -1:
                    labels[s] = cluster_id
            cluster_id += 1

    out_features = []
    for idx in range(n):
        p_dict = dict(props[idx])
        p_dict["cluster_id"] = int(labels[idx])
        p_dict["is_noise"] = bool(labels[idx] == -1)
        out_features.append(
            {
                "type": "Feature",
                "geometry": mapping(Point(coords[idx][0], coords[idx][1])),
                "properties": p_dict,
            }
        )

    unique_clusters = set(int(lbl) for lbl in labels if lbl >= 0)
    noise_count = int(np.sum(labels == -1))

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": out_features,
            "properties": {
                "operation": "spatial_clustering_dbscan",
                "eps_km": eps_km,
                "min_samples": min_samples,
                "clusters_found": len(unique_clusters),
                "clustered_points_count": n - noise_count,
                "noise_points_count": noise_count,
            },
        },
        indent=2,
    )


def _haversine_distance_matrix_km(coords_a: np.ndarray, coords_b: np.ndarray) -> np.ndarray:
    """Compute pairwise Haversine distances (km) between [lon, lat] arrays."""
    lon_a = np.radians(coords_a[:, 0])[:, None]
    lat_a = np.radians(coords_a[:, 1])[:, None]
    lon_b = np.radians(coords_b[:, 0])[None, :]
    lat_b = np.radians(coords_b[:, 1])[None, :]

    dlat = lat_b - lat_a
    dlon = lon_b - lon_a
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_a) * np.cos(lat_b) * np.sin(dlon / 2.0) ** 2
    a = np.clip(a, 0.0, 1.0)
    return 6371.0088 * 2.0 * np.arcsin(np.sqrt(a))


def _extract_features_and_centroids(
    geojson_data: Union[str, Dict[str, Any]],
    required_fields: Sequence[str],
) -> Tuple[np.ndarray, Dict[str, np.ndarray], List[Dict[str, Any]], List[Dict[str, Any]], int]:
    """Extract centroids, numeric field arrays, original geometries, and props for any geometry type."""
    obj = load_geojson_input(geojson_data)
    gtype = obj.get("type")
    if gtype == "FeatureCollection":
        features = obj.get("features", [])
    elif gtype == "Feature":
        features = [obj]
    else:
        features = []

    coords: List[List[float]] = []
    field_vals: Dict[str, List[float]] = {f: [] for f in required_fields}
    orig_geoms: List[Dict[str, Any]] = []
    props_out: List[Dict[str, Any]] = []
    skipped = 0

    for feat in features:
        if not isinstance(feat, dict):
            continue
        geom = feat.get("geometry")
        if not geom:
            continue
        try:
            s_geom = shape(geom)
        except Exception:
            continue
        if s_geom.is_empty:
            continue
        c = s_geom.centroid
        p = dict(feat.get("properties") or {})

        parsed: Dict[str, float] = {}
        ok = True
        for f in required_fields:
            raw = p.get(f)
            if isinstance(raw, bool) or raw is None:
                ok = False
                break
            try:
                val = float(raw)
                if not math.isfinite(val):
                    ok = False
                    break
            except (TypeError, ValueError):
                ok = False
                break
            parsed[f] = val

        if not ok:
            skipped += 1
            continue

        coords.append([float(c.x), float(c.y)])
        for f in required_fields:
            field_vals[f].append(parsed[f])
        orig_geoms.append(geom)
        props_out.append(p)

    arr_coords = np.array(coords, dtype=float) if coords else np.empty((0, 2), dtype=float)
    arr_fields = {
        f: (np.array(vals, dtype=float) if vals else np.empty((0,), dtype=float))
        for f, vals in field_vals.items()
    }
    return arr_coords, arr_fields, orig_geoms, props_out, skipped


def _betacf(a: float, b: float, x: float) -> float:
    """Lentz continued fraction evaluation for regularized incomplete beta."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_p_value(t_abs: float, df: int) -> float:
    if t_abs <= 0.0:
        return 1.0
    x = df / (df + t_abs * t_abs)
    return max(0.0, min(1.0, _betainc(df / 2.0, 0.5, x)))


def _f_test_p_value(f_stat: float, df1: int, df2: int) -> float:
    if f_stat <= 0.0:
        return 1.0
    x = df2 / (df2 + df1 * f_stat)
    return max(0.0, min(1.0, _betainc(df2 / 2.0, df1 / 2.0, x)))


def hot_spot_analysis_getis_ord(
    geojson_data: Union[str, Dict[str, Any]],
    value_field: str,
    distance_threshold_km: Optional[float] = None,
    weight_type: str = "fixed",
) -> str:
    """ArcGIS Equivalent: Spatial Statistics Tools -> Mapping Clusters -> Hot Spot Analysis (Getis-Ord Gi*).

    Identifies statistically significant spatial clusters of high values (hot spots)
    and low values (cold spots) using Ord & Getis (1995) Gi* z-scores and p-values.
    """
    if not value_field or not value_field.strip():
        return json.dumps({"error": "value_field is required for Getis-Ord Gi* hot spot analysis."})
    wtype = (weight_type or "fixed").strip().lower()
    if wtype not in ("fixed", "inverse_distance"):
        return json.dumps({"error": f"Unsupported weight_type '{weight_type}'. Use 'fixed' or 'inverse_distance'."})

    try:
        coords, fields_map, orig_geoms, props_list, skipped = _extract_features_and_centroids(
            geojson_data, [value_field]
        )
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    vals = fields_map[value_field]
    n = len(vals)
    if n < 5:
        return json.dumps(
            {
                "error": (
                    f"Getis-Ord Gi* requires at least 5 features with finite numeric '{value_field}' "
                    f"(found {n}, skipped {skipped})."
                )
            }
        )

    x_mean = float(np.mean(vals))
    s_std = float(np.sqrt(np.mean(vals**2) - x_mean**2))
    if s_std <= 0.0:
        return json.dumps({"error": f"Zero variance in value_field '{value_field}'. All values are identical."})

    dist_km = _haversine_distance_matrix_km(coords, coords)
    if distance_threshold_km is None or float(distance_threshold_km) <= 0:
        diag_inf = dist_km.copy()
        np.fill_diagonal(diag_inf, np.inf)
        nn_dists = np.min(diag_inf, axis=1)
        thresh = max(float(np.median(nn_dists)) * 3.0, float(np.max(nn_dists)) * 1.001)
        if thresh <= 0.0:
            thresh = 1.0
    else:
        thresh = float(distance_threshold_km)

    if wtype == "fixed":
        w = (dist_km <= thresh).astype(float)
    else:
        off_diag_mask = (dist_km <= thresh) & (~np.eye(n, dtype=bool))
        w = np.where(off_diag_mask, 1.0 / np.maximum(dist_km, 0.001), 0.0)
        for i in range(n):
            row_max = float(np.max(w[i]))
            w[i, i] = row_max if row_max > 0 else 1.0

    out_features: List[Dict[str, Any]] = []
    counts = {"hot_spots": 0, "cold_spots": 0, "not_significant": 0}

    for i in range(n):
        wi = w[i]
        sum_w = float(np.sum(wi))
        sum_w2 = float(np.sum(wi**2))
        num = float(np.dot(wi, vals)) - x_mean * sum_w
        inner = max(0.0, (n * sum_w2 - sum_w**2) / (n - 1))
        denom = s_std * math.sqrt(inner)
        z = (num / denom) if denom > 0 else 0.0
        p_val = float(math.erfc(abs(z) / math.sqrt(2.0)))

        if p_val < 0.01:
            gi_bin = 3 if z > 0 else -3
            cls = "Hot Spot - 99% Confidence" if z > 0 else "Cold Spot - 99% Confidence"
        elif p_val < 0.05:
            gi_bin = 2 if z > 0 else -2
            cls = "Hot Spot - 95% Confidence" if z > 0 else "Cold Spot - 95% Confidence"
        elif p_val < 0.10:
            gi_bin = 1 if z > 0 else -1
            cls = "Hot Spot - 90% Confidence" if z > 0 else "Cold Spot - 90% Confidence"
        else:
            gi_bin = 0
            cls = "Not Significant"

        if gi_bin > 0:
            counts["hot_spots"] += 1
        elif gi_bin < 0:
            counts["cold_spots"] += 1
        else:
            counts["not_significant"] += 1

        neighbor_count = int(np.sum(dist_km[i] <= thresh)) - 1
        p_out = dict(props_list[i])
        p_out["gi_z_score"] = round(z, 4)
        p_out["gi_p_value"] = round(p_val, 6)
        p_out["gi_bin"] = gi_bin
        p_out["hotspot_class"] = cls
        p_out["neighbor_count"] = max(0, neighbor_count)

        out_features.append({"type": "Feature", "geometry": orig_geoms[i], "properties": p_out})

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": out_features,
            "properties": {
                "operation": "hot_spot_analysis_getis_ord",
                "value_field": value_field,
                "weight_type": wtype,
                "distance_threshold_km": round(thresh, 3),
                "sample_size": n,
                "skipped_missing_values": skipped,
                **counts,
            },
        },
        indent=2,
    )


def _idw_predict_row(dists_km: np.ndarray, values: np.ndarray, power: float, k: int) -> Tuple[float, float]:
    order = np.argsort(dists_km)[:k]
    d_sub = dists_km[order]
    v_sub = values[order]
    nearest_km = float(np.min(d_sub))
    exact_mask = d_sub < 1e-9
    if np.any(exact_mask):
        return float(np.mean(v_sub[exact_mask])), nearest_km
    weights = d_sub ** (-power)
    return float(np.sum(weights * v_sub) / np.sum(weights)), nearest_km


def idw_spatial_interpolation(
    geojson_data: Union[str, Dict[str, Any]],
    value_field: str,
    power: float = 2.0,
    grid_size: int = 15,
    k_neighbors: int = 12,
) -> str:
    """ArcGIS Equivalent: Spatial Analyst -> Interpolation -> IDW.

    Predicts a continuous spatial surface grid from sample observations via Inverse
    Distance Weighting with Leave-One-Out Cross-Validation (LOOCV) accuracy metrics.
    """
    if not value_field or not value_field.strip():
        return json.dumps({"error": "value_field is required for IDW interpolation."})
    if not math.isfinite(float(power)) or float(power) <= 0:
        return json.dumps({"error": "power must be a positive finite number."})
    p_exp = float(power)
    gsize = max(3, min(40, int(grid_size)))
    k = max(1, int(k_neighbors))

    try:
        coords, fields_map, _, _, skipped = _extract_features_and_centroids(geojson_data, [value_field])
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    vals = fields_map[value_field]
    n = len(vals)
    if n < 3:
        return json.dumps(
            {
                "error": (
                    f"IDW interpolation requires at least 3 features with finite numeric '{value_field}' "
                    f"(found {n}, skipped {skipped})."
                )
            }
        )

    k_eff = min(k, n)
    lons = coords[:, 0]
    lats = coords[:, 1]
    minx, maxx = float(np.min(lons)), float(np.max(lons))
    miny, maxy = float(np.min(lats)), float(np.max(lats))
    pad_x = max((maxx - minx) * 0.05, 1e-4)
    pad_y = max((maxy - miny) * 0.05, 1e-4)

    x_edges = np.linspace(minx - pad_x, maxx + pad_x, gsize + 1)
    y_edges = np.linspace(miny - pad_y, maxy + pad_y, gsize + 1)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])

    grid_coords = np.array(
        [[float(x_centers[c]), float(y_centers[r])] for r in range(gsize) for c in range(gsize)],
        dtype=float,
    )
    grid_dists = _haversine_distance_matrix_km(grid_coords, coords)

    surface_matrix = np.zeros((gsize, gsize), dtype=float)
    features: List[Dict[str, Any]] = []
    preds_all: List[float] = []

    idx = 0
    for r in range(gsize):
        y0, y1 = float(y_edges[r]), float(y_edges[r + 1])
        cy = float(y_centers[r])
        for c in range(gsize):
            x0, x1 = float(x_edges[c]), float(x_edges[c + 1])
            cx = float(x_centers[c])
            pred, nearest_km = _idw_predict_row(grid_dists[idx], vals, p_exp, k_eff)
            surface_matrix[r, c] = pred
            preds_all.append(pred)
            features.append(
                {
                    "type": "Feature",
                    "geometry": mapping(box(x0, y0, x1, y1)),
                    "properties": {
                        "row": r,
                        "col": c,
                        "center_lat": round(cy, 6),
                        "center_lon": round(cx, 6),
                        "predicted_value": round(pred, 4),
                        "nearest_obs_km": round(nearest_km, 4),
                    },
                }
            )
            idx += 1

    # Exact Leave-One-Out Cross-Validation (LOOCV)
    obs_dists = _haversine_distance_matrix_km(coords, coords)
    loocv_preds = np.zeros(n, dtype=float)
    k_loocv = min(k, n - 1)
    for i in range(n):
        d_other = np.delete(obs_dists[i], i)
        v_other = np.delete(vals, i)
        loocv_preds[i], _ = _idw_predict_row(d_other, v_other, p_exp, k_loocv)

    errors = loocv_preds - vals
    rmse = float(np.sqrt(np.mean(errors**2)))
    mae = float(np.mean(np.abs(errors)))
    ss_tot = float(np.sum((vals - np.mean(vals)) ** 2))
    r2 = (1.0 - float(np.sum(errors**2)) / ss_tot) if ss_tot > 0 else None

    pred_arr = np.array(preds_all, dtype=float)
    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": features,
            "properties": {
                "operation": "idw_spatial_interpolation",
                "value_field": value_field,
                "power": p_exp,
                "grid_size": gsize,
                "cell_count": len(features),
                "k_neighbors": k_eff,
                "sample_size": n,
                "skipped_missing_values": skipped,
                "surface_stats": {
                    "min": round(float(np.min(pred_arr)), 4),
                    "max": round(float(np.max(pred_arr)), 4),
                    "mean": round(float(np.mean(pred_arr)), 4),
                    "std": round(float(np.std(pred_arr)), 4),
                },
                "loocv": {
                    "rmse": round(rmse, 4),
                    "mae": round(mae, 4),
                    "r_squared": round(r2, 4) if r2 is not None else None,
                },
                "grid_sample_5x5": surface_matrix[:5, :5].round(3).tolist(),
            },
        },
        indent=2,
    )


def spatial_regression_ols(
    geojson_data: Union[str, Dict[str, Any]],
    dependent_field: str,
    independent_fields: Union[List[str], str],
    distance_threshold_km: Optional[float] = None,
) -> str:
    """ArcGIS Equivalent: Spatial Statistics Tools -> Modeling Spatial Relationships -> OLS.

    Fits an Ordinary Least Squares regression model, computes t-stats, exact Student-t p-values,
    Variance Inflation Factors (VIF), Jarque-Bera residual normality, AICc, and Residual Global Moran's I.
    """
    dep = (dependent_field or "").strip()
    if not dep:
        return json.dumps({"error": "dependent_field is required."})

    if isinstance(independent_fields, str):
        ind_list = [s.strip() for s in independent_fields.split(",") if s.strip()]
    elif isinstance(independent_fields, (list, tuple)):
        ind_list = [str(s).strip() for s in independent_fields if str(s).strip()]
    else:
        ind_list = []

    if not ind_list:
        return json.dumps({"error": "independent_fields must be a non-empty list of field names."})
    if len(set(ind_list)) != len(ind_list) or dep in ind_list:
        return json.dumps({"error": "independent_fields must be distinct and exclude dependent_field."})

    try:
        coords, fields_map, orig_geoms, props_list, skipped = _extract_features_and_centroids(
            geojson_data, [dep] + ind_list
        )
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    n = len(coords)
    k = len(ind_list)
    if n < k + 3:
        return json.dumps(
            {
                "error": (
                    f"OLS requires at least {k + 3} complete numeric observations "
                    f"(found {n}, skipped {skipped})."
                )
            }
        )

    y = fields_map[dep]
    X_preds = np.column_stack([fields_map[col] for col in ind_list])
    X = np.column_stack([np.ones(n, dtype=float), X_preds])

    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    if rank < k + 1:
        return json.dumps(
            {"error": "Design matrix is rank-deficient (perfect multicollinearity or constant predictor)."}
        )

    y_hat = X @ beta
    residuals = y - y_hat
    df = n - k - 1
    rss = float(np.sum(residuals**2))
    tss = float(np.sum((y - np.mean(y)) ** 2))

    s2 = rss / df
    rmse = math.sqrt(rss / n)
    mae = float(np.mean(np.abs(residuals)))
    r2 = (1.0 - rss / tss) if tss > 0 else 1.0
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / df

    f_stat = ((tss - rss) / k) / s2 if (s2 > 0 and k > 0) else 0.0
    f_p_val = _f_test_p_value(f_stat, k, df)

    xtx_inv = np.linalg.inv(X.T @ X)
    std_errs = np.sqrt(np.maximum(np.diag(xtx_inv) * s2, 0.0))

    # VIF for k >= 2 predictors
    vifs: Dict[str, Optional[float]] = {}
    if k >= 2:
        for idx_col, name in enumerate(ind_list):
            y_j = X_preds[:, idx_col]
            other_cols = [X_preds[:, j] for j in range(k) if j != idx_col]
            X_other = np.column_stack([np.ones(n, dtype=float)] + other_cols)
            b_j, _, _, _ = np.linalg.lstsq(X_other, y_j, rcond=None)
            rss_j = float(np.sum((y_j - X_other @ b_j) ** 2))
            tss_j = float(np.sum((y_j - np.mean(y_j)) ** 2))
            r2_j = (1.0 - rss_j / tss_j) if tss_j > 0 else 1.0
            vifs[name] = round(1.0 / (1.0 - r2_j), 4) if r2_j < 1.0 - 1e-12 else None

    var_names = ["Intercept"] + ind_list
    coefficients = []
    for idx_v, vname in enumerate(var_names):
        b_val = float(beta[idx_v])
        se_val = float(std_errs[idx_v])
        t_val = (b_val / se_val) if se_val > 0 else 0.0
        p_val = _student_t_p_value(abs(t_val), df) if se_val > 0 else (0.0 if abs(b_val) > 0 else 1.0)
        entry: Dict[str, Any] = {
            "variable": vname,
            "coefficient": round(b_val, 6),
            "std_error": round(se_val, 6),
            "t_statistic": round(t_val, 4),
            "p_value": round(p_val, 6),
        }
        if idx_v > 0 and k >= 2:
            entry["vif"] = vifs.get(vname)
        coefficients.append(entry)

    # AICc & Jarque-Bera normality test
    rss_safe = max(rss, 1e-15)
    p_params = k + 2  # intercept + k predictors + sigma^2
    log_lik = -0.5 * n * (math.log(2.0 * math.pi) + math.log(rss_safe / n) + 1.0)
    aic = 2.0 * p_params - 2.0 * log_lik
    aicc = (
        aic + (2.0 * p_params * (p_params + 1)) / (n - p_params - 1)
        if (n - p_params - 1) > 0
        else None
    )

    m2 = rss / n
    if m2 > 0:
        m3 = float(np.mean(residuals**3))
        m4 = float(np.mean(residuals**4))
        skew = m3 / (m2 ** 1.5)
        kurt = m4 / (m2**2)
        jb = (n / 6.0) * (skew**2 + 0.25 * ((kurt - 3.0) ** 2))
        jb_p = math.exp(-jb / 2.0)
    else:
        jb = 0.0
        jb_p = 1.0

    # Residual Global Moran's I spatial autocorrelation check
    residual_diag: Dict[str, Any] = {"checked": False}
    if n >= 5 and rss > 0:
        dist_km = _haversine_distance_matrix_km(coords, coords)
        thresh = distance_threshold_km
        if thresh is None or float(thresh) <= 0:
            diag_inf = dist_km.copy()
            np.fill_diagonal(diag_inf, np.inf)
            median_nn = float(np.median(np.min(diag_inf, axis=1)))
            thresh = median_nn * 3.0 if median_nn > 0 else float(np.max(dist_km))
        else:
            thresh = float(thresh)

        with np.errstate(divide="ignore"):
            w = 1.0 / np.where(dist_km == 0, np.inf, dist_km)
        w[dist_km > thresh] = 0.0
        np.fill_diagonal(w, 0.0)
        row_sums = w.sum(axis=1)
        row_sums[row_sums == 0] = 1.0
        w = w / row_sums[:, None]
        s0 = float(np.sum(w))
        if s0 > 0:
            rz = residuals - float(np.mean(residuals))
            rs2 = float(np.sum(rz**2))
            if rs2 > 0:
                moran_i = float((n / s0) * (np.sum(w * np.outer(rz, rz)) / rs2))
                exp_i = -1.0 / (n - 1)
                s1 = float(0.5 * np.sum((w + w.T) ** 2))
                s2_w = float(np.sum((w.sum(axis=1) + w.sum(axis=0)) ** 2))
                b2 = float((n * np.sum(rz**4)) / (rs2**2))
                a_term = n * ((n**2 - 3 * n + 3) * s1 - n * s2_w + 3 * (s0**2))
                b_term = b2 * ((n**2 - n) * s1 - 2 * n * s2_w + 6 * (s0**2))
                c_term = (n - 1) * (n - 2) * (n - 3) * (s0**2)
                var_i = max(float((a_term - b_term) / c_term - (exp_i**2)) if c_term != 0 else 0.01, 1e-9)
                mz = (moran_i - exp_i) / math.sqrt(var_i)
                mp = float(math.erfc(abs(mz) / math.sqrt(2.0)))
                residual_diag = {
                    "checked": True,
                    "morans_i": round(moran_i, 4),
                    "z_score": round(mz, 4),
                    "p_value": round(mp, 6),
                    "distance_threshold_km": round(thresh, 2),
                    "spatial_autocorrelation_detected": bool(mp < 0.05),
                }

    std_resid_scale = math.sqrt(s2) if s2 > 0 else 1.0
    out_features: List[Dict[str, Any]] = []
    for i in range(n):
        p_out = dict(props_list[i])
        p_out["ols_predicted"] = round(float(y_hat[i]), 6)
        p_out["ols_residual"] = round(float(residuals[i]), 6)
        p_out["ols_std_residual"] = round(float(residuals[i] / std_resid_scale), 4)
        out_features.append({"type": "Feature", "geometry": orig_geoms[i], "properties": p_out})

    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": out_features,
            "properties": {
                "operation": "spatial_regression_ols",
                "dependent_field": dep,
                "independent_fields": ind_list,
                "sample_size": n,
                "skipped_missing_values": skipped,
                "degrees_of_freedom": df,
                "r_squared": round(r2, 6),
                "adj_r_squared": round(adj_r2, 6),
                "rmse": round(rmse, 6),
                "mae": round(mae, 6),
                "f_statistic": round(f_stat, 4),
                "f_p_value": round(f_p_val, 6),
                "aicc": round(aicc, 4) if aicc is not None else None,
                "jarque_bera": round(jb, 4),
                "jarque_bera_p_value": round(jb_p, 6),
                "coefficients": coefficients,
                "residual_diagnostics": residual_diag,
            },
        },
        indent=2,
    )
