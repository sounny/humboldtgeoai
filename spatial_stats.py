"""OpenArcGIS Spatial Statistics Toolbox.

Recreates ArcGIS Spatial Statistics tools using open scientific standards (NumPy, SciPy, Shapely):
- spatial_autocorrelation_morans_i: Global Moran's I test for spatial clustering vs. dispersion.
- directional_distribution_ellipse: Mean center, median center, and Standard Deviational Ellipse.
- kernel_density_estimation: Metric 2D Gaussian Kernel Density Estimation (KDE) surface & hotspot peak.
- spatial_clustering_dbscan: Density-based spatial clustering of point events with noise isolation.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from shapely.geometry import Point, Polygon, mapping

from validation import load_geojson_input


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
