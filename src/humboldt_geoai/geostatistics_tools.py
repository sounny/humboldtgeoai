"""Geostatistics Toolbox: Ordinary Kriging and Geographically Weighted Regression.

Open-standards equivalents of ArcGIS Geostatistical Analyst and Spatial Statistics modeling tools (NumPy only):
- ordinary_kriging_interpolation: empirical semivariogram, spherical/exponential/Gaussian model fitting (gstat-style
  N/h^2 weighted least squares), ordinary kriging predictions and kriging variance, and leave-one-out validation.
- geographically_weighted_regression: GWR with adaptive or fixed bisquare/Gaussian kernels, AICc bandwidth selection,
  local coefficients, standard errors, t-values, and local R^2.

Coordinates are projected to a local azimuthal equidistant plane centered on the samples (meters), so
distances are in meters. Results derive only from the
supplied sample features. Nothing is fabricated.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from pyproj import CRS, Transformer
from shapely.geometry import box, mapping, shape

from humboldt_geoai.tool_common import (
    error_json as _err,
    features_of as _features_of,
    round_or_none as _clean,
    to_float,
)
from humboldt_geoai.validation import load_geojson_input

__all__ = ["ordinary_kriging_interpolation", "geographically_weighted_regression", "register_tools"]

_EPS = 1e-12
_MIN_KRIGING_POINTS = 5
_MAX_KRIGING_POINTS = 2000
_MAX_GWR_POINTS = 1500
_MAX_GWR_AUTO_POINTS = 600
_MAX_GRID = 40
_MIN_GRID = 3
_MAX_TARGETS = 5000
_MAX_NEIGHBORS = 40
_MIN_LAGS = 5
_MAX_LAGS = 30
_RANGE_CANDIDATES = 60
_MAX_EXTENT_DEG = 30.0
_GWR_MIN_EXTRA = 3
_GWR_BANDWIDTH_STEPS = 10
_RMSSE_LOW = 0.5
_RMSSE_HIGH = 1.5
_VARIOGRAM_MODELS = ("spherical", "exponential", "gaussian")
_KERNELS = ("bisquare", "gaussian")


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------


def _point_samples(
    geojson_data: Any, fields: Sequence[str]
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return lon/lat centroids, numeric field matrix, properties, and geometries for features with finite fields."""
    feats = _features_of(load_geojson_input(geojson_data))
    coords, rows, props, geoms = [], [], [], []
    for feat in feats:
        if not feat.get("geometry"):
            continue
        p = dict(feat.get("properties") or {})
        vals = [to_float(p.get(f)) for f in fields]
        if any(v is None for v in vals):
            continue
        geom = shape(feat["geometry"])
        if geom.is_empty:
            continue
        centroid = geom.centroid
        coords.append([float(centroid.x), float(centroid.y)])
        rows.append(vals)
        props.append(p)
        geoms.append(feat["geometry"])
    if not coords:
        raise ValueError(f"No features have finite numeric values for field(s) {list(fields)}.")
    return np.array(coords, dtype=float), np.array(rows, dtype=float), props, geoms


def _local_projection(coords: np.ndarray) -> Tuple[str, Transformer, Transformer]:
    """Azimuthal equidistant projection centered on the samples (meters; exact distances from the center)."""
    span_lon = float(np.ptp(coords[:, 0]))
    span_lat = float(np.ptp(coords[:, 1]))
    if span_lon > _MAX_EXTENT_DEG or span_lat > _MAX_EXTENT_DEG:
        raise ValueError(
            f"Sample extent exceeds {_MAX_EXTENT_DEG} degrees; subset to a regional area."
        )
    lat0, lon0 = float(np.mean(coords[:, 1])), float(np.mean(coords[:, 0]))
    label = f"aeqd(lat_0={lat0:.5f}, lon_0={lon0:.5f})"
    crs = CRS.from_proj4(f"+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m +no_defs")
    fwd = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    inv = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    return label, fwd, inv


def _project(fwd: Transformer, coords: np.ndarray) -> np.ndarray:
    x, y = fwd.transform(coords[:, 0], coords[:, 1])
    return np.column_stack([np.asarray(x, dtype=float), np.asarray(y, dtype=float)])


def _pair_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.hypot(a[:, 0][:, None] - b[:, 0][None, :], a[:, 1][:, None] - b[:, 1][None, :])


# ---------------------------------------------------------------------------
# ordinary kriging
# ---------------------------------------------------------------------------


def _unit_variogram(model: str, h: np.ndarray, rng_m: float) -> np.ndarray:
    ratio = np.asarray(h, dtype=float) / rng_m
    if model == "spherical":
        return np.where(ratio < 1.0, 1.5 * ratio - 0.5 * ratio**3, 1.0)
    if model == "exponential":
        return 1.0 - np.exp(-3.0 * ratio)
    return 1.0 - np.exp(-3.0 * ratio**2)


def _variogram_gamma(model: str, h: np.ndarray, nugget: float, psill: float, rng_m: float) -> np.ndarray:
    gamma = nugget + psill * _unit_variogram(model, h, rng_m)
    return np.where(np.asarray(h) > 0, gamma, 0.0)


def _empirical_variogram(xy: np.ndarray, values: np.ndarray, n_lags: int) -> Dict[str, np.ndarray]:
    dist = _pair_distances(xy, xy)
    iu = np.triu_indices(len(values), k=1)
    d = dist[iu]
    sq = 0.5 * (values[:, None] - values[None, :])[iu] ** 2
    max_lag = 0.5 * float(d.max())
    edges = np.linspace(0.0, max_lag, n_lags + 1)
    which = np.digitize(d, edges[1:-1])
    lag, gamma, pairs = [], [], []
    for b in range(n_lags):
        sel = (which == b) & (d <= max_lag)
        if sel.any():
            lag.append(float(d[sel].mean()))
            gamma.append(float(sq[sel].mean()))
            pairs.append(int(sel.sum()))
    return {"lag": np.array(lag), "gamma": np.array(gamma), "pairs": np.array(pairs), "max_dist": np.array([d.max()])}


def _fit_model_for_range(
    model: str, rng_m: float, lag: np.ndarray, gamma: np.ndarray, weights: np.ndarray
) -> Tuple[float, float, float]:
    """Weighted least squares for (nugget, partial sill) at a fixed range; returns (nugget, psill, weighted SSE)."""
    g = _unit_variogram(model, lag, rng_m)
    sw = weights.sum()
    sg = (weights * g).sum()
    sgg = (weights * g * g).sum()
    sy = (weights * gamma).sum()
    sgy = (weights * g * gamma).sum()
    det = sw * sgg - sg * sg
    nugget, psill = (sy / sw, 0.0) if abs(det) <= _EPS else ((sgg * sy - sg * sgy) / det, (sw * sgy - sg * sy) / det)
    if nugget < 0 or psill < 0:
        nugget = 0.0
        psill = max(sgy / sgg, 0.0) if sgg > _EPS else 0.0
        if psill <= 0:
            nugget, psill = float(sy / sw), 0.0
    sse = float((weights * (gamma - (nugget + psill * g)) ** 2).sum())
    return float(nugget), float(psill), sse


def _fit_variogram(emp: Dict[str, np.ndarray], model: str) -> Dict[str, Any]:
    lag, gamma, pairs = emp["lag"], emp["gamma"], emp["pairs"]
    weights = pairs / np.maximum(lag, _EPS) ** 2
    candidates = _VARIOGRAM_MODELS if model == "auto" else (model,)
    ranges = np.linspace(float(lag.min()), float(emp["max_dist"][0]), _RANGE_CANDIDATES)
    best: Optional[Dict[str, Any]] = None
    summary = []
    for name in candidates:
        fits = [(r,) + _fit_model_for_range(name, float(r), lag, gamma, weights) for r in ranges]
        r_best, n_best, p_best, sse_best = min(fits, key=lambda item: item[3])
        summary.append({"model": name, "weighted_sse": _clean(sse_best, 8)})
        if best is None or sse_best < best["weighted_sse"]:
            best = {"model": name, "nugget": n_best, "partial_sill": p_best, "range_m": float(r_best),
                    "weighted_sse": sse_best}
    assert best is not None
    best["sill"] = best["nugget"] + best["partial_sill"]
    best["candidates"] = summary
    return best


def _krige_point(
    target: np.ndarray, xy: np.ndarray, values: np.ndarray, vg: Dict[str, Any], k: int, exclude: Optional[int]
) -> Tuple[float, float]:
    dist = np.hypot(xy[:, 0] - target[0], xy[:, 1] - target[1])
    if exclude is not None:
        dist = dist.copy()
        dist[exclude] = np.inf
    idx = np.argpartition(dist, min(k, len(dist) - 1) - 1)[:k] if k < len(dist) else np.arange(len(dist))
    idx = idx[np.isfinite(dist[idx])]
    pts, vals = xy[idx], values[idx]
    m = len(idx)
    gmat = _variogram_gamma(vg["model"], _pair_distances(pts, pts), vg["nugget"], vg["partial_sill"], vg["range_m"])
    lhs = np.ones((m + 1, m + 1))
    lhs[:m, :m] = gmat
    lhs[m, m] = 0.0
    rhs = np.ones(m + 1)
    rhs[:m] = _variogram_gamma(vg["model"], dist[idx], vg["nugget"], vg["partial_sill"], vg["range_m"])
    try:
        sol = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    return float(sol[:m] @ vals), float(max(sol[:m] @ rhs[:m] + sol[m], 0.0))


def _krige_many(
    targets: np.ndarray, xy: np.ndarray, values: np.ndarray, vg: Dict[str, Any], k: int
) -> Tuple[np.ndarray, np.ndarray]:
    preds = np.empty(len(targets))
    variances = np.empty(len(targets))
    for i, t in enumerate(targets):
        preds[i], variances[i] = _krige_point(t, xy, values, vg, k, None)
    return preds, variances


def _loocv(xy: np.ndarray, values: np.ndarray, vg: Dict[str, Any], k: int) -> Dict[str, Any]:
    preds = np.empty(len(values))
    variances = np.empty(len(values))
    for i in range(len(values)):
        preds[i], variances[i] = _krige_point(xy[i], xy, values, vg, k, i)
    err = preds - values
    ss_tot = float(((values - values.mean()) ** 2).sum())
    std_err = err / np.sqrt(np.maximum(variances, _EPS))
    return {
        "rmse": _clean(float(np.sqrt(np.mean(err**2))), 6),
        "mae": _clean(float(np.mean(np.abs(err))), 6),
        "r_squared": _clean(1.0 - float((err**2).sum()) / ss_tot, 6) if ss_tot > _EPS else None,
        "mean_standardized_error": _clean(float(np.mean(std_err)), 6),
        "root_mean_square_standardized_error": _clean(float(np.sqrt(np.mean(std_err**2))), 6),
    }


def _calibration_notes(cv: Dict[str, Any]) -> List[str]:
    rms = cv.get("root_mean_square_standardized_error")
    if rms is None or _RMSSE_LOW <= rms <= _RMSSE_HIGH:
        return []
    return [
        f"Kriging variance is poorly calibrated (RMS standardized error {rms}; ideal is about 1). "
        "Treat kriging_std as optimistic and compare variogram models or add a nugget."
    ]


def _dedupe(xy: np.ndarray, values: np.ndarray, coords: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Average values at coincident locations (centimeter tolerance) so the kriging system stays non-singular."""
    keys = np.round(xy, 2)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    if counts.size == len(values):
        return xy, values, coords, 0
    n_groups = counts.size
    avg_vals = np.bincount(inverse, weights=values, minlength=n_groups) / counts
    avg_xy = np.column_stack([np.bincount(inverse, weights=xy[:, d], minlength=n_groups) / counts for d in range(2)])
    avg_ll = np.column_stack(
        [np.bincount(inverse, weights=coords[:, d], minlength=n_groups) / counts for d in range(2)]
    )
    return avg_xy, avg_vals, avg_ll, len(values) - n_groups


def _grid_cells(coords: np.ndarray, size: int) -> Tuple[np.ndarray, List[Tuple[float, float, float, float]]]:
    minx, maxx = float(coords[:, 0].min()), float(coords[:, 0].max())
    miny, maxy = float(coords[:, 1].min()), float(coords[:, 1].max())
    pad_x, pad_y = max((maxx - minx) * 0.05, 1e-4), max((maxy - miny) * 0.05, 1e-4)
    xe = np.linspace(minx - pad_x, maxx + pad_x, size + 1)
    ye = np.linspace(miny - pad_y, maxy + pad_y, size + 1)
    centers, cells = [], []
    for r in range(size):
        for c in range(size):
            centers.append([0.5 * (xe[c] + xe[c + 1]), 0.5 * (ye[r] + ye[r + 1])])
            cells.append((float(xe[c]), float(ye[r]), float(xe[c + 1]), float(ye[r + 1])))
    return np.array(centers), cells


def _constant_field_result(value: float, n: int, field: str) -> str:
    return json.dumps(
        {
            "operation": "ordinary_kriging_interpolation",
            "value_field": field,
            "note": "All sample values are identical; the surface is that constant with zero variance.",
            "constant_value": value,
            "sample_size": n,
        },
        indent=2,
    )


def _kriging_inputs_error(model: str, grid_size: int, n_lags: int, max_neighbors: int) -> Optional[str]:
    if model not in ("auto",) + _VARIOGRAM_MODELS:
        return f"variogram_model must be 'auto' or one of {list(_VARIOGRAM_MODELS)}."
    if grid_size < _MIN_GRID or grid_size > _MAX_GRID:
        return f"grid_size must be between {_MIN_GRID} and {_MAX_GRID}."
    if n_lags < _MIN_LAGS or n_lags > _MAX_LAGS:
        return f"n_lags must be between {_MIN_LAGS} and {_MAX_LAGS}."
    if max_neighbors < _MIN_KRIGING_POINTS or max_neighbors > _MAX_NEIGHBORS:
        return f"max_neighbors must be between {_MIN_KRIGING_POINTS} and {_MAX_NEIGHBORS}."
    return None


def _prediction_features(
    preds: np.ndarray, variances: np.ndarray, cells: Sequence[Any], centers_ll: np.ndarray, target_props: Sequence[Any]
) -> List[Dict[str, Any]]:
    features = []
    for i, (pred, var) in enumerate(zip(preds, variances)):
        props = {
            "predicted_value": _clean(pred, 5),
            "kriging_variance": _clean(var, 6),
            "kriging_std": _clean(math.sqrt(var), 5),
        }
        if cells:
            x0, y0, x1, y1 = cells[i]
            props.update(
                {
                    "center_lon": round(float(centers_ll[i, 0]), 6),
                    "center_lat": round(float(centers_ll[i, 1]), 6),
                }
            )
            geometry = mapping(box(x0, y0, x1, y1))
        else:
            props.update(target_props[i])
            geometry = {"type": "Point", "coordinates": [float(centers_ll[i, 0]), float(centers_ll[i, 1])]}
        features.append({"type": "Feature", "geometry": geometry, "properties": props})
    return features


def ordinary_kriging_interpolation(
    geojson_data: Union[str, Dict[str, Any]],
    value_field: str,
    variogram_model: str = "auto",
    grid_size: int = 20,
    max_neighbors: int = 16,
    n_lags: int = 12,
    target_geojson: Union[str, Dict[str, Any], None] = None,
) -> str:
    """ArcGIS Equivalent: Geostatistical Analyst -> Kriging / Spatial Analyst -> Interpolation -> Kriging.

    Fits an empirical semivariogram and a spherical, exponential, or Gaussian model (gstat-style N/h^2 weighted
    least squares; 'auto' keeps the lowest weighted SSE), then performs ordinary kriging with the nearest
    `max_neighbors` samples. Predicts on a `grid_size` x `grid_size` cell grid, or at the points in `target_geojson`.
    Returns predictions, kriging variance, the fitted variogram, and leave-one-out cross-validation
    (RMSE, MAE, R^2, mean and RMS standardized error).
    """
    problem = _kriging_inputs_error(variogram_model, int(grid_size), int(n_lags), int(max_neighbors))
    if problem or not value_field:
        return _err(problem or "value_field is required.")
    try:
        coords, mat, _, _ = _point_samples(geojson_data, [value_field])
        if len(coords) > _MAX_KRIGING_POINTS:
            raise ValueError(f"At most {_MAX_KRIGING_POINTS} sample features are supported (got {len(coords)}).")
        epsg, fwd, inv = _local_projection(coords)
        xy, values, coords, merged = _dedupe(_project(fwd, coords), mat[:, 0], coords)
        if len(values) < _MIN_KRIGING_POINTS:
            raise ValueError(
                f"Kriging needs at least {_MIN_KRIGING_POINTS} distinct sample locations (got {len(values)})."
            )
        if float(np.ptp(values)) <= _EPS:
            return _constant_field_result(float(values[0]), len(values), value_field)
        targets_ll, cells, target_props = _kriging_targets(coords, int(grid_size), target_geojson)
    except ValueError as exc:
        return _err(str(exc))

    emp = _empirical_variogram(xy, values, int(n_lags))
    vg = _fit_variogram(emp, variogram_model)
    k = min(int(max_neighbors), len(values))
    preds, variances = _krige_many(_project(fwd, targets_ll), xy, values, vg, k)
    features = _prediction_features(preds, variances, cells, targets_ll, target_props)
    cv = _loocv(xy, values, vg, k)
    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": features,
            "properties": {
                "operation": "ordinary_kriging_interpolation",
                "value_field": value_field,
                "projection": epsg,
                "sample_size": len(values),
                "merged_duplicate_locations": merged,
                "max_neighbors": k,
                "output": "grid_cells" if cells else "target_points",
                "feature_count": len(features),
                "variogram": {
                    "model": vg["model"],
                    "nugget": _clean(vg["nugget"], 6),
                    "partial_sill": _clean(vg["partial_sill"], 6),
                    "sill": _clean(vg["sill"], 6),
                    "range_m": _clean(vg["range_m"], 2),
                    "weighted_sse": _clean(vg["weighted_sse"], 8),
                    "candidates": vg["candidates"],
                },
                "empirical_variogram": [
                    {"lag_m": _clean(h, 2), "semivariance": _clean(g, 6), "pairs": int(n)}
                    for h, g, n in zip(emp["lag"], emp["gamma"], emp["pairs"])
                ],
                "surface_stats": {
                    "min": _clean(preds.min(), 5),
                    "max": _clean(preds.max(), 5),
                    "mean": _clean(preds.mean(), 5),
                    "mean_kriging_std": _clean(float(np.sqrt(variances).mean()), 5),
                },
                "loocv": cv,
                "warnings": _calibration_notes(cv),
            },
        },
        indent=2,
    )


def _kriging_targets(
    coords: np.ndarray, grid_size: int, target_geojson: Any
) -> Tuple[np.ndarray, Sequence[Any], List[Dict[str, Any]]]:
    if target_geojson is None:
        centers, cells = _grid_cells(coords, grid_size)
        return centers, cells, []
    feats = _features_of(load_geojson_input(target_geojson))
    pts, props = [], []
    for feat in feats:
        geom = shape(feat["geometry"]) if feat.get("geometry") else None
        if geom is not None and geom.geom_type == "Point":
            pts.append([float(geom.x), float(geom.y)])
            props.append(dict(feat.get("properties") or {}))
    if not pts:
        raise ValueError("target_geojson contains no Point features.")
    if len(pts) > _MAX_TARGETS:
        raise ValueError(f"At most {_MAX_TARGETS} target points are supported (got {len(pts)}).")
    return np.array(pts), [], props


# ---------------------------------------------------------------------------
# geographically weighted regression
# ---------------------------------------------------------------------------


def _kernel_weights(dist_row: np.ndarray, bandwidth: float, kernel: str) -> np.ndarray:
    ratio = dist_row / max(bandwidth, _EPS)
    if kernel == "bisquare":
        return np.where(ratio < 1.0, (1.0 - ratio**2) ** 2, 0.0)
    return np.exp(-0.5 * ratio**2)


def _bandwidth_for(dist_row: np.ndarray, k_neighbors: Optional[int], fixed_m: Optional[float]) -> float:
    if fixed_m is not None:
        return fixed_m
    return float(np.sort(dist_row)[min(int(k_neighbors or 1), len(dist_row)) - 1])


def _gwr_fit(
    dist: np.ndarray, x: np.ndarray, y: np.ndarray, kernel: str, k_neighbors: Optional[int], fixed_m: Optional[float],
    full: bool,
) -> Dict[str, Any]:
    n, p = x.shape
    betas = np.zeros((n, p))
    hat_diag = np.zeros(n)
    hat_rows = np.zeros((n, n)) if full else None
    cov_diag = np.zeros((n, p)) if full else None
    local_r2 = np.zeros(n) if full else None
    for i in range(n):
        w = _kernel_weights(dist[i], _bandwidth_for(dist[i], k_neighbors, fixed_m), kernel)
        xtw = x.T * w
        a_inv = np.linalg.pinv(xtw @ x)
        c_mat = a_inv @ xtw
        betas[i] = c_mat @ y
        s_row = x[i] @ c_mat
        hat_diag[i] = s_row[i]
        if full:
            hat_rows[i] = s_row
            cov_diag[i] = (c_mat**2).sum(axis=1)
            resid = y - x @ betas[i]
            ybar = (w * y).sum() / max(w.sum(), _EPS)
            tss = float((w * (y - ybar) ** 2).sum())
            local_r2[i] = 1.0 - float((w * resid**2).sum()) / tss if tss > _EPS else 0.0
    fitted = (x * betas).sum(axis=1)
    rss = float(((y - fitted) ** 2).sum())
    trace = float(hat_diag.sum())
    sigma_ml = math.sqrt(max(rss, _EPS) / n)
    aicc = 2.0 * n * math.log(sigma_ml) + n * math.log(2.0 * math.pi) + n * (n + trace) / max(n - 2.0 - trace, _EPS)
    out: Dict[str, Any] = {"betas": betas, "fitted": fitted, "rss": rss, "trace": trace, "aicc": aicc}
    if full:
        out.update({"hat_rows": hat_rows, "cov_diag": cov_diag, "local_r2": local_r2})
    return out


def _select_bandwidth(dist: np.ndarray, x: np.ndarray, y: np.ndarray, kernel: str) -> Tuple[int, List[Dict[str, Any]]]:
    n, p = x.shape
    low = p + _GWR_MIN_EXTRA
    cands = sorted({int(round(v)) for v in np.geomspace(low, n, _GWR_BANDWIDTH_STEPS)})
    log: List[Dict[str, Any]] = []
    scores: Dict[int, float] = {}
    for k in cands:
        scores[k] = _gwr_fit(dist, x, y, kernel, k, None, False)["aicc"]
        log.append({"neighbors": k, "aicc": _clean(scores[k], 4)})
    best = min(scores, key=lambda key: scores[key])
    pos = cands.index(best)
    lo, hi = cands[max(pos - 1, 0)], cands[min(pos + 1, len(cands) - 1)]
    for k in sorted({int(round(v)) for v in np.linspace(lo, hi, _GWR_BANDWIDTH_STEPS)}):
        if k not in scores and low <= k <= n:
            scores[k] = _gwr_fit(dist, x, y, kernel, k, None, False)["aicc"]
            log.append({"neighbors": k, "aicc": _clean(scores[k], 4)})
    return min(scores, key=lambda key: scores[key]), log


def _ols_summary(x: np.ndarray, y: np.ndarray, names: Sequence[str]) -> Dict[str, Any]:
    n, p = x.shape
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    rss = float(((y - x @ beta) ** 2).sum())
    tss = float(((y - y.mean()) ** 2).sum())
    sigma_ml = math.sqrt(max(rss, _EPS) / n)
    aicc = 2.0 * n * math.log(sigma_ml) + n * math.log(2.0 * math.pi) + n * (n + p) / max(n - 2.0 - p, _EPS)
    return {
        "coefficients": {nm: _clean(b, 6) for nm, b in zip(names, beta)},
        "r_squared": _clean(1.0 - rss / tss, 6) if tss > _EPS else None,
        "aicc": _clean(aicc, 4),
    }


def _coefficient_stats(betas: np.ndarray, names: Sequence[str]) -> Dict[str, Dict[str, Optional[float]]]:
    out = {}
    for j, nm in enumerate(names):
        col = betas[:, j]
        out[nm] = {
            "min": _clean(col.min(), 6),
            "q1": _clean(np.percentile(col, 25.0), 6),
            "median": _clean(np.median(col), 6),
            "q3": _clean(np.percentile(col, 75.0), 6),
            "max": _clean(col.max(), 6),
        }
    return out


def _gwr_inputs_error(
    kernel: str, k_neighbors: Optional[int], fixed_km: Optional[float], n: int, p: int
) -> Optional[str]:
    if kernel not in _KERNELS:
        return f"kernel must be one of {list(_KERNELS)}."
    if n > _MAX_GWR_POINTS:
        return f"At most {_MAX_GWR_POINTS} features are supported (got {n})."
    if n < p + _GWR_MIN_EXTRA + 1:
        return f"GWR needs at least {p + _GWR_MIN_EXTRA + 1} features for {p} parameters (got {n})."
    if fixed_km is None and k_neighbors is None and n > _MAX_GWR_AUTO_POINTS:
        return f"Automatic bandwidth search supports up to {_MAX_GWR_AUTO_POINTS} features; supply bandwidth_neighbors."
    if fixed_km is not None and float(fixed_km) <= 0:
        return "fixed_bandwidth_km must be positive."
    if k_neighbors is not None and not (p + _GWR_MIN_EXTRA <= int(k_neighbors) <= n):
        return f"bandwidth_neighbors must be between {p + _GWR_MIN_EXTRA} and {n}."
    return None


def geographically_weighted_regression(
    geojson_data: Union[str, Dict[str, Any]],
    dependent_field: str,
    independent_fields: Union[str, Sequence[str]],
    kernel: str = "bisquare",
    bandwidth_neighbors: Optional[int] = None,
    fixed_bandwidth_km: Optional[float] = None,
) -> str:
    """ArcGIS Equivalent: Spatial Statistics -> Modeling Spatial Relationships -> Geographically Weighted Regression.

    Fits a local weighted least-squares model at every feature centroid (UTM metric distances). `kernel` is
    'bisquare' or 'gaussian'. The bandwidth is adaptive (`bandwidth_neighbors` nearest features; chosen by minimizing
    AICc when omitted) or fixed (`fixed_bandwidth_km`). Returns local intercept/coefficients, standard errors,
    t-values, local R^2, fitted values and residuals per feature, plus AICc, effective parameters, global R^2,
    and an OLS comparison.
    """
    names = [independent_fields] if isinstance(independent_fields, str) else list(independent_fields or [])
    names = [n.strip() for chunk in names for n in str(chunk).split(",") if n.strip()]
    if not dependent_field or not names:
        return _err("dependent_field and at least one independent field are required.")
    try:
        coords, mat, props, geoms = _point_samples(geojson_data, [dependent_field] + names)
        problem = _gwr_inputs_error(kernel, bandwidth_neighbors, fixed_bandwidth_km, len(coords), len(names) + 1)
        if problem:
            raise ValueError(problem)
        _, fwd, _ = _local_projection(coords)
    except ValueError as exc:
        return _err(str(exc))

    xy = _project(fwd, coords)
    y = mat[:, 0]
    x = np.column_stack([np.ones(len(y)), mat[:, 1:]])
    dist = _pair_distances(xy, xy)
    fixed_m = float(fixed_bandwidth_km) * 1000.0 if fixed_bandwidth_km is not None else None
    log: List[Dict[str, Any]] = []
    k_used = None if fixed_m is not None else bandwidth_neighbors
    if fixed_m is None and k_used is None:
        k_used, log = _select_bandwidth(dist, x, y, kernel)
    fit = _gwr_fit(dist, x, y, kernel, k_used, fixed_m, True)

    n, p = x.shape
    trace = fit["trace"]
    delta1 = n - 2.0 * trace + float((fit["hat_rows"] ** 2).sum())
    sigma2 = fit["rss"] / max(delta1, _EPS)
    se = np.sqrt(sigma2 * fit["cov_diag"])
    labels = ["intercept"] + names
    residual = y - fit["fitted"]
    features = []
    for i, (geom, prop) in enumerate(zip(geoms, props)):
        out = dict(prop)
        for j, nm in enumerate(labels):
            out[f"coef_{nm}"] = _clean(fit["betas"][i, j], 8)
            out[f"tvalue_{nm}"] = _clean(fit["betas"][i, j] / se[i, j], 5) if se[i, j] > _EPS else None
        out.update(
            {
                "gwr_fitted": _clean(fit["fitted"][i], 6),
                "gwr_residual": _clean(residual[i], 6),
                "local_r2": _clean(fit["local_r2"][i], 5),
            }
        )
        features.append({"type": "Feature", "geometry": geom, "properties": out})
    tss = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - fit["rss"] / tss if tss > _EPS else None
    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": features,
            "properties": {
                "operation": "geographically_weighted_regression",
                "dependent_field": dependent_field,
                "independent_fields": names,
                "kernel": kernel,
                "bandwidth": {"type": "fixed_km" if fixed_m is not None else "adaptive_neighbors",
                              "value": fixed_bandwidth_km if fixed_m is not None else int(k_used)},
                "bandwidth_search": log,
                "feature_count": n,
                "effective_parameters": _clean(trace, 4),
                "residual_sum_squares": _clean(fit["rss"], 6),
                "sigma": _clean(math.sqrt(sigma2), 6),
                "aicc": _clean(fit["aicc"], 4),
                "r_squared": _clean(r2, 6) if r2 is not None else None,
                "adjusted_r_squared": _clean(1.0 - (1.0 - r2) * (n - 1) / max(n - trace - 1, _EPS), 6)
                if r2 is not None
                else None,
                "coefficient_summary": _coefficient_stats(fit["betas"], labels),
                "ols_comparison": _ols_summary(x, y, labels),
            },
        },
        indent=2,
    )


def register_tools(registry: Any) -> None:
    """Register this toolbox's tools on a ToolRegistry."""
    registry.register_tool(
        name="ordinary_kriging_interpolation",
        description="Ordinary kriging with automatic semivariogram fitting (spherical/exponential/Gaussian), kriging "
        "variance surface, and leave-one-out cross-validation",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"description": "Sample GeoJSON (features with numeric value_field), path, or @layer"},
                "value_field": {"type": "string"},
                "variogram_model": {"type": "string", "enum": ["auto", "spherical", "exponential", "gaussian"],
                                    "default": "auto"},
                "grid_size": {"type": "integer", "default": 20, "description": "Cells per side (3-40)"},
                "max_neighbors": {"type": "integer", "default": 16},
                "n_lags": {"type": "integer", "default": 12},
                "target_geojson": {"description": "Optional Point GeoJSON to predict at instead of a grid"},
            },
            "required": ["geojson", "value_field"],
        },
        handler=lambda args: ordinary_kriging_interpolation(
            args.get("geojson", ""),
            str(args.get("value_field", "")),
            str(args.get("variogram_model", "auto")),
            int(args.get("grid_size", 20)),
            int(args.get("max_neighbors", 16)),
            int(args.get("n_lags", 12)),
            args.get("target_geojson"),
        ),
    )
    registry.register_tool(
        name="geographically_weighted_regression",
        description="GWR: local regression coefficients, t-values, and local R2 with AICc-selected adaptive bandwidth "
        "(bisquare/Gaussian kernels) and OLS comparison",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"description": "GeoJSON features, path, or @layer handle"},
                "dependent_field": {"type": "string"},
                "independent_fields": {"description": "Explanatory field(s): array or comma-separated string"},
                "kernel": {"type": "string", "enum": ["bisquare", "gaussian"], "default": "bisquare"},
                "bandwidth_neighbors": {"type": "integer", "description": "Adaptive bandwidth (omit for AICc search)"},
                "fixed_bandwidth_km": {"type": "number", "description": "Use a fixed bandwidth in km instead"},
            },
            "required": ["geojson", "dependent_field", "independent_fields"],
        },
        handler=lambda args: geographically_weighted_regression(
            args.get("geojson", ""),
            str(args.get("dependent_field", "")),
            args.get("independent_fields", []),
            str(args.get("kernel", "bisquare")),
            int(args["bandwidth_neighbors"]) if args.get("bandwidth_neighbors") is not None else None,
            float(args["fixed_bandwidth_km"]) if args.get("fixed_bandwidth_km") is not None else None,
        ),
    )
