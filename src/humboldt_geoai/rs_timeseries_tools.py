"""Remote Sensing Multispectral PCA, Unsupervised Classification & Phenology/Trend Toolbox.

Open-standards Earth Observation & time-series analysis tools (NumPy + stdlib math only):
- calculate_pca_spectral_bands: Principal Component Analysis (SVD) across multi-band 2D grids.
- unsupervised_kmeans_raster: Seeded k-means++ multispectral raster clustering with spectral signatures.
- analyze_ndvi_phenology_timeseries: SOS/POS/EOS/LOS phenology + Theil-Sen slope & Mann-Kendall trend test.

Outputs derive strictly from caller-supplied grids and time series. Nothing is fabricated.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from humboldt_geoai.tool_common import error_json as _err, round_or_none as _clean, validate_grid

__all__ = [
    "calculate_pca_spectral_bands",
    "unsupervised_kmeans_raster",
    "analyze_ndvi_phenology_timeseries",
    "register_tools",
]

_EPS = 1e-12
_MIN_BANDS = 2
_MAX_BANDS = 24
_MIN_KMEANS_CLUSTERS = 2
_MAX_KMEANS_CLUSTERS = 16
_DEFAULT_KMEANS_CLUSTERS = 4
_DEFAULT_MAX_ITER = 50
_MAX_KMEANS_ITER = 200
_DEFAULT_SEED = 42
_MIN_TIMESERIES_LEN = 4
_MAX_TIMESERIES_LEN = 5000
_DAYS_PER_YEAR = 365.25
_MIN_THRESHOLD_RATIO = 0.05
_MAX_THRESHOLD_RATIO = 0.8
_DEFAULT_THRESHOLD_RATIO = 0.2
_TREND_ALPHA = 0.05
_MIN_MK_N = 4
_MK_TIE_ADJ_NUM = 6
_MK_VAR_DENOM = 18.0


def _load_band_stack(bands: Any, nodata: Optional[float] = None) -> Tuple[List[str], np.ndarray, np.ndarray]:
    if not isinstance(bands, dict) or len(bands) < _MIN_BANDS:
        raise ValueError(f"bands must be an object mapping at least {_MIN_BANDS} band names to 2D grids.")
    if len(bands) > _MAX_BANDS:
        raise ValueError(f"At most {_MAX_BANDS} spectral bands are supported.")
    names = sorted(str(k) for k in bands)
    arrays = []
    for name in names:
        arr = validate_grid(bands[name])
        if nodata is not None:
            arr = np.where(np.isclose(arr, float(nodata)), np.nan, arr)
        arrays.append(arr)
    shapes = {a.shape for a in arrays}
    if len(shapes) != 1:
        raise ValueError(f"All bands must have identical shape; got {sorted(shapes)}.")
    stack = np.stack(arrays, axis=0)  # (B, R, C)
    valid_mask = np.all(np.isfinite(stack), axis=0)
    if int(np.sum(valid_mask)) < _MIN_BANDS:
        raise ValueError("Bands have fewer than 2 mutually valid pixels.")
    return names, stack, valid_mask


def _grid_to_list(arr: np.ndarray, digits: int = 5) -> List[List[Optional[float]]]:
    rounded = np.round(arr, digits)
    return [[None if not math.isfinite(v) else float(v) for v in row] for row in rounded]


def calculate_pca_spectral_bands(
    bands: Dict[str, Any],
    n_components: Optional[int] = None,
    standardize: bool = True,
    nodata: Optional[float] = None,
) -> str:
    """ArcGIS Equivalent: Spatial Analyst -> Multivariate -> Principal Components.

    Runs SVD-based Principal Component Analysis over named 2D spectral grids of identical shape, returning
    explained variance ratios, cumulative variance, band loadings, and transformed 2D principal component grids.
    """
    try:
        names, stack, valid_mask = _load_band_stack(bands, nodata)
    except ValueError as exc:
        return _err(str(exc))

    n_bands, rows, cols = stack.shape
    k = n_bands if n_components is None else int(n_components)
    if k < 1 or k > n_bands:
        return _err(f"n_components must be between 1 and {n_bands}.")

    matrix = stack[:, valid_mask].T  # (N_valid, B)
    means = matrix.mean(axis=0)
    centered = matrix - means
    if standardize:
        stds = matrix.std(axis=0)
        stds = np.where(stds > _EPS, stds, 1.0)
        centered = centered / stds

    _, singular_vals, vt = np.linalg.svd(centered, full_matrices=False)
    denom = max(len(matrix) - 1, 1)
    eigvals = (singular_vals ** 2) / denom
    total_var = float(eigvals.sum())
    if total_var <= _EPS:
        return _err("Spectral bands have zero variance across valid pixels.")

    explained_ratio = eigvals / total_var
    cum_ratio = np.cumsum(explained_ratio)
    scores = centered @ vt[:k].T

    pc_grids: Dict[str, List[List[Optional[float]]]] = {}
    for comp_idx in range(k):
        canvas = np.full((rows, cols), np.nan)
        canvas[valid_mask] = scores[:, comp_idx]
        pc_grids[f"PC{comp_idx + 1}"] = _grid_to_list(canvas, 5)

    loadings = {
        f"PC{i + 1}": {bname: _clean(float(vt[i, j]), 6) for j, bname in enumerate(names)}
        for i in range(k)
    }
    return json.dumps(
        {
            "operation": "calculate_pca_spectral_bands",
            "band_names": names,
            "shape": [rows, cols],
            "valid_pixels": int(valid_mask.sum()),
            "standardized": bool(standardize),
            "n_components": k,
            "explained_variance_ratio": [_clean(float(v), 6) for v in explained_ratio[:k]],
            "cumulative_variance_ratio": [_clean(float(v), 6) for v in cum_ratio[:k]],
            "band_loadings": loadings,
            "component_grids": pc_grids,
        },
        indent=2,
    )


def _kmeans_pp_init(data: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = data.shape[0]
    centers = np.empty((k, data.shape[1]), dtype=float)
    centers[0] = data[int(rng.integers(0, n))]
    min_d2 = np.sum((data - centers[0]) ** 2, axis=1)
    for c_idx in range(1, k):
        probs_sum = float(min_d2.sum())
        if probs_sum <= _EPS:
            centers[c_idx] = data[int(rng.integers(0, n))]
            continue
        probs = min_d2 / probs_sum
        chosen = int(rng.choice(n, p=probs))
        centers[c_idx] = data[chosen]
        new_d2 = np.sum((data - centers[c_idx]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, new_d2)
    return centers


def _run_kmeans(data: np.ndarray, k: int, max_iter: int, seed: int) -> Tuple[np.ndarray, np.ndarray, float, int]:
    rng = np.random.default_rng(seed)
    centers = _kmeans_pp_init(data, k, rng)
    labels = np.zeros(len(data), dtype=int)
    n_iter = 0
    for step in range(1, max_iter + 1):
        n_iter = step
        d2 = np.sum((data[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(d2, axis=1)
        if np.array_equal(new_labels, labels) and step > 1:
            break
        labels = new_labels
        for cid in range(k):
            sel = labels == cid
            if sel.any():
                centers[cid] = data[sel].mean(axis=0)
            else:
                centers[cid] = data[int(rng.integers(0, len(data)))]
    final_d2 = np.sum((data - centers[labels]) ** 2, axis=1)
    return labels, centers, float(final_d2.sum()), n_iter


def unsupervised_kmeans_raster(
    bands: Dict[str, Any],
    n_clusters: int = _DEFAULT_KMEANS_CLUSTERS,
    max_iter: int = _DEFAULT_MAX_ITER,
    seed: int = _DEFAULT_SEED,
    nodata: Optional[float] = None,
) -> str:
    """ArcGIS Equivalent: Spatial Analyst -> Multivariate -> Iso Cluster Unsupervised Classification.

    Clusters standardized multispectral pixel vectors via seeded k-means++ into `n_clusters` land-cover classes
    (1..k; null for nodata), returning the classified 2D grid and per-class spectral signatures.
    """
    k = int(n_clusters)
    if k < _MIN_KMEANS_CLUSTERS or k > _MAX_KMEANS_CLUSTERS:
        return _err(f"n_clusters must be between {_MIN_KMEANS_CLUSTERS} and {_MAX_KMEANS_CLUSTERS}.")
    iters = max(1, min(_MAX_KMEANS_ITER, int(max_iter)))
    try:
        names, stack, valid_mask = _load_band_stack(bands, nodata)
    except ValueError as exc:
        return _err(str(exc))

    _, rows, cols = stack.shape
    raw_pixels = stack[:, valid_mask].T
    if len(raw_pixels) < k:
        return _err(f"Need at least {k} valid pixels for {k} clusters (got {len(raw_pixels)}).")

    means = raw_pixels.mean(axis=0)
    stds = np.where(raw_pixels.std(axis=0) > _EPS, raw_pixels.std(axis=0), 1.0)
    norm_pixels = (raw_pixels - means) / stds
    labels, _, inertia, n_iter = _run_kmeans(norm_pixels, k, iters, int(seed))

    label_grid: List[List[Optional[int]]] = [[None] * cols for _ in range(rows)]
    flat_labels = np.full((rows, cols), 0, dtype=int)
    flat_labels[valid_mask] = labels + 1
    for r in range(rows):
        for c in range(cols):
            if valid_mask[r, c]:
                label_grid[r][c] = int(flat_labels[r, c])

    total_valid = len(raw_pixels)
    signatures = []
    for cid in range(k):
        sel = labels == cid
        cnt = int(sel.sum())
        band_stats = {
            bname: {
                "mean": _clean(float(raw_pixels[sel, j].mean()), 5) if cnt else None,
                "std": _clean(float(raw_pixels[sel, j].std()), 5) if cnt else None,
            }
            for j, bname in enumerate(names)
        }
        signatures.append(
            {
                "class_id": cid + 1,
                "pixel_count": cnt,
                "percent": _clean(100.0 * cnt / total_valid, 3),
                "spectral_signature": band_stats,
            }
        )

    return json.dumps(
        {
            "operation": "unsupervised_kmeans_raster",
            "band_names": names,
            "shape": [rows, cols],
            "valid_pixels": total_valid,
            "n_clusters": k,
            "iterations_run": n_iter,
            "seed": int(seed),
            "inertia": _clean(inertia, 4),
            "classes": signatures,
            "class_grid": label_grid,
        },
        indent=2,
    )


def _parse_ts(dates: Sequence[str], values: Sequence[Any]) -> Tuple[List[str], np.ndarray, np.ndarray]:
    if not isinstance(dates, (list, tuple)) or not isinstance(values, (list, tuple)):
        raise ValueError("dates and values must be JSON arrays of identical length.")
    if len(dates) != len(values):
        raise ValueError(f"dates ({len(dates)}) and values ({len(values)}) must have the same length.")
    if len(dates) < _MIN_TIMESERIES_LEN or len(dates) > _MAX_TIMESERIES_LEN:
        raise ValueError(f"Time series length must be between {_MIN_TIMESERIES_LEN} and {_MAX_TIMESERIES_LEN}.")

    parsed: List[Tuple[datetime, str, float]] = []
    for raw_d, raw_v in zip(dates, values):
        if raw_v is None or isinstance(raw_v, bool):
            continue
        val = float(raw_v)
        if not math.isfinite(val):
            continue
        dt = datetime.fromisoformat(str(raw_d).strip()[:10])
        parsed.append((dt, dt.strftime("%Y-%m-%d"), val))
    if len(parsed) < _MIN_TIMESERIES_LEN:
        raise ValueError(f"Need at least {_MIN_TIMESERIES_LEN} finite observations.")
    parsed.sort(key=lambda item: item[0])
    t0 = parsed[0][0]
    days = np.array([(item[0] - t0).total_seconds() / 86400.0 for item in parsed], dtype=float)
    iso_dates = [item[1] for item in parsed]
    vals = np.array([item[2] for item in parsed], dtype=float)
    return iso_dates, days, vals


def _mann_kendall_and_theil_sen(days: np.ndarray, vals: np.ndarray) -> Dict[str, Any]:
    n = len(vals)
    s_stat = 0
    slopes: List[float] = []
    for i in range(n - 1):
        for j in range(i + 1, n):
            diff = vals[j] - vals[i]
            if diff > _EPS:
                s_stat += 1
            elif diff < -_EPS:
                s_stat -= 1
            dt_yr = (days[j] - days[i]) / _DAYS_PER_YEAR
            if dt_yr > _EPS:
                slopes.append(float(diff / dt_yr))

    _, tie_counts = np.unique(np.round(vals, 8), return_counts=True)
    tie_corr = float(np.sum(tie_counts * (tie_counts - 1) * (2 * tie_counts + 5)))
    var_s = (n * (n - 1) * (2 * n + 5) - tie_corr) / _MK_VAR_DENOM if n >= _MIN_MK_N else 0.0
    if var_s > _EPS and s_stat != 0:
        z_stat = (s_stat - 1.0) / math.sqrt(var_s) if s_stat > 0 else (s_stat + 1.0) / math.sqrt(var_s)
        p_val = math.erfc(abs(z_stat) / math.sqrt(2.0))
    else:
        z_stat, p_val = 0.0, 1.0

    direction = "no significant trend"
    if p_val < _TREND_ALPHA:
        direction = "increasing" if s_stat > 0 else "decreasing"
    sen_slope = float(np.median(slopes)) if slopes else 0.0
    return {
        "mann_kendall_s": int(s_stat),
        "mann_kendall_z": _clean(z_stat, 5),
        "p_value_two_sided": _clean(p_val, 6),
        "trend_direction": direction,
        "theil_sen_slope_per_year": _clean(sen_slope, 6),
    }


def _phenology_metrics(iso_dates: Sequence[str], days: np.ndarray, vals: np.ndarray, ratio: float) -> Dict[str, Any]:
    pos_idx = int(np.argmax(vals))
    base_val = float(np.min(vals))
    peak_val = float(vals[pos_idx])
    amp = peak_val - base_val
    thresh = base_val + ratio * amp

    sos_idx = next((i for i in range(pos_idx + 1) if vals[i] >= thresh), 0)
    eos_idx = next((i for i in range(pos_idx, len(vals)) if vals[i] <= thresh), len(vals) - 1)
    los_days = float(days[eos_idx] - days[sos_idx])
    auc_total = float(np.trapezoid(np.maximum(vals - base_val, 0.0), days))
    return {
        "start_of_season_date": iso_dates[sos_idx],
        "peak_of_season_date": iso_dates[pos_idx],
        "end_of_season_date": iso_dates[eos_idx],
        "length_of_season_days": _clean(los_days, 2),
        "base_value": _clean(base_val, 5),
        "peak_value": _clean(peak_val, 5),
        "seasonal_amplitude": _clean(amp, 5),
        "threshold_value": _clean(thresh, 5),
        "integrated_season_auc": _clean(auc_total, 4),
    }


def analyze_ndvi_phenology_timeseries(
    dates: Sequence[str],
    values: Sequence[float],
    threshold_ratio: float = _DEFAULT_THRESHOLD_RATIO,
) -> str:
    """Compute vegetation phenology (SOS/POS/EOS/LOS/amplitude/AUC) plus Theil-Sen & Mann-Kendall trend.

    Identifies Start, Peak, End, and Length of Season via relative seasonal amplitude threshold, alongside
    non-parametric Theil-Sen median slope (per year) and tie-corrected Mann-Kendall trend test.
    """
    ratio = float(threshold_ratio)
    if ratio < _MIN_THRESHOLD_RATIO or ratio > _MAX_THRESHOLD_RATIO:
        return _err(f"threshold_ratio must be between {_MIN_THRESHOLD_RATIO} and {_MAX_THRESHOLD_RATIO}.")
    try:
        iso_dates, days, vals = _parse_ts(dates, values)
    except ValueError as exc:
        return _err(str(exc))

    pheno = _phenology_metrics(iso_dates, days, vals, ratio)
    trend = _mann_kendall_and_theil_sen(days, vals)
    return json.dumps(
        {
            "operation": "analyze_ndvi_phenology_timeseries",
            "observation_count": len(vals),
            "period_start": iso_dates[0],
            "period_end": iso_dates[-1],
            "threshold_ratio": ratio,
            "phenology": pheno,
            "trend": trend,
        },
        indent=2,
    )


def register_tools(registry: Any) -> None:
    """Register multispectral PCA, unsupervised classification, and phenology/trend tools."""
    band_schema = {
        "type": "object",
        "description": "Mapping of band name -> 2D numeric grid (identical shapes across all bands)",
    }
    registry.register_tool(
        name="calculate_pca_spectral_bands",
        description=(
            "SVD Principal Component Analysis across named 2D spectral bands (variance explained, loadings, PC grids)"
        ),
        parameters={
            "type": "object",
            "properties": {
                "bands": band_schema,
                "n_components": {"type": "integer", "description": "Number of PCs to return (default all)"},
                "standardize": {"type": "boolean", "default": True},
                "nodata": {"type": "number"},
            },
            "required": ["bands"],
        },
        handler=lambda args: calculate_pca_spectral_bands(
            args.get("bands") or {},
            int(args["n_components"]) if args.get("n_components") is not None else None,
            bool(args.get("standardize", True)),
            float(args["nodata"]) if args.get("nodata") is not None else None,
        ),
    )
    registry.register_tool(
        name="unsupervised_kmeans_raster",
        description=(
            "Unsupervised k-means++ multispectral raster classification returning class grid and spectral signatures"
        ),
        parameters={
            "type": "object",
            "properties": {
                "bands": band_schema,
                "n_clusters": {"type": "integer", "default": _DEFAULT_KMEANS_CLUSTERS},
                "max_iter": {"type": "integer", "default": _DEFAULT_MAX_ITER},
                "seed": {"type": "integer", "default": _DEFAULT_SEED},
                "nodata": {"type": "number"},
            },
            "required": ["bands"],
        },
        handler=lambda args: unsupervised_kmeans_raster(
            args.get("bands") or {},
            int(args.get("n_clusters", _DEFAULT_KMEANS_CLUSTERS)),
            int(args.get("max_iter", _DEFAULT_MAX_ITER)),
            int(args.get("seed", _DEFAULT_SEED)),
            float(args["nodata"]) if args.get("nodata") is not None else None,
        ),
    )
    registry.register_tool(
        name="analyze_ndvi_phenology_timeseries",
        description=(
            "Satellite vegetation phenology (SOS/POS/EOS/LOS/AUC) with Theil-Sen slope & Mann-Kendall trend test"
        ),
        parameters={
            "type": "object",
            "properties": {
                "dates": {"type": "array", "items": {"type": "string"}, "description": "ISO YYYY-MM-DD dates"},
                "values": {"type": "array", "items": {"type": "number"}, "description": "Index values (e.g. NDVI)"},
                "threshold_ratio": {"type": "number", "default": _DEFAULT_THRESHOLD_RATIO},
            },
            "required": ["dates", "values"],
        },
        handler=lambda args: analyze_ndvi_phenology_timeseries(
            args.get("dates") or [],
            args.get("values") or [],
            float(args.get("threshold_ratio", _DEFAULT_THRESHOLD_RATIO)),
        ),
    )
