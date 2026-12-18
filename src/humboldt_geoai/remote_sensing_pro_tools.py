"""Professional Remote Sensing, Texture, Morphology & Terrain Landform Toolbox (Offline).

Implements six zero-new-dependency (stdlib + NumPy + Shapely + PyProj) RS/raster tools:
- compute_glcm_texture_features: Haralick GLCM co-occurrence texture metrics (global and sliding-window).
- raster_otsu_and_adaptive_threshold: Otsu, 3-class Multi-Otsu, and local adaptive raster thresholding.
- raster_morphological_filter: Binary & grayscale erosion, dilation, opening, closing, gradient, top/black-hat.
- calculate_confusion_matrix_accuracy: Classification confusion matrix, Kappa, OA, PA/UA, and F1 metrics.
- calculate_raster_slope_position_landforms: Weiss (2001) multi-scale TPI & 10-class landform taxonomy.
- extract_raster_profile_transect: Continuous bilinear/nearest raster profile sampling along transects.

All outputs derive strictly from caller-supplied rasters, labels, and geometries. Nothing is fabricated.
"""

from __future__ import annotations

import functools
import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from pyproj import Geod
from shapely.geometry import LineString, MultiLineString, Point, mapping, shape

from humboldt_geoai.tool_common import (
    error_json as _error,
    features_of as _features_of,
    round_or_none as _round,
    to_float as _to_float,
    validate_grid as _validate_grid,
)
from humboldt_geoai.validation import is_valid_lat_lon, load_geojson_input

__all__ = [
    "compute_glcm_texture_features",
    "raster_otsu_and_adaptive_threshold",
    "raster_morphological_filter",
    "calculate_confusion_matrix_accuracy",
    "calculate_raster_slope_position_landforms",
    "extract_raster_profile_transect",
    "register_remote_sensing_pro_tools",
]

_EPS = 1e-12
_ROUND_DIGITS = 6
_COORD_DIGITS = 7
_HALF = 0.5
_SQ_M_PER_SQ_KM = 1_000_000.0
_METERS_PER_KM = 1000.0
_PERCENT_SCALE = 100.0
_MIN_GRID_3 = 3
_MIN_GLCM_LEVELS = 2
_MAX_GLCM_LEVELS = 64
_DEFAULT_GLCM_LEVELS = 16
_MIN_GLCM_DIST = 1
_MAX_GLCM_DIST = 8
_MAX_WINDOW = 31
_MIN_WINDOW = 3
_MAX_WINDOW_WORK = 4_000_000
_MIN_OTSU_BINS = 16
_MAX_OTSU_BINS = 512
_DEFAULT_OTSU_BINS = 256
_MAX_MULTI_OTSU_BINS = 64
_DEFAULT_ADAPTIVE_WINDOW = 5
_MIN_MORPH_RADIUS = 1
_MAX_MORPH_RADIUS = 10
_MAX_MORPH_ITERS = 10
_MIN_TPI_SMALL = 1
_MAX_TPI_SMALL = 8
_MIN_TPI_LARGE = 2
_MAX_TPI_LARGE = 20
_DEFAULT_SLOPE_THRESH = 5.0
_MIN_SAMPLES = 2
_MAX_SAMPLES = 1000
_DEFAULT_SAMPLES = 50
_ANGLE_OFFSETS = {
    0: (0, 1),
    45: (-1, 1),
    90: (-1, 0),
    135: (-1, -1),
}
_THRESH_METHODS = ("otsu", "multi_otsu", "adaptive_mean", "adaptive_gaussian")
_MORPH_OPS = ("erosion", "dilation", "opening", "closing", "gradient", "top_hat", "black_hat")
_MORPH_SHAPES = ("square", "circle")
_INTERP_MODES = ("bilinear", "nearest")
_LANDFORM_NAMES = {
    1: "Canyons / Deeply Incised Streams",
    2: "Midslope Drainages / Shallow Valleys",
    3: "Upland Drainages / Headwaters",
    4: "U-shaped Valleys",
    5: "Plains",
    6: "Open Slopes",
    7: "Upper Slopes / Mesas",
    8: "Local Ridges / Hills in Valleys",
    9: "Midslope Ridges / Small Hills in Plains",
    10: "Mountain Tops / High Ridges",
}
_CASTS = {"integer": int, "number": float, "boolean": bool, "string": str, "array": list}
_GEOD = Geod(ellps="WGS84")


def _load_grid_nan(grid: Any, nodata: Optional[float], min_dim: int = 2) -> np.ndarray:
    arr = _validate_grid(grid, min_dim=min_dim)
    if nodata is not None:
        nd = _to_float(nodata)
        if nd is None:
            raise ValueError("nodata must be a finite number.")
        arr = np.where(np.isclose(arr, nd, equal_nan=False), np.nan, arr)
    arr = np.where(np.isfinite(arr), arr, np.nan)
    if not np.any(np.isfinite(arr)):
        raise ValueError("Grid contains no valid finite values.")
    return arr


def _grid_to_json(arr: np.ndarray, digits: int = 6, as_int: bool = False) -> List[List[Optional[Union[int, float]]]]:
    out: List[List[Optional[Union[int, float]]]] = []
    for row in arr:
        r_out: List[Optional[Union[int, float]]] = []
        for val in row:
            fv = float(val)
            if not math.isfinite(fv):
                r_out.append(None)
            elif as_int:
                r_out.append(int(round(fv)))
            else:
                r_out.append(round(fv, digits))
        out.append(r_out)
    return out


# ---------------------------------------------------------------------------
# 1. compute_glcm_texture_features
# ---------------------------------------------------------------------------


def _quantize_grid(arr: np.ndarray, levels: int) -> Tuple[np.ndarray, float, float]:
    valid = np.isfinite(arr)
    vmin = float(np.min(arr[valid]))
    vmax = float(np.max(arr[valid]))
    q = np.full(arr.shape, -1, dtype=int)
    if vmax - vmin <= _EPS:
        q[valid] = 0
        return q, vmin, vmax
    scaled = np.floor((arr[valid] - vmin) / (vmax - vmin) * float(levels - 1) + _HALF * _EPS)
    q[valid] = np.clip(scaled.astype(int), 0, levels - 1)
    return q, vmin, vmax


def _glcm_metrics_from_pairs(q: np.ndarray, levels: int, dr: int, dc: int) -> Optional[Dict[str, float]]:
    rows, cols = q.shape
    r0 = max(0, -dr)
    r1 = min(rows, rows - dr)
    c0 = max(0, -dc)
    c1 = min(cols, cols - dc)
    if r1 <= r0 or c1 <= c0:
        return None
    a = q[r0:r1, c0:c1]
    b = q[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
    mask = (a >= 0) & (b >= 0)
    if not np.any(mask):
        return None
    va = a[mask]
    vb = b[mask]
    mat = np.zeros((levels, levels), dtype=float)
    np.add.at(mat, (va, vb), 1.0)
    np.add.at(mat, (vb, va), 1.0)
    total = float(mat.sum())
    if total <= _EPS:
        return None
    prob = mat / total

    idx = np.arange(levels, dtype=float)
    ii = idx[:, None]
    jj = idx[None, :]
    diff = ii - jj
    contrast = float(np.sum((diff * diff) * prob))
    dissimilarity = float(np.sum(np.abs(diff) * prob))
    homogeneity = float(np.sum(prob / (1.0 + diff * diff)))
    asm = float(np.sum(prob * prob))
    energy = math.sqrt(asm)
    nz = prob > 0.0
    entropy = float(-np.sum(prob[nz] * np.log(prob[nz])))

    mu = float(np.sum(ii * prob))
    var = float(np.sum(((ii - mu) ** 2) * prob))
    corr = float(np.sum((ii - mu) * (jj - mu) * prob) / var) if var > _EPS else 1.0
    return {
        "contrast": contrast,
        "dissimilarity": dissimilarity,
        "homogeneity": homogeneity,
        "asm": asm,
        "energy": energy,
        "entropy": entropy,
        "correlation": max(-1.0, min(1.0, corr)),
        "pair_count": float(va.size),
    }


def _sliding_window_glcm(
    q: np.ndarray, levels: int, offsets: Sequence[Tuple[int, int]], window_size: int
) -> Dict[str, List[List[Optional[float]]]]:
    rows, cols = q.shape
    half = window_size // 2
    contrast_g = np.full((rows, cols), np.nan)
    homog_g = np.full((rows, cols), np.nan)
    entropy_g = np.full((rows, cols), np.nan)
    for r in range(rows):
        r0, r1 = max(0, r - half), min(rows, r + half + 1)
        for c in range(cols):
            if q[r, c] < 0:
                continue
            c0, c1 = max(0, c - half), min(cols, c + half + 1)
            patch = q[r0:r1, c0:c1]
            vals = [_glcm_metrics_from_pairs(patch, levels, dr, dc) for dr, dc in offsets]
            valid_vals = [v for v in vals if v is not None]
            if valid_vals:
                contrast_g[r, c] = float(np.mean([v["contrast"] for v in valid_vals]))
                homog_g[r, c] = float(np.mean([v["homogeneity"] for v in valid_vals]))
                entropy_g[r, c] = float(np.mean([v["entropy"] for v in valid_vals]))
    return {
        "contrast_grid": _grid_to_json(contrast_g, _ROUND_DIGITS),
        "homogeneity_grid": _grid_to_json(homog_g, _ROUND_DIGITS),
        "entropy_grid": _grid_to_json(entropy_g, _ROUND_DIGITS),
    }


def compute_glcm_texture_features(
    grid: Any,
    levels: int = _DEFAULT_GLCM_LEVELS,
    distance: int = _MIN_GLCM_DIST,
    angles_deg: Optional[Sequence[int]] = None,
    window_size: Optional[int] = None,
    nodata: Optional[float] = None,
) -> str:
    """Compute Haralick GLCM texture features (contrast, homogeneity, ASM, energy, entropy, correlation)."""
    if isinstance(levels, bool) or not (_MIN_GLCM_LEVELS <= int(levels) <= _MAX_GLCM_LEVELS):
        return _error(f"levels must be an integer between {_MIN_GLCM_LEVELS} and {_MAX_GLCM_LEVELS}.")
    if isinstance(distance, bool) or not (_MIN_GLCM_DIST <= int(distance) <= _MAX_GLCM_DIST):
        return _error(f"distance must be an integer between {_MIN_GLCM_DIST} and {_MAX_GLCM_DIST}.")
    lvl = int(levels)
    dist = int(distance)

    raw_angles = list(angles_deg) if angles_deg is not None else [0, 45, 90, 135]
    if not raw_angles:
        return _error("angles_deg must contain at least one angle from [0, 45, 90, 135].")
    clean_angles: List[int] = []
    for ang in raw_angles:
        a_int = int(ang)
        if a_int not in _ANGLE_OFFSETS:
            return _error("angles_deg entries must be chosen from [0, 45, 90, 135].")
        if a_int not in clean_angles:
            clean_angles.append(a_int)

    win_val: Optional[int] = None
    if window_size is not None:
        if (
            isinstance(window_size, bool)
            or int(window_size) < _MIN_WINDOW
            or int(window_size) > _MAX_WINDOW
            or int(window_size) % 2 == 0
        ):
            return _error(f"window_size must be an odd integer between {_MIN_WINDOW} and {_MAX_WINDOW}.")
        win_val = int(window_size)

    try:
        arr = _load_grid_nan(grid, nodata, min_dim=2)
    except ValueError as exc:
        return _error(str(exc))

    if win_val is not None and arr.size * win_val * win_val > _MAX_WINDOW_WORK:
        return _error("Grid size and window_size exceed sliding-window GLCM work budget.")

    q, vmin, vmax = _quantize_grid(arr, lvl)
    per_angle: Dict[str, Dict[str, Any]] = {}
    offsets: List[Tuple[int, int]] = []
    for ang in clean_angles:
        dr0, dc0 = _ANGLE_OFFSETS[ang]
        dr, dc = dr0 * dist, dc0 * dist
        offsets.append((dr, dc))
        metrics = _glcm_metrics_from_pairs(q, lvl, dr, dc)
        if metrics is not None:
            per_angle[str(ang)] = {k: _round(v, _ROUND_DIGITS) for k, v in metrics.items()}

    if not per_angle:
        return _error("No valid co-occurring pixel pairs found for the specified distance and angles.")

    metric_names = ("contrast", "dissimilarity", "homogeneity", "asm", "energy", "entropy", "correlation")
    mean_metrics = {
        m: _round(float(np.mean([per_angle[a][m] for a in per_angle])), _ROUND_DIGITS)
        for m in metric_names
    }
    payload: Dict[str, Any] = {
        "operation": "compute_glcm_texture_features",
        "grid_shape": [int(arr.shape[0]), int(arr.shape[1])],
        "levels": lvl,
        "distance": dist,
        "angles_deg": clean_angles,
        "value_range": {"min": _round(vmin, _ROUND_DIGITS), "max": _round(vmax, _ROUND_DIGITS)},
        "isotropic_mean": mean_metrics,
        "per_angle": per_angle,
    }
    if win_val is not None:
        payload["window_size"] = win_val
        payload.update(_sliding_window_glcm(q, lvl, offsets, win_val))
    return json.dumps(payload, indent=2)


# ---------------------------------------------------------------------------
# 2. raster_otsu_and_adaptive_threshold
# ---------------------------------------------------------------------------


def _otsu_binary(valid_vals: np.ndarray, n_bins: int) -> Tuple[float, float]:
    vmin, vmax = float(np.min(valid_vals)), float(np.max(valid_vals))
    if vmax - vmin <= _EPS:
        return vmin, 0.0
    hist, edges = np.histogram(valid_vals, bins=n_bins, range=(vmin, vmax))
    centers = (edges[:-1] + edges[1:]) * _HALF
    probs = hist.astype(float) / float(valid_vals.size)
    omega = np.cumsum(probs)
    mu_cum = np.cumsum(probs * centers)
    mu_total = float(mu_cum[-1])
    var_total = float(np.sum(((centers - mu_total) ** 2) * probs))

    denom = omega[:-1] * (1.0 - omega[:-1])
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b2 = np.where(denom > _EPS, ((mu_total * omega[:-1] - mu_cum[:-1]) ** 2) / denom, -1.0)
    best_idx = int(np.argmax(sigma_b2))
    best_var = max(0.0, float(sigma_b2[best_idx]))
    eta = (best_var / var_total) if var_total > _EPS else 0.0
    return float(edges[best_idx + 1]), min(1.0, max(0.0, eta))


def _otsu_multi_3class(valid_vals: np.ndarray, n_bins: int) -> Tuple[List[float], float]:
    bins_eff = min(n_bins, _MAX_MULTI_OTSU_BINS)
    vmin, vmax = float(np.min(valid_vals)), float(np.max(valid_vals))
    if vmax - vmin <= _EPS:
        return [vmin, vmin], 0.0
    hist, edges = np.histogram(valid_vals, bins=bins_eff, range=(vmin, vmax))
    centers = (edges[:-1] + edges[1:]) * _HALF
    probs = hist.astype(float) / float(valid_vals.size)
    omega = np.cumsum(probs)
    mu_cum = np.cumsum(probs * centers)
    mu_total = float(mu_cum[-1])
    var_total = float(np.sum(((centers - mu_total) ** 2) * probs))

    best_var = -1.0
    best_i, best_j = 0, 1
    for i in range(bins_eff - 2):
        w0 = float(omega[i])
        if w0 <= _EPS:
            continue
        m0 = float(mu_cum[i]) / w0
        for j in range(i + 1, bins_eff - 1):
            w1 = float(omega[j] - omega[i])
            w2 = float(1.0 - omega[j])
            if w1 <= _EPS or w2 <= _EPS:
                continue
            m1 = float(mu_cum[j] - mu_cum[i]) / w1
            m2 = float(mu_total - mu_cum[j]) / w2
            var_b = w0 * (m0 - mu_total) ** 2 + w1 * (m1 - mu_total) ** 2 + w2 * (m2 - mu_total) ** 2
            if var_b > best_var:
                best_var = var_b
                best_i, best_j = i, j
    eta = (max(0.0, best_var) / var_total) if var_total > _EPS else 0.0
    return [float(edges[best_i + 1]), float(edges[best_j + 1])], min(1.0, max(0.0, eta))


def _local_weighted_mean(arr: np.ndarray, window_size: int, gaussian: bool) -> np.ndarray:
    rows, cols = arr.shape
    rad = window_size // 2
    padded = np.pad(arr, rad, constant_values=np.nan)
    sigma = max(0.5, window_size / 3.0)
    num = np.zeros_like(arr, dtype=float)
    den = np.zeros_like(arr, dtype=float)
    for dy in range(-rad, rad + 1):
        for dx in range(-rad, rad + 1):
            w = math.exp(-(dy * dy + dx * dx) / (2.0 * sigma * sigma)) if gaussian else 1.0
            layer = padded[rad + dy : rad + dy + rows, rad + dx : rad + dx + cols]
            valid = np.isfinite(layer)
            num += np.where(valid, layer * w, 0.0)
            den += np.where(valid, w, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > _EPS, num / den, np.nan)


def raster_otsu_and_adaptive_threshold(
    grid: Any,
    method: str = "otsu",
    n_bins: int = _DEFAULT_OTSU_BINS,
    window_size: int = _DEFAULT_ADAPTIVE_WINDOW,
    offset: float = 0.0,
    invert: bool = False,
    nodata: Optional[float] = None,
    cell_size_meters: Optional[float] = None,
) -> str:
    """Apply Otsu, 3-class Multi-Otsu, or local adaptive mean/Gaussian thresholding to a raster grid."""
    m = str(method or "otsu").strip().lower()
    if m not in _THRESH_METHODS:
        return _error(f"method must be one of {_THRESH_METHODS}.")
    if isinstance(n_bins, bool) or not (_MIN_OTSU_BINS <= int(n_bins) <= _MAX_OTSU_BINS):
        return _error(f"n_bins must be between {_MIN_OTSU_BINS} and {_MAX_OTSU_BINS}.")
    if (
        isinstance(window_size, bool)
        or not (_MIN_WINDOW <= int(window_size) <= _MAX_WINDOW)
        or int(window_size) % 2 == 0
    ):
        return _error(f"window_size must be an odd integer between {_MIN_WINDOW} and {_MAX_WINDOW}.")
    off_f = _to_float(offset)
    if off_f is None:
        return _error("offset must be a finite number.")
    cell_m: Optional[float] = None
    if cell_size_meters is not None:
        cell_m = _to_float(cell_size_meters)
        if cell_m is None or cell_m <= 0.0:
            return _error("cell_size_meters must be positive when provided.")

    try:
        arr = _load_grid_nan(grid, nodata, min_dim=2)
    except ValueError as exc:
        return _error(str(exc))

    valid = np.isfinite(arr)
    valid_vals = arr[valid]
    mask = np.full(arr.shape, np.nan)
    thresholds: List[float] = []
    eta: Optional[float] = None

    if m == "otsu":
        t_val, eta = _otsu_binary(valid_vals, int(n_bins))
        thresholds = [t_val]
        cond = (arr <= t_val) if invert else (arr >= t_val)
        mask[valid] = np.where(cond[valid], 1.0, 0.0)
    elif m == "multi_otsu":
        thresholds, eta = _otsu_multi_3class(valid_vals, int(n_bins))
        t1, t2 = thresholds
        cls = np.where(arr < t1, 0.0, np.where(arr < t2, 1.0, 2.0))
        if invert:
            cls = 2.0 - cls
        mask[valid] = cls[valid]
    else:
        local_mean = _local_weighted_mean(arr, int(window_size), gaussian=(m == "adaptive_gaussian"))
        thresh_surface = local_mean - off_f
        cond = (arr <= thresh_surface) if invert else (arr >= thresh_surface)
        mask[valid] = np.where(cond[valid], 1.0, 0.0)

    fg_count = int(np.sum(mask[valid] > 0.0))
    bg_count = int(np.sum(mask[valid] == 0.0))
    valid_count = int(valid_vals.size)
    payload: Dict[str, Any] = {
        "operation": "raster_otsu_and_adaptive_threshold",
        "method": m,
        "grid_shape": [int(arr.shape[0]), int(arr.shape[1])],
        "invert": bool(invert),
        "valid_cells": valid_count,
        "foreground_count": fg_count,
        "background_count": bg_count,
        "foreground_fraction": _round(fg_count / max(1, valid_count), _ROUND_DIGITS),
        "mask_grid": _grid_to_json(mask, as_int=True),
    }
    if thresholds:
        payload["thresholds"] = [_round(t, _ROUND_DIGITS) for t in thresholds]
        if len(thresholds) == 1:
            payload["threshold"] = payload["thresholds"][0]
    if eta is not None:
        payload["separability_eta"] = _round(eta, _ROUND_DIGITS)
    if cell_m is not None:
        payload["foreground_area_km2"] = _round(fg_count * cell_m * cell_m / _SQ_M_PER_SQ_KM, _ROUND_DIGITS)
        payload["background_area_km2"] = _round(bg_count * cell_m * cell_m / _SQ_M_PER_SQ_KM, _ROUND_DIGITS)
    return json.dumps(payload, indent=2)


# ---------------------------------------------------------------------------
# 3. raster_morphological_filter
# ---------------------------------------------------------------------------


def _structuring_offsets(radius: int, shape_kind: str) -> List[Tuple[int, int]]:
    offsets: List[Tuple[int, int]] = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if shape_kind == "square" or dy * dy + dx * dx <= radius * radius:
                offsets.append((dy, dx))
    return offsets


def _morph_step(arr: np.ndarray, offsets: Sequence[Tuple[int, int]], radius: int, mode: str) -> np.ndarray:
    rows, cols = arr.shape
    padded = np.pad(arr, radius, constant_values=np.nan)
    acc = np.full(arr.shape, np.nan)
    fn = np.fmin if mode == "erode" else np.fmax
    for dy, dx in offsets:
        layer = padded[radius + dy : radius + dy + rows, radius + dx : radius + dx + cols]
        acc = fn(acc, layer)
    return np.where(np.isfinite(arr), acc, np.nan)


def _apply_morph_n(
    arr: np.ndarray, offsets: Sequence[Tuple[int, int]], radius: int, mode: str, iterations: int
) -> np.ndarray:
    cur = arr.copy()
    for _ in range(iterations):
        cur = _morph_step(cur, offsets, radius, mode)
    return cur


def raster_morphological_filter(
    grid: Any,
    operation: str = "opening",
    radius_cells: int = _MIN_MORPH_RADIUS,
    shape: str = "square",
    iterations: int = 1,
    nodata: Optional[float] = None,
) -> str:
    """Apply binary or grayscale morphological filtering (erosion, dilation, opening, closing, gradient, hats)."""
    op = str(operation or "opening").strip().lower()
    if op not in _MORPH_OPS:
        return _error(f"operation must be one of {_MORPH_OPS}.")
    sh = str(shape or "square").strip().lower()
    if sh not in _MORPH_SHAPES:
        return _error(f"shape must be one of {_MORPH_SHAPES}.")
    if isinstance(radius_cells, bool) or not (_MIN_MORPH_RADIUS <= int(radius_cells) <= _MAX_MORPH_RADIUS):
        return _error(f"radius_cells must be between {_MIN_MORPH_RADIUS} and {_MAX_MORPH_RADIUS}.")
    if isinstance(iterations, bool) or not (1 <= int(iterations) <= _MAX_MORPH_ITERS):
        return _error(f"iterations must be between 1 and {_MAX_MORPH_ITERS}.")

    rad = int(radius_cells)
    iters = int(iterations)
    try:
        arr = _load_grid_nan(grid, nodata, min_dim=2)
    except ValueError as exc:
        return _error(str(exc))

    offsets = _structuring_offsets(rad, sh)
    if op == "erosion":
        out = _apply_morph_n(arr, offsets, rad, "erode", iters)
    elif op == "dilation":
        out = _apply_morph_n(arr, offsets, rad, "dilate", iters)
    elif op == "opening":
        out = _apply_morph_n(_apply_morph_n(arr, offsets, rad, "erode", iters), offsets, rad, "dilate", iters)
    elif op == "closing":
        out = _apply_morph_n(_apply_morph_n(arr, offsets, rad, "dilate", iters), offsets, rad, "erode", iters)
    elif op == "gradient":
        out = _apply_morph_n(arr, offsets, rad, "dilate", iters) - _apply_morph_n(arr, offsets, rad, "erode", iters)
    elif op == "top_hat":
        opened = _apply_morph_n(_apply_morph_n(arr, offsets, rad, "erode", iters), offsets, rad, "dilate", iters)
        out = arr - opened
    else:
        closed = _apply_morph_n(_apply_morph_n(arr, offsets, rad, "dilate", iters), offsets, rad, "erode", iters)
        out = closed - arr

    valid = np.isfinite(arr) & np.isfinite(out)
    changed = int(np.sum(~np.isclose(arr[valid], out[valid])))
    finite_out = out[valid]
    return json.dumps(
        {
            "operation": "raster_morphological_filter",
            "morph_operation": op,
            "shape": sh,
            "radius_cells": rad,
            "iterations": iters,
            "grid_shape": [int(arr.shape[0]), int(arr.shape[1])],
            "changed_cells": changed,
            "stats": {
                "min": _round(float(np.min(finite_out)), _ROUND_DIGITS),
                "max": _round(float(np.max(finite_out)), _ROUND_DIGITS),
                "mean": _round(float(np.mean(finite_out)), _ROUND_DIGITS),
            },
            "filtered_grid": _grid_to_json(out, _ROUND_DIGITS),
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# 4. calculate_confusion_matrix_accuracy
# ---------------------------------------------------------------------------


def _flatten_pair_inputs(
    reference: Any,
    predicted: Any,
    geojson: Any,
    reference_field: Optional[str],
    predicted_field: Optional[str],
    nodata: Optional[Any],
) -> Tuple[List[str], List[str]]:
    if geojson is not None:
        if not reference_field or not predicted_field:
            raise ValueError("reference_field and predicted_field are required when geojson is provided.")
        parsed = load_geojson_input(geojson)
        ref_vals: List[str] = []
        pred_vals: List[str] = []
        for feat in _features_of(parsed):
            props = feat.get("properties") or {}
            rv, pv = props.get(reference_field), props.get(predicted_field)
            if rv is None or pv is None:
                continue
            ref_vals.append(str(rv))
            pred_vals.append(str(pv))
        if not ref_vals:
            raise ValueError("No features contained non-null reference_field and predicted_field values.")
        return ref_vals, pred_vals

    if reference is None or predicted is None:
        raise ValueError("Provide either (reference and predicted) or (geojson, reference_field, predicted_field).")
    r_arr = np.asarray(reference, dtype=object)
    p_arr = np.asarray(predicted, dtype=object)
    if r_arr.shape != p_arr.shape or r_arr.size == 0:
        raise ValueError("reference and predicted must have identical non-empty shapes.")
    r_flat = r_arr.ravel().tolist()
    p_flat = p_arr.ravel().tolist()
    nd_str = str(nodata) if nodata is not None else None
    ref_out: List[str] = []
    pred_out: List[str] = []
    for rv, pv in zip(r_flat, p_flat):
        if rv is None or pv is None:
            continue
        if isinstance(rv, float) and not math.isfinite(rv):
            continue
        if isinstance(pv, float) and not math.isfinite(pv):
            continue
        rs, ps = str(rv), str(pv)
        if nd_str is not None and (rs == nd_str or ps == nd_str):
            continue
        ref_out.append(rs)
        pred_out.append(ps)
    if not ref_out:
        raise ValueError("No valid sample pairs remained after excluding null/nodata values.")
    return ref_out, pred_out


def calculate_confusion_matrix_accuracy(
    reference: Optional[Any] = None,
    predicted: Optional[Any] = None,
    geojson: Optional[Any] = None,
    reference_field: Optional[str] = None,
    predicted_field: Optional[str] = None,
    labels: Optional[Sequence[Any]] = None,
    nodata: Optional[Any] = None,
) -> str:
    """Compute remote sensing classification confusion matrix, Overall Accuracy, Cohen's Kappa, PA/UA, and F1."""
    try:
        ref_vals, pred_vals = _flatten_pair_inputs(
            reference, predicted, geojson, reference_field, predicted_field, nodata
        )
    except ValueError as exc:
        return _error(str(exc))

    if labels:
        label_list = [str(x) for x in labels]
    else:
        seen = sorted(set(ref_vals) | set(pred_vals))
        label_list = seen
    label_idx = {lbl: idx for idx, lbl in enumerate(label_list)}
    n_cls = len(label_list)
    matrix = np.zeros((n_cls, n_cls), dtype=int)
    for rv, pv in zip(ref_vals, pred_vals):
        if rv in label_idx and pv in label_idx:
            matrix[label_idx[rv], label_idx[pv]] += 1

    total = int(matrix.sum())
    if total == 0:
        return _error("No samples matched the supplied class labels.")

    tp_diag = np.diag(matrix).astype(float)
    row_sums = matrix.sum(axis=1).astype(float)
    col_sums = matrix.sum(axis=0).astype(float)
    oa = float(tp_diag.sum()) / float(total)
    pe = float(np.sum(row_sums * col_sums)) / float(total * total)
    kappa = ((oa - pe) / (1.0 - pe)) if abs(1.0 - pe) > _EPS else 1.0

    per_class: Dict[str, Dict[str, Any]] = {}
    f1_scores: List[float] = []
    weighted_f1_num = 0.0
    for i, lbl in enumerate(label_list):
        tp = float(tp_diag[i])
        sup_ref = float(row_sums[i])
        sup_pred = float(col_sums[i])
        pa = (tp / sup_ref) if sup_ref > 0.0 else None
        ua = (tp / sup_pred) if sup_pred > 0.0 else None
        f1 = (2.0 * pa * ua / (pa + ua)) if (pa is not None and ua is not None and (pa + ua) > 0.0) else 0.0
        if sup_ref > 0.0 or sup_pred > 0.0:
            f1_scores.append(f1)
            weighted_f1_num += f1 * sup_ref
        per_class[lbl] = {
            "support_reference": int(sup_ref),
            "support_predicted": int(sup_pred),
            "true_positives": int(tp),
            "producers_accuracy": _round(pa, _ROUND_DIGITS) if pa is not None else None,
            "users_accuracy": _round(ua, _ROUND_DIGITS) if ua is not None else None,
            "omission_error": _round(1.0 - pa, _ROUND_DIGITS) if pa is not None else None,
            "commission_error": _round(1.0 - ua, _ROUND_DIGITS) if ua is not None else None,
            "f1_score": _round(f1, _ROUND_DIGITS),
        }

    return json.dumps(
        {
            "operation": "calculate_confusion_matrix_accuracy",
            "sample_count": total,
            "labels": label_list,
            "confusion_matrix": matrix.tolist(),
            "overall_accuracy": _round(oa, _ROUND_DIGITS),
            "cohens_kappa": _round(kappa, _ROUND_DIGITS),
            "macro_f1": _round(float(np.mean(f1_scores)) if f1_scores else 0.0, _ROUND_DIGITS),
            "weighted_f1": _round(weighted_f1_num / float(total), _ROUND_DIGITS),
            "per_class": per_class,
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# 5. calculate_raster_slope_position_landforms
# ---------------------------------------------------------------------------


def _circular_tpi(arr: np.ndarray, radius: int) -> np.ndarray:
    rows, cols = arr.shape
    padded = np.pad(arr, radius, constant_values=np.nan)
    num = np.zeros_like(arr, dtype=float)
    den = np.zeros_like(arr, dtype=float)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if (dy == 0 and dx == 0) or (dy * dy + dx * dx > radius * radius):
                continue
            layer = padded[radius + dy : radius + dy + rows, radius + dx : radius + dx + cols]
            valid = np.isfinite(layer)
            num += np.where(valid, layer, 0.0)
            den += np.where(valid, 1.0, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        nbr_mean = np.where(den > 0.0, num / den, arr)
    return np.where(np.isfinite(arr), arr - nbr_mean, np.nan)


def _standardize_surface(tpi: np.ndarray) -> np.ndarray:
    valid = np.isfinite(tpi)
    vals = tpi[valid]
    mean = float(np.mean(vals))
    std = float(np.std(vals))
    if std <= _EPS:
        return np.where(valid, 0.0, np.nan)
    return np.where(valid, (tpi - mean) / std, np.nan)


def _full_grid_slope_deg(arr: np.ndarray, cell_m: float) -> np.ndarray:
    filled = arr.copy()
    valid = np.isfinite(filled)
    if not np.all(valid):
        filled[~valid] = float(np.mean(filled[valid]))
    p = np.pad(filled, 1, mode="edge")
    a, b, c = p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:]
    d, f = p[1:-1, :-2], p[1:-1, 2:]
    g, h, i = p[2:, :-2], p[2:, 1:-1], p[2:, 2:]
    dz_dx = ((c + 2.0 * f + i) - (a + 2.0 * d + g)) / (8.0 * cell_m)
    dz_dy = ((g + 2.0 * h + i) - (a + 2.0 * b + c)) / (8.0 * cell_m)
    slope = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))
    return np.where(valid, slope, np.nan)


def _classify_weiss_landforms(
    z_small: np.ndarray, z_large: np.ndarray, slope_deg: np.ndarray, slope_thresh: float
) -> np.ndarray:
    out = np.full(z_small.shape, np.nan)
    valid = np.isfinite(z_small) & np.isfinite(z_large) & np.isfinite(slope_deg)
    zs, zl, sl = z_small[valid], z_large[valid], slope_deg[valid]
    cls = np.full(zs.shape, 6.0)
    low_s, high_s = zs <= -1.0, zs >= 1.0
    mid_s = (~low_s) & (~high_s)
    low_l, high_l = zl <= -1.0, zl >= 1.0
    mid_l = (~low_l) & (~high_l)

    cls[low_s & low_l] = 1.0
    cls[low_s & mid_l] = 2.0
    cls[low_s & high_l] = 3.0
    cls[mid_s & low_l] = 4.0
    cls[mid_s & mid_l & (sl <= slope_thresh)] = 5.0
    cls[mid_s & mid_l & (sl > slope_thresh)] = 6.0
    cls[mid_s & high_l] = 7.0
    cls[high_s & low_l] = 8.0
    cls[high_s & mid_l] = 9.0
    cls[high_s & high_l] = 10.0
    out[valid] = cls
    return out


def calculate_raster_slope_position_landforms(
    elevation_grid: Any,
    cell_size_meters: float = 30.0,
    small_radius_cells: int = _MIN_TPI_SMALL,
    large_radius_cells: int = 3,
    slope_threshold_deg: float = _DEFAULT_SLOPE_THRESH,
    nodata: Optional[float] = None,
) -> str:
    """Compute Weiss (2001) multi-scale TPI and 10-class landform classification from a DEM grid."""
    cell_m = _to_float(cell_size_meters)
    slope_th = _to_float(slope_threshold_deg)
    if cell_m is None or cell_m <= 0.0:
        return _error("cell_size_meters must be positive.")
    if slope_th is None or slope_th <= 0.0:
        return _error("slope_threshold_deg must be positive.")
    if isinstance(small_radius_cells, bool) or not (_MIN_TPI_SMALL <= int(small_radius_cells) <= _MAX_TPI_SMALL):
        return _error(f"small_radius_cells must be between {_MIN_TPI_SMALL} and {_MAX_TPI_SMALL}.")
    if isinstance(large_radius_cells, bool) or not (_MIN_TPI_LARGE <= int(large_radius_cells) <= _MAX_TPI_LARGE):
        return _error(f"large_radius_cells must be between {_MIN_TPI_LARGE} and {_MAX_TPI_LARGE}.")
    r_small = int(small_radius_cells)
    r_large = int(large_radius_cells)
    if r_large <= r_small:
        return _error("large_radius_cells must be strictly greater than small_radius_cells.")

    try:
        arr = _load_grid_nan(elevation_grid, nodata, min_dim=_MIN_GRID_3)
    except ValueError as exc:
        return _error(str(exc))

    tpi_small = _circular_tpi(arr, r_small)
    tpi_large = _circular_tpi(arr, r_large)
    z_small = _standardize_surface(tpi_small)
    z_large = _standardize_surface(tpi_large)
    slope_deg = _full_grid_slope_deg(arr, cell_m)
    landforms = _classify_weiss_landforms(z_small, z_large, slope_deg, slope_th)

    valid_lf = landforms[np.isfinite(landforms)].astype(int)
    n_valid = int(valid_lf.size)
    counts: Dict[str, int] = {}
    percentages: Dict[str, float] = {}
    areas_km2: Dict[str, float] = {}
    for code, name in _LANDFORM_NAMES.items():
        cnt = int(np.sum(valid_lf == code))
        if cnt > 0:
            counts[name] = cnt
            percentages[name] = round(cnt / max(1, n_valid) * _PERCENT_SCALE, 3)
            areas_km2[name] = round(cnt * cell_m * cell_m / _SQ_M_PER_SQ_KM, _ROUND_DIGITS)

    return json.dumps(
        {
            "operation": "calculate_raster_slope_position_landforms",
            "taxonomy": "Weiss (2001) 10-Class Dual-Scale TPI Landforms",
            "grid_shape": [int(arr.shape[0]), int(arr.shape[1])],
            "cell_size_meters": cell_m,
            "small_radius_cells": r_small,
            "large_radius_cells": r_large,
            "slope_threshold_deg": slope_th,
            "valid_cells": n_valid,
            "landform_counts": counts,
            "landform_percentages": percentages,
            "landform_area_km2": areas_km2,
            "tpi_small_stats": {
                "min": _round(float(np.nanmin(tpi_small)), 3),
                "max": _round(float(np.nanmax(tpi_small)), 3),
                "std": _round(float(np.nanstd(tpi_small)), 3),
            },
            "tpi_large_stats": {
                "min": _round(float(np.nanmin(tpi_large)), 3),
                "max": _round(float(np.nanmax(tpi_large)), 3),
                "std": _round(float(np.nanstd(tpi_large)), 3),
            },
            "landform_grid": _grid_to_json(landforms, as_int=True),
            "tpi_small_grid": _grid_to_json(tpi_small, 3),
            "tpi_large_grid": _grid_to_json(tpi_large, 3),
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# 6. extract_raster_profile_transect
# ---------------------------------------------------------------------------


def _sample_grid_value(arr: np.ndarray, row_f: float, col_f: float, mode: str) -> Optional[float]:
    rows, cols = arr.shape
    if row_f < -_HALF or row_f > rows - _HALF or col_f < -_HALF or col_f > cols - _HALF:
        return None
    if mode == "nearest":
        rr = max(0, min(rows - 1, int(round(row_f))))
        cc = max(0, min(cols - 1, int(round(col_f))))
        val = float(arr[rr, cc])
        return val if math.isfinite(val) else None

    r_clamped = max(0.0, min(float(rows - 1), row_f))
    c_clamped = max(0.0, min(float(cols - 1), col_f))
    r0 = int(math.floor(r_clamped))
    c0 = int(math.floor(c_clamped))
    r1 = min(rows - 1, r0 + 1)
    c1 = min(cols - 1, c0 + 1)
    dr = r_clamped - r0
    dc = c_clamped - c0
    corners = [
        (arr[r0, c0], (1.0 - dr) * (1.0 - dc)),
        (arr[r0, c1], (1.0 - dr) * dc),
        (arr[r1, c0], dr * (1.0 - dc)),
        (arr[r1, c1], dr * dc),
    ]
    w_sum = 0.0
    v_sum = 0.0
    for val, w in corners:
        fv = float(val)
        if math.isfinite(fv) and w > 0.0:
            v_sum += fv * w
            w_sum += w
    return (v_sum / w_sum) if w_sum > _EPS else None


def _extract_transect_line_coords(
    transect_geojson: Any, waypoints: Optional[Sequence[Sequence[float]]]
) -> List[Tuple[float, float]]:
    if transect_geojson is not None:
        parsed = load_geojson_input(transect_geojson)
        for feat in _features_of(parsed):
            raw_geom = feat.get("geometry")
            if not isinstance(raw_geom, dict):
                continue
            geom = shape(raw_geom)
            if isinstance(geom, LineString) and len(geom.coords) >= _MIN_SAMPLES:
                return [(float(c[0]), float(c[1])) for c in geom.coords]
            if isinstance(geom, MultiLineString) and bool(geom.geoms):
                first = geom.geoms[0]
                if len(first.coords) >= _MIN_SAMPLES:
                    return [(float(c[0]), float(c[1])) for c in first.coords]
        raise ValueError("transect_geojson must contain a LineString with at least 2 coordinates.")
    if waypoints is not None:
        if len(waypoints) < _MIN_SAMPLES:
            raise ValueError("waypoints must contain at least 2 [lon, lat] coordinates.")
        coords = [(float(pt[0]), float(pt[1])) for pt in waypoints]
        for lon, lat in coords:
            if not is_valid_lat_lon(lat, lon):
                raise ValueError(f"Waypoint ({lon}, {lat}) is out of WGS84 bounds.")
        return coords
    raise ValueError("Provide transect_geojson, waypoints, or grid_points.")


def _profile_summary_stats(samples: List[Dict[str, Any]], total_dist_m: float) -> Dict[str, Any]:
    vals = [s["value"] for s in samples if s["value"] is not None]
    gain = 0.0
    loss = 0.0
    prev_val: Optional[float] = None
    for s in samples:
        v = s["value"]
        if v is None:
            continue
        if prev_val is not None:
            diff = v - prev_val
            if diff > 0.0:
                gain += diff
            else:
                loss += -diff
        prev_val = v
    return {
        "sample_count": len(samples),
        "valid_sample_count": len(vals),
        "total_distance_m": _round(total_dist_m, 2),
        "total_distance_km": _round(total_dist_m / _METERS_PER_KM, _ROUND_DIGITS),
        "min_value": _round(min(vals), _ROUND_DIGITS) if vals else None,
        "max_value": _round(max(vals), _ROUND_DIGITS) if vals else None,
        "mean_value": _round(float(np.mean(vals)), _ROUND_DIGITS) if vals else None,
        "total_gain": _round(gain, _ROUND_DIGITS),
        "total_loss": _round(loss, _ROUND_DIGITS),
        "net_change": _round(vals[-1] - vals[0], _ROUND_DIGITS) if len(vals) >= _MIN_SAMPLES else None,
    }


def extract_raster_profile_transect(
    raster_grid: Any,
    transect_geojson: Optional[Any] = None,
    waypoints: Optional[Sequence[Sequence[float]]] = None,
    grid_points: Optional[Sequence[Sequence[float]]] = None,
    origin_lon: Optional[float] = None,
    origin_lat: Optional[float] = None,
    cell_size_deg: Optional[float] = None,
    **options: Any,
) -> str:
    """Sample a 2D raster grid along a LineString/@layer, WGS84 waypoints, or [row, col] grid transect."""
    allowed_opts = {"cell_size_meters", "num_samples", "interpolation", "nodata"}
    unknown = set(options) - allowed_opts
    if unknown:
        raise TypeError(f"Unexpected keyword argument(s): {', '.join(sorted(unknown))}")
    cell_size_meters = options.get("cell_size_meters", 1.0)
    num_samples = options.get("num_samples", _DEFAULT_SAMPLES)
    interpolation = options.get("interpolation", "bilinear")
    nodata = options.get("nodata")

    interp = str(interpolation or "bilinear").strip().lower()
    if interp not in _INTERP_MODES:
        return _error(f"interpolation must be one of {_INTERP_MODES}.")
    if isinstance(num_samples, bool) or not (_MIN_SAMPLES <= int(num_samples) <= _MAX_SAMPLES):
        return _error(f"num_samples must be between {_MIN_SAMPLES} and {_MAX_SAMPLES}.")
    n_samp = int(num_samples)

    try:
        arr = _load_grid_nan(raster_grid, nodata, min_dim=2)
    except ValueError as exc:
        return _error(str(exc))

    if grid_points is not None:
        cell_m = _to_float(cell_size_meters)
        if cell_m is None or cell_m <= 0.0:
            return _error("cell_size_meters must be positive.")
        if len(grid_points) < _MIN_SAMPLES:
            return _error("grid_points must contain at least 2 [row, col] coordinates.")
        line_rc = LineString([(float(pt[1]), float(pt[0])) for pt in grid_points])
        total_units = float(line_rc.length)
        total_dist_m = total_units * cell_m
        samples: List[Dict[str, Any]] = []
        for i in range(n_samp):
            frac = i / float(n_samp - 1)
            pt = line_rc.interpolate(frac, normalized=True)
            col_f, row_f = float(pt.x), float(pt.y)
            val = _sample_grid_value(arr, row_f, col_f, interp)
            samples.append(
                {
                    "sample_index": i,
                    "row": _round(row_f, 3),
                    "col": _round(col_f, 3),
                    "distance_m": _round(frac * total_dist_m, 3),
                    "value": _round(val, _ROUND_DIGITS) if val is not None else None,
                }
            )
        summary = _profile_summary_stats(samples, total_dist_m)
        summary.update({"operation": "extract_raster_profile_transect", "mode": "grid_points", "interpolation": interp})
        return json.dumps({"profile_summary": summary, "samples": samples}, indent=2)

    olon = _to_float(origin_lon)
    olat = _to_float(origin_lat)
    cdeg = _to_float(cell_size_deg)
    if olon is None or olat is None or cdeg is None or cdeg <= 0.0 or not is_valid_lat_lon(olat, olon):
        return _error("Valid origin_lon, origin_lat, and positive cell_size_deg are required for geographic transects.")

    try:
        coords = _extract_transect_line_coords(transect_geojson, waypoints)
    except ValueError as exc:
        return _error(str(exc))

    line = LineString(coords)
    total_dist_m = abs(float(_GEOD.geometry_length(line)))
    samples_geo: List[Dict[str, Any]] = []
    features: List[Dict[str, Any]] = [
        {
            "type": "Feature",
            "geometry": mapping(line),
            "properties": {
                "role": "transect_line",
                "total_distance_km": _round(total_dist_m / _METERS_PER_KM, _ROUND_DIGITS),
            },
        }
    ]
    prev_dist_m = 0.0
    prev_val: Optional[float] = None
    prev_lon, prev_lat = coords[0]
    cum_dist_m = 0.0

    for i in range(n_samp):
        frac = i / float(n_samp - 1)
        pt = line.interpolate(frac, normalized=True)
        lon, lat = float(pt.x), float(pt.y)
        if i > 0:
            _, _, step_m = _GEOD.inv(prev_lon, prev_lat, lon, lat)
            cum_dist_m += abs(float(step_m))
        prev_lon, prev_lat = lon, lat
        row_f = (olat - lat) / cdeg - _HALF
        col_f = (lon - olon) / cdeg - _HALF
        val = _sample_grid_value(arr, row_f, col_f, interp)
        grade_pct: Optional[float] = None
        if val is not None and prev_val is not None and (cum_dist_m - prev_dist_m) > _EPS:
            grade_pct = _round((val - prev_val) / (cum_dist_m - prev_dist_m) * _PERCENT_SCALE, 3)
        if val is not None:
            prev_val = val
            prev_dist_m = cum_dist_m

        rec = {
            "role": "transect_sample",
            "sample_index": i,
            "distance_m": _round(cum_dist_m, 2),
            "distance_km": _round(cum_dist_m / _METERS_PER_KM, _ROUND_DIGITS),
            "row": _round(row_f, 3),
            "col": _round(col_f, 3),
            "value": _round(val, _ROUND_DIGITS) if val is not None else None,
            "grade_pct": grade_pct,
        }
        samples_geo.append(rec)
        features.append(
            {
                "type": "Feature",
                "geometry": mapping(Point(round(lon, _COORD_DIGITS), round(lat, _COORD_DIGITS))),
                "properties": rec,
            }
        )

    summary = _profile_summary_stats(samples_geo, cum_dist_m)
    summary.update({"operation": "extract_raster_profile_transect", "mode": "geographic", "interpolation": interp})
    return json.dumps(
        {"type": "FeatureCollection", "features": features, "properties": summary},
        indent=2,
    )


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


def _prop(kind: str, description: str) -> Dict[str, Any]:
    return {"type": kind, "description": description}


_GRID_SCHEMA = {
    "type": "array",
    "items": {"type": "array", "items": {"type": ["number", "null"]}},
    "description": "2D numeric raster grid.",
}
_GJ = _prop("string", "GeoJSON FeatureCollection/Feature, file path, or @layer handle.")


def _dispatch(func: Any, properties: Dict[str, Any], required: List[str], args: Dict[str, Any]) -> str:
    missing = [name for name in required if args.get(name) is None]
    if missing:
        return _error(f"Missing required argument(s): {', '.join(missing)}.")
    try:
        kwargs: Dict[str, Any] = {}
        for key, val in args.items():
            if key not in properties or val is None:
                continue
            ptype = properties[key].get("type")
            if ptype == "array" and isinstance(val, str):
                kwargs[key] = json.loads(val)
            elif ptype in _CASTS:
                kwargs[key] = _CASTS[ptype](val)
            else:
                kwargs[key] = val
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        return _error(f"Invalid argument value: {exc}")
    return func(**kwargs)


def _tool_specs() -> List[Tuple[str, Any, str, Dict[str, Any], List[str]]]:
    return [
        (
            "compute_glcm_texture_features",
            compute_glcm_texture_features,
            "Compute Haralick GLCM texture features (contrast, homogeneity, ASM, energy, entropy, correlation).",
            {
                "grid": _GRID_SCHEMA,
                "levels": _prop("integer", "Quantization gray levels (2-64, default 16)."),
                "distance": _prop("integer", "Pixel offset distance (1-8, default 1)."),
                "angles_deg": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Co-occurrence angles from [0, 45, 90, 135].",
                },
                "window_size": _prop(
                    "integer",
                    "Optional odd sliding-window size (3-31) to return local texture grids.",
                ),
                "nodata": _prop("number", "Optional nodata sentinel value."),
            },
            ["grid"],
        ),
        (
            "raster_otsu_and_adaptive_threshold",
            raster_otsu_and_adaptive_threshold,
            "Segment a raster grid using Otsu, 3-class Multi-Otsu, or local adaptive mean/Gaussian thresholding.",
            {
                "grid": _GRID_SCHEMA,
                "method": {"type": "string", "enum": list(_THRESH_METHODS), "default": "otsu"},
                "n_bins": _prop("integer", "Histogram bin count for Otsu methods (16-512, default 256)."),
                "window_size": _prop("integer", "Odd window size for adaptive thresholding (3-31, default 5)."),
                "offset": _prop("number", "Constant subtracted from local mean in adaptive thresholding (default 0)."),
                "invert": _prop("boolean", "Invert mask foreground condition (<= threshold instead of >=)."),
                "nodata": _prop("number", "Optional nodata sentinel value."),
                "cell_size_meters": _prop("number", "Optional cell size in meters to report class areas."),
            },
            ["grid"],
        ),
        (
            "raster_morphological_filter",
            raster_morphological_filter,
            "Apply binary or grayscale morphological filtering (erosion, dilation, opening, closing, gradient, hats).",
            {
                "grid": _GRID_SCHEMA,
                "operation": {"type": "string", "enum": list(_MORPH_OPS), "default": "opening"},
                "radius_cells": _prop("integer", "Structuring element radius in cells (1-10, default 1)."),
                "shape": {"type": "string", "enum": list(_MORPH_SHAPES), "default": "square"},
                "iterations": _prop("integer", "Number of morphological passes (1-10, default 1)."),
                "nodata": _prop("number", "Optional nodata sentinel value."),
            },
            ["grid"],
        ),
        (
            "calculate_confusion_matrix_accuracy",
            calculate_confusion_matrix_accuracy,
            "Compute confusion matrix, Overall Accuracy, Cohen's Kappa, Producer's/User's Accuracy, and F1.",
            {
                "reference": {"type": "array", "description": "1D list or 2D grid of ground-truth class labels."},
                "predicted": {"type": "array", "description": "1D list or 2D grid of predicted class labels."},
                "geojson": _GJ,
                "reference_field": _prop("string", "Property name for ground-truth class on GeoJSON features."),
                "predicted_field": _prop("string", "Property name for predicted class on GeoJSON features."),
                "labels": {"type": "array", "description": "Optional explicit ordered list of class labels."},
                "nodata": _prop("string", "Optional nodata sentinel to exclude."),
            },
            [],
        ),
        (
            "calculate_raster_slope_position_landforms",
            calculate_raster_slope_position_landforms,
            "Classify terrain into Weiss (2001) 10-class landforms using dual-scale TPI and Horn slope.",
            {
                "elevation_grid": _GRID_SCHEMA,
                "cell_size_meters": _prop("number", "DEM cell resolution in meters (default 30)."),
                "small_radius_cells": _prop("integer", "Inner neighborhood radius in cells (1-8, default 1)."),
                "large_radius_cells": _prop("integer", "Outer neighborhood radius in cells (2-20, default 3)."),
                "slope_threshold_deg": _prop(
                    "number",
                    "Slope threshold separating Plains from Open Slopes (default 5 deg).",
                ),
                "nodata": _prop("number", "Optional nodata sentinel value."),
            },
            ["elevation_grid"],
        ),
        (
            "extract_raster_profile_transect",
            extract_raster_profile_transect,
            "Sample a 2D raster grid along a LineString/@layer, WGS84 waypoints, or [row, col] transect.",
            {
                "raster_grid": _GRID_SCHEMA,
                "transect_geojson": _GJ,
                "waypoints": {"type": "array", "description": "List of [lon, lat] waypoints defining the transect."},
                "grid_points": {
                    "type": "array",
                    "description": "List of [row, col] grid coordinates for non-georeferenced transects.",
                },
                "origin_lon": _prop("number", "Top-left raster origin longitude (WGS84)."),
                "origin_lat": _prop("number", "Top-left raster origin latitude (WGS84)."),
                "cell_size_deg": _prop("number", "Grid cell size in decimal degrees."),
                "cell_size_meters": _prop("number", "Grid cell size in meters for grid_points mode (default 1)."),
                "num_samples": _prop("integer", "Number of transect samples (2-1000, default 50)."),
                "interpolation": {"type": "string", "enum": list(_INTERP_MODES), "default": "bilinear"},
                "nodata": _prop("number", "Optional nodata sentinel value."),
            },
            ["raster_grid"],
        ),
    ]


def register_remote_sensing_pro_tools(registry: Any) -> None:
    """Register the 6 professional remote sensing, texture, morphology, accuracy, and landform tools."""
    for name, func, description, properties, required in _tool_specs():
        schema = {"type": "object", "properties": properties, "required": required}
        handler = functools.partial(_dispatch, func, properties, required)
        registry.register_tool(name=name, description=description, parameters=schema, handler=handler)
