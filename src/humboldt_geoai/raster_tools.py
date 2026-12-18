"""OpenArcGIS Image Analyst & Raster Geoprocessing Toolbox.

Recreates ArcGIS Image Analyst capabilities on open standards (NumPy, Requests):
- calculate_spectral_indices: Multispectral band math for NDVI, NDWI, NBR, EVI, SAVI, NDBI, MNDWI, and NDSI.
- calculate_change_detection: Bi-temporal raster change (difference, percent change, dNBR burn severity, dNDVI).
- search_stac_imagery: Queries live open STAC catalogs (Earth Search / AWS) for Sentinel-2 & Landsat COGs.
- read_raster / describe_raster: Real GeoTIFF/COG ingest via GDAL (rasterio, optional 'raster' extra).

Never returns fabricated STAC items or dead placeholder S3 URLs on failure.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import requests

from humboldt_geoai.validation import is_valid_lat_lon


def _parse_band(band: Any, name: str) -> Tuple[Optional[np.ndarray], Optional[str]]:
    if band is None:
        return None, f"{name} is required."
    try:
        arr = np.array(band, dtype=float)
    except Exception as exc:
        return None, f"Invalid {name}: {exc}"
    if arr.size == 0:
        return None, f"{name} must be non-empty."
    return arr, None


def calculate_spectral_indices(
    red_band: Optional[Union[List[List[float]], np.ndarray]] = None,
    nir_band: Optional[Union[List[List[float]], np.ndarray]] = None,
    green_band: Optional[Union[List[List[float]], np.ndarray]] = None,
    blue_band: Optional[Union[List[List[float]], np.ndarray]] = None,
    swir_band: Optional[Union[List[List[float]], np.ndarray]] = None,
    index_type: str = "ndvi",
) -> str:
    """ArcGIS Equivalent: Image Analyst -> Band Arithmetic / Indices.

    Computes standard Earth Observation spectral indices:
    - 'ndvi':  (NIR - Red) / (NIR + Red)
    - 'ndwi':  (Green - NIR) / (Green + NIR)
    - 'nbr':   (NIR - SWIR) / (NIR + SWIR)
    - 'evi':   2.5 * (NIR - Red) / (NIR + 6*Red - 7.5*Blue + 1)
    - 'savi':  1.5 * (NIR - Red) / (NIR + Red + 0.5)
    - 'ndbi':  (SWIR - NIR) / (SWIR + NIR)
    - 'mndwi': (Green - SWIR) / (Green + SWIR)
    - 'ndsi':  (Green - SWIR) / (Green + SWIR)
    """
    idx_name = (index_type or "ndvi").lower()

    if idx_name in ("ndvi", "savi", "evi"):
        red, err = _parse_band(red_band, "red_band")
        if err:
            return json.dumps({"error": err})
        nir, err = _parse_band(nir_band, "nir_band")
        if err:
            return json.dumps({"error": err})
        if nir.shape != red.shape:
            return json.dumps(
                {
                    "error": f"red_band shape {list(red.shape)} and nir_band shape {list(nir.shape)} "
                    "must be non-empty and identical."
                }
            )
        if idx_name == "ndvi":
            with np.errstate(divide="ignore", invalid="ignore"):
                denom = nir + red
                result = np.where(denom != 0, (nir - red) / denom, 0.0)
        elif idx_name == "savi":
            with np.errstate(divide="ignore", invalid="ignore"):
                denom = nir + red + 0.5
                result = np.where(denom != 0, 1.5 * ((nir - red) / denom), 0.0)
        else:
            blue, err = _parse_band(blue_band, "blue_band")
            if err:
                return json.dumps({"error": "evi requires blue_band."})
            if blue.shape != nir.shape:
                return json.dumps({"error": "blue_band shape must match nir_band."})
            with np.errstate(divide="ignore", invalid="ignore"):
                denom = nir + 6.0 * red - 7.5 * blue + 1.0
                result = np.where(denom != 0, 2.5 * ((nir - red) / denom), 0.0)

    elif idx_name == "ndwi":
        green, err = _parse_band(green_band, "green_band")
        if err:
            return json.dumps({"error": "ndwi requires green_band."})
        nir, err = _parse_band(nir_band, "nir_band")
        if err:
            return json.dumps({"error": "ndwi requires nir_band."})
        if green.shape != nir.shape:
            return json.dumps({"error": "green_band shape must match nir_band."})
        with np.errstate(divide="ignore", invalid="ignore"):
            denom = green + nir
            result = np.where(denom != 0, (green - nir) / denom, 0.0)

    elif idx_name in ("nbr", "ndbi"):
        nir, err = _parse_band(nir_band, "nir_band")
        if err:
            return json.dumps({"error": f"{idx_name} requires nir_band."})
        swir, err = _parse_band(swir_band, "swir_band")
        if err:
            return json.dumps({"error": f"{idx_name} requires swir_band."})
        if swir.shape != nir.shape:
            return json.dumps({"error": "swir_band shape must match nir_band."})
        with np.errstate(divide="ignore", invalid="ignore"):
            denom = nir + swir
            num = (nir - swir) if idx_name == "nbr" else (swir - nir)
            result = np.where(denom != 0, num / denom, 0.0)

    elif idx_name in ("mndwi", "ndsi"):
        green, err = _parse_band(green_band, "green_band")
        if err:
            return json.dumps({"error": f"{idx_name} requires green_band."})
        swir, err = _parse_band(swir_band, "swir_band")
        if err:
            return json.dumps({"error": f"{idx_name} requires swir_band."})
        if swir.shape != green.shape:
            return json.dumps({"error": "swir_band shape must match green_band."})
        with np.errstate(divide="ignore", invalid="ignore"):
            denom = green + swir
            result = np.where(denom != 0, (green - swir) / denom, 0.0)

    else:
        return json.dumps(
            {
                "error": (
                    f"Unsupported index '{index_type}'. Use ndvi, ndwi, nbr, evi, savi, ndbi, mndwi, or ndsi."
                )
            }
        )

    result = np.nan_to_num(result, nan=0.0, posinf=1.0, neginf=-1.0)
    result = np.clip(result, -1.0, 1.0)

    classification: Optional[Dict[str, Any]] = None
    if idx_name in ("ndvi", "savi"):
        water_barren = float(np.mean(result < 0.2)) * 100.0
        moderate_veg = float(np.mean((result >= 0.2) & (result < 0.5))) * 100.0
        dense_veg = float(np.mean(result >= 0.5)) * 100.0
        classification = {
            "water_or_barren_soil_pct": round(water_barren, 2),
            "moderate_sparse_vegetation_pct": round(moderate_veg, 2),
            "dense_canopy_vegetation_pct": round(dense_veg, 2),
        }
    elif idx_name == "ndsi":
        classification = {
            "snow_or_ice_pct": round(float(np.mean(result >= 0.4)) * 100.0, 2),
            "snow_free_pct": round(float(np.mean(result < 0.4)) * 100.0, 2),
        }
    elif idx_name == "mndwi":
        classification = {
            "open_water_pct": round(float(np.mean(result > 0.0)) * 100.0, 2),
            "land_pct": round(float(np.mean(result <= 0.0)) * 100.0, 2),
        }
    elif idx_name == "ndbi":
        classification = {
            "built_up_urban_pct": round(float(np.mean(result > 0.0)) * 100.0, 2),
            "non_built_pct": round(float(np.mean(result <= 0.0)) * 100.0, 2),
        }

    sample = result[:3, :3].round(3).tolist() if result.ndim == 2 else result[:9].round(3).tolist()

    return json.dumps(
        {
            "operation": "calculate_spectral_indices",
            "index": idx_name.upper(),
            "matrix_shape": list(result.shape),
            "statistics": {
                "mean": round(float(np.mean(result)), 4),
                "min": round(float(np.min(result)), 4),
                "max": round(float(np.max(result)), 4),
                "std": round(float(np.std(result)), 4),
                "median": round(float(np.median(result)), 4),
            },
            "vegetation_classification": classification,
            "sample_center_3x3": sample,
        },
        indent=2,
    )


def calculate_change_detection(
    pre_grid: Union[List[List[float]], np.ndarray],
    post_grid: Union[List[List[float]], np.ndarray],
    mode: str = "difference",
    anomaly_z_threshold: float = 2.0,
) -> str:
    """ArcGIS Equivalent: Image Analyst -> Change Detection -> Compute Change Raster.

    Evaluates bi-temporal 2D raster change between `pre_grid` and `post_grid`:
    - 'difference': post - pre
    - 'percent_change': 100 * (post - pre) / |pre|
    - 'dnbr': pre_NBR - post_NBR with USGS 7-class burn severity classification
    - 'dndvi': post_NDVI - pre_NDVI with 5-class vegetation trajectory summary
    """
    mode_key = (mode or "difference").strip().lower()
    if mode_key not in ("difference", "percent_change", "dnbr", "dndvi"):
        return json.dumps(
            {
                "error": f"Unsupported mode '{mode}'. Use 'difference', 'percent_change', 'dnbr', or 'dndvi'."
            }
        )
    z_thresh = float(anomaly_z_threshold)
    if not math.isfinite(z_thresh) or z_thresh <= 0:
        return json.dumps({"error": "anomaly_z_threshold must be a positive finite number."})

    try:
        pre = np.array(pre_grid, dtype=float)
        post = np.array(post_grid, dtype=float)
    except Exception as exc:
        return json.dumps({"error": f"Invalid pre_grid/post_grid array: {exc}"})

    if pre.ndim != 2 or post.ndim != 2 or pre.size == 0 or pre.shape != post.shape:
        return json.dumps(
            {
                "error": (
                    f"pre_grid shape {list(pre.shape)} and post_grid shape {list(post.shape)} "
                    "must be non-empty 2D matrices of identical shape."
                )
            }
        )
    if not (np.all(np.isfinite(pre)) and np.all(np.isfinite(post))):
        return json.dumps({"error": "pre_grid and post_grid must contain only finite numeric values."})

    if mode_key == "dnbr":
        delta = pre - post
        classification: Dict[str, Any] = {
            "enhanced_regrowth_high_pct": round(float(np.mean(delta < -0.25)) * 100.0, 2),
            "enhanced_regrowth_low_pct": round(float(np.mean((delta >= -0.25) & (delta < -0.10))) * 100.0, 2),
            "unburned_pct": round(float(np.mean((delta >= -0.10) & (delta < 0.10))) * 100.0, 2),
            "low_severity_pct": round(float(np.mean((delta >= 0.10) & (delta < 0.27))) * 100.0, 2),
            "moderate_low_severity_pct": round(float(np.mean((delta >= 0.27) & (delta < 0.44))) * 100.0, 2),
            "moderate_high_severity_pct": round(float(np.mean((delta >= 0.44) & (delta < 0.66))) * 100.0, 2),
            "high_severity_pct": round(float(np.mean(delta >= 0.66)) * 100.0, 2),
        }
    elif mode_key == "dndvi":
        delta = post - pre
        classification = {
            "strong_loss_pct": round(float(np.mean(delta < -0.25)) * 100.0, 2),
            "moderate_loss_pct": round(float(np.mean((delta >= -0.25) & (delta < -0.05))) * 100.0, 2),
            "stable_pct": round(float(np.mean((delta >= -0.05) & (delta <= 0.05))) * 100.0, 2),
            "moderate_gain_pct": round(float(np.mean((delta > 0.05) & (delta <= 0.25))) * 100.0, 2),
            "strong_gain_pct": round(float(np.mean(delta > 0.25)) * 100.0, 2),
        }
    elif mode_key == "percent_change":
        with np.errstate(divide="ignore", invalid="ignore"):
            delta = np.where(np.abs(pre) > 1e-12, ((post - pre) / np.abs(pre)) * 100.0, 0.0)
        classification = {
            "increased_pct": round(float(np.mean(delta > 1e-6)) * 100.0, 2),
            "unchanged_pct": round(float(np.mean(np.abs(delta) <= 1e-6)) * 100.0, 2),
            "decreased_pct": round(float(np.mean(delta < -1e-6)) * 100.0, 2),
        }
    else:
        delta = post - pre
        classification = {
            "increased_pct": round(float(np.mean(delta > 1e-9)) * 100.0, 2),
            "unchanged_pct": round(float(np.mean(np.abs(delta) <= 1e-9)) * 100.0, 2),
            "decreased_pct": round(float(np.mean(delta < -1e-9)) * 100.0, 2),
        }

    mean_d = float(np.mean(delta))
    std_d = float(np.std(delta))
    if std_d > 1e-12:
        anomaly_count = int(np.sum(np.abs((delta - mean_d) / std_d) >= z_thresh))
    else:
        anomaly_count = 0

    return json.dumps(
        {
            "operation": "calculate_change_detection",
            "mode": mode_key,
            "matrix_shape": list(delta.shape),
            "total_pixels": int(delta.size),
            "statistics": {
                "mean": round(mean_d, 4),
                "min": round(float(np.min(delta)), 4),
                "max": round(float(np.max(delta)), 4),
                "std": round(std_d, 4),
                "median": round(float(np.median(delta)), 4),
            },
            "anomaly_z_threshold": z_thresh,
            "anomaly_count": anomaly_count,
            "anomaly_pct": round((anomaly_count / delta.size) * 100.0, 2),
            "classification": classification,
            "sample_center_3x3": delta[:3, :3].round(3).tolist(),
        },
        indent=2,
    )


def _json_safe_nodata(nodata: Any) -> Optional[float]:
    """Return a finite float nodata value, or None when unset, NaN or infinite."""
    if nodata is None:
        return None
    value = float(nodata)
    return value if math.isfinite(value) else None


def _valid_pixel_mask(array: np.ndarray, profile: Dict[str, Any]) -> np.ndarray:
    """Boolean mask of pixels that are finite and not equal to the declared nodata value."""
    valid = np.isfinite(array) if np.issubdtype(array.dtype, np.floating) else np.ones(array.shape, dtype=bool)
    nodata = profile.get("nodata")
    if nodata is not None:
        valid &= array != nodata
    return valid


def read_raster(source: str, band: int = 1) -> Dict[str, Any]:
    """Open a raster dataset with GDAL (via rasterio) and return its pixels plus profile.

    This is the GDAL-backed ingest path for real raster files: `source` may be a
    local GeoTIFF/COG path or any URL GDAL can open (HTTPS COGs, ``/vsicurl/``,
    ``/vsis3/`` and similar virtual file system paths).

    Requires the optional ``raster`` extra (``pip install humboldt-geoai[raster]``);
    rasterio is imported lazily so the rest of this module works without it.

    Returns a dict with:
    - ``array``: 2D NumPy array of the requested band's pixel values.
    - ``profile``: JSON-safe metadata dict with driver, width, height, shape
      ([rows, cols]), band count, dtype, CRS (string or None), affine transform
      as ``[a, b, c, d, e, f]``, nodata (finite float or None; a NaN or infinite
      nodata is reported as None, with ``nodata_is_nan`` set for NaN) and bounds
      ([left, bottom, right, top]).
    """
    try:
        import rasterio
    except ImportError as exc:
        raise ImportError(
            "read_raster requires the optional 'rasterio' dependency. "
            "Install it with 'pip install humboldt-geoai[raster]' or 'pip install rasterio'."
        ) from exc

    if not source:
        raise ValueError("source must be a non-empty raster path or URL.")

    with rasterio.open(source) as dataset:
        if not 1 <= band <= dataset.count:
            raise ValueError(
                f"band {band} is out of range for a dataset with {dataset.count} band(s)."
            )
        array = dataset.read(band)
        transform = dataset.transform
        profile: Dict[str, Any] = {
            "driver": dataset.driver,
            "width": int(dataset.width),
            "height": int(dataset.height),
            "shape": [int(dataset.height), int(dataset.width)],
            "count": int(dataset.count),
            "dtype": str(dataset.dtypes[band - 1]),
            "crs": dataset.crs.to_string() if dataset.crs is not None else None,
            "transform": [
                float(transform.a),
                float(transform.b),
                float(transform.c),
                float(transform.d),
                float(transform.e),
                float(transform.f),
            ],
            "nodata": _json_safe_nodata(dataset.nodata),
            "nodata_is_nan": dataset.nodata is not None and bool(np.isnan(dataset.nodata)),
            "bounds": [float(value) for value in dataset.bounds],
        }

    return {"array": array, "profile": profile}


def describe_raster(source: str, band: int = 1) -> str:
    """ArcGIS Equivalent: Raster -> Properties / Describe.

    Tool-style JSON wrapper around :func:`read_raster`: returns the raster
    profile plus summary statistics for one band, without exposing raw pixels.
    """
    try:
        result = read_raster(source, band=band)
    except Exception as exc:
        return json.dumps({"error": f"Could not read raster '{source}': {exc}"}, indent=2)

    array = result["array"]
    profile = result["profile"]
    valid = array[_valid_pixel_mask(array, profile)].astype(float)
    if valid.size:
        statistics: Dict[str, Any] = {
            "mean": round(float(np.mean(valid)), 4),
            "min": round(float(np.min(valid)), 4),
            "max": round(float(np.max(valid)), 4),
            "std": round(float(np.std(valid)), 4),
        }
    else:
        statistics = {"mean": None, "min": None, "max": None, "std": None}
    statistics["valid_pixels"] = int(valid.size)
    statistics["nodata_pixels"] = int(array.size - valid.size)
    return json.dumps(
        {
            "operation": "describe_raster",
            "source": source,
            "band": band,
            "profile": profile,
            "statistics": statistics,
        },
        indent=2,
        allow_nan=False,
    )


def search_stac_imagery(
    bbox: List[float],
    collections: Optional[List[str]] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    max_cloud_cover: float = 20.0,
    limit: int = 5,
    timeout_seconds: float = 12.0,
) -> str:
    """ArcGIS Equivalent: Image Analyst / Search STAC Catalogs.

    Searches live open Cloud-Optimized GeoTIFF (COG) imagery via Earth Search (AWS STAC API)
    for Sentinel-2 (sentinel-2-l2a) and Landsat-8/9 without API keys.
    Defaults to the trailing 60-day UTC window when start_date/end_date are omitted.
    """
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return json.dumps({"error": "bbox must be [min_lon, min_lat, max_lon, max_lat]."})

    min_lon, min_lat, max_lon, max_lat = map(float, bbox)
    if not (is_valid_lat_lon(min_lat, min_lon) and is_valid_lat_lon(max_lat, max_lon)):
        return json.dumps({"error": "bbox coordinates out of WGS84 bounds."})

    if not collections:
        collections = ["sentinel-2-l2a"]

    now_utc = datetime.now(timezone.utc)
    if not end_date:
        end_date = now_utc.strftime("%Y-%m-%d")
    if not start_date:
        start_date = (now_utc - timedelta(days=60)).strftime("%Y-%m-%d")

    limit = max(1, min(50, int(limit)))
    stac_endpoint = "https://earth-search.aws.element84.com/v1/search"
    payload = {
        "bbox": [min_lon, min_lat, max_lon, max_lat],
        "collections": collections,
        "datetime": f"{start_date}T00:00:00Z/{end_date}T23:59:59Z",
        "limit": limit,
        "query": {"eo:cloud_cover": {"lte": float(max_cloud_cover)}},
    }

    try:
        resp = requests.post(
            stac_endpoint,
            json=payload,
            headers={"User-Agent": "Humboldt-GeoAI/2.7"},
            timeout=timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        return json.dumps(
            {
                "error": f"Earth Search STAC API request failed: {exc}",
                "endpoint": stac_endpoint,
            },
            indent=2,
        )

    items = []
    for f in data.get("features", []):
        props = f.get("properties", {})
        assets = f.get("assets", {})
        items.append(
            {
                "id": f.get("id"),
                "collection": f.get("collection"),
                "datetime": props.get("datetime"),
                "cloud_cover_pct": round(float(props.get("eo:cloud_cover", 0.0)), 2),
                "sun_elevation": round(float(props.get("view:sun_elevation", 0.0)), 2),
                "thumbnail_url": (assets.get("thumbnail") or {}).get("href"),
                "visual_cog_url": (assets.get("visual") or {}).get("href"),
                "nir_band_cog": (assets.get("nir") or assets.get("B08") or {}).get("href"),
                "red_band_cog": (assets.get("red") or assets.get("B04") or {}).get("href"),
                "bbox": f.get("bbox"),
            }
        )

    return json.dumps(
        {
            "operation": "search_stac_imagery",
            "endpoint": "Earth Search (AWS Element84 Open STAC)",
            "query_bbox": [min_lon, min_lat, max_lon, max_lat],
            "datetime_window": f"{start_date}/{end_date}",
            "collections": collections,
            "items_found": len(items),
            "results": items,
        },
        indent=2,
    )
