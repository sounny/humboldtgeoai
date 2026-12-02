"""OpenArcGIS Image Analyst & Raster Geoprocessing Toolbox.

Recreates ArcGIS Image Analyst capabilities on open standards (NumPy, Requests):
- calculate_spectral_indices: Multispectral band math for NDVI, NDWI, NBR, and EVI.
- search_stac_imagery: Queries live open STAC catalogs (Earth Search / AWS) for Sentinel-2 & Landsat COGs.

Never returns fabricated STAC items or dead placeholder S3 URLs on failure.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import List, Optional, Union

import numpy as np
import requests

from validation import is_valid_lat_lon


def calculate_spectral_indices(
    red_band: Union[List[List[float]], np.ndarray],
    nir_band: Union[List[List[float]], np.ndarray],
    green_band: Optional[Union[List[List[float]], np.ndarray]] = None,
    blue_band: Optional[Union[List[List[float]], np.ndarray]] = None,
    swir_band: Optional[Union[List[List[float]], np.ndarray]] = None,
    index_type: str = "ndvi",
) -> str:
    """ArcGIS Equivalent: Image Analyst -> Band Arithmetic / Indices.

    Computes standard Earth Observation spectral indices:
    - 'ndvi': (NIR - Red) / (NIR + Red)
    - 'ndwi': (Green - NIR) / (Green + NIR)
    - 'nbr':  (NIR - SWIR) / (NIR + SWIR)
    - 'evi':  2.5 * (NIR - Red) / (NIR + 6*Red - 7.5*Blue + 1)
    """
    try:
        nir = np.array(nir_band, dtype=float)
        red = np.array(red_band, dtype=float)
    except Exception as exc:
        return json.dumps({"error": f"Invalid band array: {exc}"})

    if nir.size == 0 or red.size == 0 or nir.shape != red.shape:
        return json.dumps(
            {
                "error": f"red_band shape {list(red.shape)} and nir_band shape {list(nir.shape)} "
                "must be non-empty and identical."
            }
        )

    idx_name = index_type.lower()

    with np.errstate(divide="ignore", invalid="ignore"):
        if idx_name == "ndvi":
            denom = nir + red
            result = np.where(denom != 0, (nir - red) / denom, 0.0)
        elif idx_name == "ndwi":
            if green_band is None:
                return json.dumps({"error": "ndwi requires green_band."})
            green = np.array(green_band, dtype=float)
            if green.shape != nir.shape:
                return json.dumps({"error": "green_band shape must match nir_band."})
            denom = green + nir
            result = np.where(denom != 0, (green - nir) / denom, 0.0)
        elif idx_name == "nbr":
            if swir_band is None:
                return json.dumps({"error": "nbr requires swir_band."})
            swir = np.array(swir_band, dtype=float)
            if swir.shape != nir.shape:
                return json.dumps({"error": "swir_band shape must match nir_band."})
            denom = nir + swir
            result = np.where(denom != 0, (nir - swir) / denom, 0.0)
        elif idx_name == "evi":
            if blue_band is None:
                return json.dumps({"error": "evi requires blue_band."})
            blue = np.array(blue_band, dtype=float)
            if blue.shape != nir.shape:
                return json.dumps({"error": "blue_band shape must match nir_band."})
            denom = nir + 6.0 * red - 7.5 * blue + 1.0
            result = np.where(denom != 0, 2.5 * ((nir - red) / denom), 0.0)
        else:
            return json.dumps(
                {"error": f"Unsupported index '{index_type}'. Use ndvi, ndwi, nbr, or evi."}
            )

    result = np.nan_to_num(result, nan=0.0, posinf=1.0, neginf=-1.0)
    result = np.clip(result, -1.0, 1.0)

    classification = None
    if idx_name == "ndvi":
        water_barren = float(np.mean(result < 0.2)) * 100.0
        moderate_veg = float(np.mean((result >= 0.2) & (result < 0.5))) * 100.0
        dense_veg = float(np.mean(result >= 0.5)) * 100.0
        classification = {
            "water_or_barren_soil_pct": round(water_barren, 2),
            "moderate_sparse_vegetation_pct": round(moderate_veg, 2),
            "dense_canopy_vegetation_pct": round(dense_veg, 2),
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
