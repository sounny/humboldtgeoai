"""Shared helpers for Humboldt analysis toolboxes.

Small, dependency-light utilities reused by the attribute, geometry design, raster analysis, geostatistics,
and planetary toolboxes: JSON error payloads, GeoJSON feature access, numeric coercion, geometry parts,
geodesic polygon area, and 2D grid validation.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
from pyproj import Geod
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import orient

__all__ = [
    "ALLOW_PATHS_ENV",
    "PathConfinementError",
    "error_json",
    "paths_unrestricted",
    "set_paths_unrestricted",
    "safe_output_path",
    "features_of",
    "to_float",
    "json_safe",
    "round_or_none",
    "geometry_parts",
    "geodesic_polygon_area_m2",
    "haversine_matrix_km",
    "validate_grid",
    "MAX_GRID_ELEMS",
    "MIN_GRID_DIM",
]

MAX_GRID_ELEMS = 400_000
MIN_GRID_DIM = 2
EARTH_RADIUS_KM = 6371.0088

ALLOW_PATHS_ENV = "GEOAI_ALLOW_PATHS"
_TRUTHY = {"1", "true", "yes", "on"}


class PathConfinementError(ValueError):
    """Raised when an output path would land outside the permitted base directory."""


_PATH_POLICY = {"opt_out": False}


def set_paths_unrestricted(enabled: bool = True) -> None:
    """Process-wide opt-out of path confinement, used by the `--allow-paths` CLI flags."""
    _PATH_POLICY["opt_out"] = bool(enabled)


def paths_unrestricted() -> bool:
    """True when the operator opted out of path confinement (`--allow-paths` or GEOAI_ALLOW_PATHS=1)."""
    return _PATH_POLICY["opt_out"] or os.environ.get(ALLOW_PATHS_ENV, "").strip().lower() in _TRUTHY


def safe_output_path(
    path: Union[str, "os.PathLike[str]"],
    base_dir: Optional[Union[str, "os.PathLike[str]"]] = None,
    *,
    allow_any: Optional[bool] = None,
) -> Path:
    """Resolve a user-supplied output path and confine it to `base_dir`.

    Relative paths are interpreted against `base_dir` (default: the current working directory). The result is
    fully resolved (symlinks and `..` collapsed) and must stay inside the resolved `base_dir`, otherwise
    `PathConfinementError` is raised. `allow_any=True`, or GEOAI_ALLOW_PATHS=1 when `allow_any` is None,
    skips the confinement check and only normalizes the path.
    """
    raw = os.fspath(path)
    if not raw.strip():
        raise PathConfinementError("Output path is empty.")
    if "\x00" in raw:
        raise PathConfinementError("Output path contains a NUL byte.")
    base = Path(base_dir if base_dir is not None else Path.cwd()).resolve()
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = base / candidate
    resolved = candidate.resolve()
    unrestricted = paths_unrestricted() if allow_any is None else allow_any
    if unrestricted:
        return resolved
    if resolved != base and base not in resolved.parents:
        raise PathConfinementError(
            f"Output path '{raw}' resolves outside the allowed directory '{base}'. "
            "Use a path inside the workspace (--workspace / GEOAI_LAYER_DIR) or start with --allow-paths."
        )
    return resolved


def error_json(message: str, **extra: Any) -> str:
    """Return a JSON error payload `{"error": message, ...extra}`."""
    payload: Dict[str, Any] = {"error": message}
    payload.update(extra)
    return json.dumps(payload, indent=2)


def features_of(obj: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return Feature dicts from a FeatureCollection, a single Feature, or a bare geometry."""
    kind = obj.get("type")
    if kind == "FeatureCollection":
        return [f for f in obj.get("features", []) if isinstance(f, dict)]
    if kind == "Feature":
        return [obj]
    if "coordinates" in obj or kind == "GeometryCollection":
        return [{"type": "Feature", "geometry": obj, "properties": {}}]
    return []


def to_float(value: Any) -> Optional[float]:
    """Coerce to a finite float, returning None for booleans, nulls, non-numerics, NaN, and infinity."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def json_safe(value: Any) -> Any:
    """Return a JSON-serializable scalar (non-finite floats become None, other objects become str)."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return str(value)


def round_or_none(value: float, digits: int = 6) -> Optional[float]:
    """Round a number, returning None when it is not finite."""
    return round(float(value), digits) if math.isfinite(float(value)) else None


def geometry_parts(geom: Any) -> List[Any]:
    """Return the component geometries of a multi-part geometry, or `[geom]` for single-part geometries."""
    return list(geom.geoms) if hasattr(geom, "geoms") else [geom]


def geodesic_polygon_area_m2(geod: Geod, geom: Any) -> float:
    """Return the WGS84 ellipsoidal area (m^2) of a Polygon or MultiPolygon; 0.0 for other geometry types."""
    if isinstance(geom, Polygon):
        return abs(geod.geometry_area_perimeter(orient(geom, sign=1.0))[0])
    if isinstance(geom, MultiPolygon):
        return sum(geodesic_polygon_area_m2(geod, part) for part in geom.geoms)
    return 0.0


def haversine_matrix_km(coords_a: np.ndarray, coords_b: np.ndarray) -> np.ndarray:
    """Pairwise great-circle distances (km) between two arrays of [lon, lat] degrees."""
    lon_a = np.radians(coords_a[:, 0])[:, None]
    lat_a = np.radians(coords_a[:, 1])[:, None]
    lon_b = np.radians(coords_b[:, 0])[None, :]
    lat_b = np.radians(coords_b[:, 1])[None, :]
    a = np.sin((lat_b - lat_a) / 2.0) ** 2 + np.cos(lat_a) * np.cos(lat_b) * np.sin((lon_b - lon_a) / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def validate_grid(grid: Any, min_dim: int = MIN_GRID_DIM) -> np.ndarray:
    """Validate and return a 2D float grid; ValueError if not 2D, too small, ragged, or above the size cap."""
    try:
        arr = np.asarray(grid, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Grid must be a rectangular 2D array of numbers (null/NaN allowed for nodata).") from exc
    if arr.ndim != MIN_GRID_DIM or arr.shape[0] < min_dim or arr.shape[1] < min_dim:
        raise ValueError(f"Grid must be a 2D array with at least {min_dim} rows and {min_dim} columns.")
    if arr.size > MAX_GRID_ELEMS:
        raise ValueError(f"Grid element count {arr.size} exceeds safety cap {MAX_GRID_ELEMS}.")
    return arr
