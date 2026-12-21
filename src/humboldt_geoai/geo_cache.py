"""Zero-dependency TTL and SQLite-backed cache for deterministic and read-only GeoAI tools."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple

_DEFAULT_TTL_SECONDS = 3600
_DEFAULT_MAX_ENTRIES = 512
_MS_PER_SEC = 1000.0

CACHEABLE_TOOLS: Set[str] = {
    "geocode_locations",
    "reverse_geocode_coordinates",
    "fetch_geo_boundaries",
    "fetch_elevation_grid",
    "elevation_transect_profile",
    "query_osm_features",
    "query_arcgis_featureserver",
    "query_census_tiger_boundaries",
    "query_overpass_landuse_summary",
    "query_wikipedia_nearby",
    "query_gbif_occurrences",
    "query_world_bank_indicator",
    "query_us_census_geography",
    "query_nasa_power_climatology",
    "query_historical_weather",
    "calculate_two_step_fca_accessibility",
    "compute_huff_gravity_model",
    "calculate_spatial_segregation_indices",
    "local_morans_i_lisa",
    "ordinary_kriging_interpolation",
    "geographically_weighted_regression",
    "calculate_pca_spectral_bands",
    "unsupervised_kmeans_raster",
    "analyze_ndvi_phenology_timeseries",
    "plus_code_convert",
    "geohash_convert",
    "grid_reference_convert",
    "planetary_geodesy",
    "query_sun_moon_ephemeris",
    "query_country_profile",
    "query_usgs_point_elevation",
    "minimum_bounding_geometry",
    "offset_lines",
    "snap_geometries",
    "line_intersections",
    "eliminate_sliver_polygons",
    "merge_layers",
    "central_tendency_metrics",
    "tabulate_intersection",
    "locate_points_along_route",
    "euclidean_distance_raster",
    "raster_aggregate_resample",
    "hypsometric_analysis",
    "create_fishnet_and_graticule",
    "polygon_to_centerline_and_skeleton",
    "spatial_index_join_nearest_k",
    "split_polygon_by_lines",
    "calculate_service_area_isochrone_network",
    "generate_spatial_report_markdown",
    "compute_glcm_texture_features",
    "raster_otsu_and_adaptive_threshold",
    "raster_morphological_filter",
    "calculate_confusion_matrix_accuracy",
    "calculate_raster_slope_position_landforms",
    "extract_raster_profile_transect",
}


def is_cacheable_tool(tool_name: str, args: Optional[Dict[str, Any]] = None) -> bool:
    """Return True when tool_name is safe to cache and inputs do not reference mutable @layers."""
    if tool_name not in CACHEABLE_TOOLS:
        return False
    if args:
        for val in args.values():
            if isinstance(val, str) and val.strip().startswith("@"):
                return False
    return True


def make_cache_key(tool_name: str, args: Dict[str, Any]) -> str:
    """Build a canonical SHA-256 cache key over tool name and sorted arguments."""
    canonical = json.dumps({"tool": tool_name, "args": args}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ToolResponseCache:
    """Thread-safe in-memory LRU/TTL cache with optional SQLite persistence."""

    def __init__(
        self,
        *,
        db_path: Optional[str] = None,
        default_ttl_seconds: int = _DEFAULT_TTL_SECONDS,
        max_entries: int = _DEFAULT_MAX_ENTRIES,
    ) -> None:
        self._lock = threading.RLock()
        self._default_ttl = max(1, int(default_ttl_seconds))
        self._max_entries = max(1, int(max_entries))
        self._mem: "OrderedDict[str, Tuple[float, str, str, float]]" = OrderedDict()
        self._db_path = Path(db_path) if db_path else None
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._ms_saved = 0.0
        if self._db_path is not None:
            self._init_sqlite()

    def _init_sqlite(self) -> None:
        if self._db_path is None:
            return
        try:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(str(self._db_path)) as conn:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS tool_cache ("
                    "cache_key TEXT PRIMARY KEY, tool_name TEXT, payload TEXT, "
                    "expires_at REAL, orig_ms REAL)"
                )
                conn.commit()
        except (sqlite3.Error, OSError) as exc:
            logging.debug("Cache SQLite init failed: %s", exc)
            self._db_path = None

    def get(self, tool_name: str, args: Dict[str, Any]) -> Optional[str]:
        """Return cached string output when present and unexpired, else None."""
        key = make_cache_key(tool_name, args)
        now = time.time()
        with self._lock:
            entry = self._mem.get(key)
            if entry is not None:
                expires_at, _tname, payload, orig_ms = entry
                if expires_at > now:
                    self._mem.move_to_end(key)
                    self._hits += 1
                    self._ms_saved += orig_ms
                    return payload
                self._mem.pop(key, None)

            if self._db_path is not None:
                loaded = self._read_sqlite(key, now)
                if loaded is not None:
                    expires_at, tname, payload, orig_ms = loaded
                    self._store_mem(key, expires_at, tname, payload, orig_ms)
                    self._hits += 1
                    self._ms_saved += orig_ms
                    return payload

            self._misses += 1
            return None

    def _read_sqlite(self, key: str, now: float) -> Optional[Tuple[float, str, str, float]]:
        if self._db_path is None:
            return None
        try:
            with sqlite3.connect(str(self._db_path)) as conn:
                row = conn.execute(
                    "SELECT expires_at, tool_name, payload, orig_ms FROM tool_cache WHERE cache_key = ?",
                    (key,),
                ).fetchone()
                if not row:
                    return None
                expires_at, tname, payload, orig_ms = float(row[0]), str(row[1]), str(row[2]), float(row[3])
                if expires_at <= now:
                    conn.execute("DELETE FROM tool_cache WHERE cache_key = ?", (key,))
                    conn.commit()
                    return None
                return expires_at, tname, payload, orig_ms
        except (sqlite3.Error, OSError) as exc:
            logging.debug("Cache SQLite read failed: %s", exc)
            return None

    def _store_mem(self, key: str, expires_at: float, tool_name: str, payload: str, orig_ms: float) -> None:
        self._mem[key] = (expires_at, tool_name, payload, orig_ms)
        self._mem.move_to_end(key)
        while len(self._mem) > self._max_entries:
            self._mem.popitem(last=False)
            self._evictions += 1

    def put(
        self,
        tool_name: str,
        args: Dict[str, Any],
        payload: str,
        *,
        elapsed_ms: float = 0.0,
        ttl_seconds: Optional[int] = None,
    ) -> None:
        """Store a tool result string with TTL expiration."""
        if not payload:
            return
        key = make_cache_key(tool_name, args)
        ttl = max(1, int(ttl_seconds or self._default_ttl))
        expires_at = time.time() + ttl
        orig_ms = max(0.0, float(elapsed_ms))
        with self._lock:
            self._store_mem(key, expires_at, tool_name, payload, orig_ms)
            if self._db_path is not None:
                self._write_sqlite(key, expires_at, tool_name, payload, orig_ms)

    def _write_sqlite(self, key: str, expires_at: float, tool_name: str, payload: str, orig_ms: float) -> None:
        if self._db_path is None:
            return
        try:
            with sqlite3.connect(str(self._db_path)) as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO tool_cache "
                    "(cache_key, tool_name, payload, expires_at, orig_ms) VALUES (?, ?, ?, ?, ?)",
                    (key, tool_name, payload, expires_at, orig_ms),
                )
                conn.commit()
        except (sqlite3.Error, OSError) as exc:
            logging.debug("Cache SQLite write failed: %s", exc)

    def clear(self) -> int:
        """Clear in-memory and optional SQLite cache entries."""
        with self._lock:
            count = len(self._mem)
            self._mem.clear()
            if self._db_path is not None:
                try:
                    with sqlite3.connect(str(self._db_path)) as conn:
                        cur = conn.execute("DELETE FROM tool_cache")
                        count = max(count, int(cur.rowcount or 0))
                        conn.commit()
                except (sqlite3.Error, OSError) as exc:
                    logging.debug("Cache SQLite clear failed: %s", exc)
            return count

    def stats(self) -> Dict[str, Any]:
        """Return current hit/miss statistics and estimated latency saved."""
        with self._lock:
            total = self._hits + self._misses
            hit_rate = round(self._hits / total, 4) if total else 0.0
            return {
                "entries": len(self._mem),
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": hit_rate,
                "evictions": self._evictions,
                "estimated_ms_saved": round(self._ms_saved, 2),
                "sqlite_backed": self._db_path is not None,
            }
