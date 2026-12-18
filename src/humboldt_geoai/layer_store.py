"""Session and workspace Spatial Layer Store for GeoAI agent harnessing.

Allows tools to store GeoJSON outputs under lightweight handles (e.g. `@hospitals`,
`@buffer_1`, `@last`) so LLM agents can chain multi-step spatial operations without
passing megabytes of raw coordinates through prompt tokens.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


_SAFE_LAYER_NAME = re.compile(r"[^A-Za-z0-9_\-]")


def _normalize_name(name: str) -> str:
    cleaned = _SAFE_LAYER_NAME.sub("_", (name or "").strip().lstrip("@"))
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or "layer"


def _iter_coords(obj: Any):
    """Yield (lon, lat) pairs from any GeoJSON geometry/feature structure."""
    if isinstance(obj, dict):
        gtype = obj.get("type")
        if gtype == "FeatureCollection":
            for feat in obj.get("features", []):
                yield from _iter_coords(feat)
        elif gtype == "Feature":
            yield from _iter_coords(obj.get("geometry"))
        elif gtype == "GeometryCollection":
            for geom in obj.get("geometries", []):
                yield from _iter_coords(geom)
        elif "coordinates" in obj:
            yield from _iter_coords(obj["coordinates"])
    elif isinstance(obj, (list, tuple)):
        if len(obj) >= 2 and isinstance(obj[0], (int, float)) and isinstance(obj[1], (int, float)):
            yield (float(obj[0]), float(obj[1]))
        else:
            for item in obj:
                yield from _iter_coords(item)


def summarize_geojson(geojson_obj: Dict[str, Any]) -> Dict[str, Any]:
    """Compute compact metadata (feature count, geometry types, bbox, property schema)."""
    gtype = geojson_obj.get("type")
    if gtype == "FeatureCollection":
        features = [f for f in geojson_obj.get("features", []) if isinstance(f, dict)]
    elif gtype == "Feature":
        features = [geojson_obj]
    elif "coordinates" in geojson_obj or gtype == "GeometryCollection":
        features = [{"type": "Feature", "geometry": geojson_obj, "properties": {}}]
    else:
        features = []

    geom_types: List[str] = []
    prop_keys: List[str] = []
    sample_props: List[Dict[str, Any]] = []

    for feat in features:
        geom = feat.get("geometry") or {}
        gt = geom.get("type")
        if gt and gt not in geom_types:
            geom_types.append(gt)
        props = feat.get("properties") or {}
        if isinstance(props, dict):
            for k in props.keys():
                if k not in prop_keys and len(prop_keys) < 20:
                    prop_keys.append(str(k))
            if len(sample_props) < 2 and props:
                sample_props.append(
                    {str(k): (str(v)[:120] if isinstance(v, str) else v) for k, v in list(props.items())[:8]}
                )

    min_x = min_y = float("inf")
    max_x = max_y = float("-inf")
    has_coords = False
    for lon, lat in _iter_coords(geojson_obj):
        has_coords = True
        if lon < min_x:
            min_x = lon
        if lon > max_x:
            max_x = lon
        if lat < min_y:
            min_y = lat
        if lat > max_y:
            max_y = lat

    bbox = (
        [round(min_x, 6), round(min_y, 6), round(max_x, 6), round(max_y, 6)]
        if has_coords
        else None
    )

    return {
        "geojson_type": gtype,
        "feature_count": len(features),
        "geometry_types": sorted(geom_types),
        "bbox": bbox,
        "property_keys": prop_keys,
        "sample_properties": sample_props,
        "collection_properties": geojson_obj.get("properties")
        if isinstance(geojson_obj.get("properties"), dict)
        else None,
    }


def is_geojson_layer_payload(obj: Any) -> bool:
    """Return True if a parsed JSON object is a non-empty GeoJSON Feature/FeatureCollection."""
    if not isinstance(obj, dict):
        return False
    gtype = obj.get("type")
    if gtype == "FeatureCollection":
        feats = obj.get("features")
        return isinstance(feats, list) and bool(feats)
    if gtype == "Feature":
        return isinstance(obj.get("geometry"), dict)
    return False


class LayerStore:
    """Thread-safe store of named GeoJSON layers with optional disk persistence."""

    def __init__(self, workspace_dir: Optional[str] = None) -> None:
        self._lock = threading.RLock()
        self._layers: Dict[str, Dict[str, Any]] = {}
        self._meta: Dict[str, Dict[str, Any]] = {}
        self._last_layer: Optional[str] = None
        self._counter = 0
        self.workspace_dir: Optional[Path] = Path(workspace_dir) if workspace_dir else None
        if self.workspace_dir:
            self.workspace_dir.mkdir(parents=True, exist_ok=True)
            self._load_existing_from_disk()

    def _load_existing_from_disk(self) -> None:
        if not self.workspace_dir or not self.workspace_dir.exists():
            return
        for path in sorted(self.workspace_dir.glob("*.geojson")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("type"):
                    name = _normalize_name(path.stem)
                    meta = summarize_geojson(data)
                    meta.update(
                        {
                            "name": name,
                            "layer_handle": f"@{name}",
                            "source_tool": "disk",
                            "file_path": str(path),
                        }
                    )
                    self._layers[name] = data
                    self._meta[name] = meta
                    self._last_layer = name
            except Exception:
                continue

    def _resolve_key(self, handle_or_name: str) -> str:
        raw = (handle_or_name or "").strip()
        if raw.startswith("@"):
            raw = raw[1:]
        if raw == "last":
            if not self._last_layer or self._last_layer not in self._layers:
                raise KeyError("No layers stored yet; '@last' is empty.")
            return self._last_layer
        key = _normalize_name(raw)
        if key not in self._layers:
            available = ", ".join(f"@{k}" for k in self._layers.keys()) or "(none)"
            raise KeyError(f"Unknown layer '@{key}'. Available layers: {available}")
        return key

    def save_layer(
        self,
        geojson_obj: Dict[str, Any],
        name: Optional[str] = None,
        source_tool: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Store a GeoJSON object and return its compact metadata summary."""
        with self._lock:
            self._counter += 1
            if name:
                key = _normalize_name(name)
            else:
                prefix = _normalize_name(source_tool or "layer")
                key = f"{prefix}_{self._counter}"
                while key in self._layers:
                    self._counter += 1
                    key = f"{prefix}_{self._counter}"

            self._layers[key] = geojson_obj
            self._last_layer = key

            file_path: Optional[str] = None
            if self.workspace_dir:
                self.workspace_dir.mkdir(parents=True, exist_ok=True)
                target = self.workspace_dir / f"{key}.geojson"
                target.write_text(json.dumps(geojson_obj, indent=2), encoding="utf-8")
                file_path = str(target)

            meta = summarize_geojson(geojson_obj)
            meta.update(
                {
                    "name": key,
                    "layer_handle": f"@{key}",
                    "source_tool": source_tool or "manual",
                    "saved_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "file_path": file_path,
                }
            )
            self._meta[key] = meta
            return dict(meta)

    def get_layer(self, handle_or_name: str) -> Dict[str, Any]:
        with self._lock:
            key = self._resolve_key(handle_or_name)
            return self._layers[key]

    def has_layer(self, handle_or_name: str) -> bool:
        with self._lock:
            try:
                self._resolve_key(handle_or_name)
                return True
            except KeyError:
                return False

    def list_layers(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(m) for m in self._meta.values()]

    def inspect_layer(self, handle_or_name: str, max_features: int = 5) -> Dict[str, Any]:
        with self._lock:
            key = self._resolve_key(handle_or_name)
            obj = self._layers[key]
            meta = dict(self._meta[key])
            features = obj.get("features", []) if obj.get("type") == "FeatureCollection" else [obj]
            preview = []
            for idx, feat in enumerate(features[: max(1, int(max_features))]):
                geom = feat.get("geometry") or {}
                preview.append(
                    {
                        "index": idx,
                        "geometry_type": geom.get("type"),
                        "properties": feat.get("properties") or {},
                    }
                )
            meta["feature_preview"] = preview
            return meta

    def remove_layer(self, handle_or_name: str) -> str:
        with self._lock:
            key = self._resolve_key(handle_or_name)
            self._layers.pop(key, None)
            meta = self._meta.pop(key, None)
            if meta and meta.get("file_path"):
                try:
                    Path(meta["file_path"]).unlink(missing_ok=True)
                except OSError as exc:
                    logger.debug("Could not delete layer file %s: %s", meta["file_path"], exc)
            if self._last_layer == key:
                self._last_layer = next(reversed(self._layers), None)
            return f"@{key}"

    def clear(self) -> int:
        with self._lock:
            count = len(self._layers)
            for meta in self._meta.values():
                if meta.get("file_path"):
                    try:
                        Path(meta["file_path"]).unlink(missing_ok=True)
                    except OSError as exc:
                        logger.debug("Could not delete layer file %s: %s", meta["file_path"], exc)
            self._layers.clear()
            self._meta.clear()
            self._last_layer = None
            return count


_DEFAULT_STORE_LOCK = threading.Lock()
_DEFAULT_STORE: Optional[LayerStore] = None


def get_default_store() -> LayerStore:
    """Return the process-wide default LayerStore (reads GEOAI_LAYER_DIR if set)."""
    global _DEFAULT_STORE
    with _DEFAULT_STORE_LOCK:
        if _DEFAULT_STORE is None:
            env_dir = os.getenv("GEOAI_LAYER_DIR", "").strip() or None
            _DEFAULT_STORE = LayerStore(workspace_dir=env_dir)
        return _DEFAULT_STORE


def set_default_store(store: Optional[LayerStore]) -> LayerStore:
    """Replace the default LayerStore (useful for workspace switching and tests)."""
    global _DEFAULT_STORE
    with _DEFAULT_STORE_LOCK:
        _DEFAULT_STORE = store if store is not None else LayerStore()
        return _DEFAULT_STORE
