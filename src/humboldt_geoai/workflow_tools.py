"""Spatial Workflow Pipeline & GeoJSON RFC 7946 QA/QC Toolbox.

Provides declarative multi-step spatial workflow execution and GeoJSON standards validation:
- run_spatial_pipeline: ModelBuilder-style multi-step tool orchestration using @layer handles.
- validate_geojson_schema: RFC 7946 winding order, OGC validity, WGS84 bounds, and attribute schema QA/QC.

Outputs derive strictly from executed tool outputs and caller-supplied geometries. Nothing is fabricated.
"""

from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from shapely.geometry import shape
from shapely.validation import explain_validity

from humboldt_geoai.layer_store import LayerStore, get_default_store
from humboldt_geoai.tool_common import error_json as _err, round_or_none as _clean
from humboldt_geoai.validation import is_valid_lat_lon, load_geojson_input

__all__ = ["run_spatial_pipeline", "validate_geojson_schema", "register_tools"]

_MAX_PIPELINE_STEPS = 25
_LON_MAX = 180.0
_LAT_MAX = 90.0
_MIN_RING_COORDS = 4
_MAX_FINDINGS = 50
_GEOJSON_ROOT_TYPES = ("FeatureCollection", "Feature", "GeometryCollection", "Point", "MultiPoint",
                       "LineString", "MultiLineString", "Polygon", "MultiPolygon")


def _seed_initial_layers(store: LayerStore, initial_layers: Optional[Dict[str, Any]]) -> Optional[str]:
    if initial_layers is None:
        return None
    if not isinstance(initial_layers, dict):
        return "initial_layers must be a mapping of layer_name -> GeoJSON."
    for name, payload in initial_layers.items():
        try:
            gj = load_geojson_input(payload)
        except ValueError as exc:
            return f"initial_layers['{name}'] invalid: {exc}"
        store.save_layer(gj, name=str(name), source_tool="initial_layers")
    return None


def _execute_step(
    registry: Any,
    store: LayerStore,
    idx: int,
    step: Any,
) -> Tuple[Dict[str, Any], bool]:
    if not isinstance(step, dict):
        return {"step": idx, "status": "error", "error": "Each pipeline step must be an object."}, False
    tool_name = str(step.get("tool") or "").strip()
    if not tool_name:
        return {"step": idx, "status": "error", "error": "Step is missing required 'tool' name."}, False
    if tool_name == "run_spatial_pipeline":
        return {
            "step": idx,
            "tool": tool_name,
            "status": "error",
            "error": "Recursive pipeline calls are blocked.",
        }, False
    if not registry.has_tool(tool_name):
        return {"step": idx, "tool": tool_name, "status": "error", "error": f"Unknown tool '{tool_name}'."}, False

    raw_args = step.get("args") if step.get("args") is not None else {}
    save_as = step.get("save_as")
    t0 = time.perf_counter()
    raw_out = registry.invoke(
        tool_name,
        raw_args,
        compact_layers=True,
        layer_store=store,
        save_as=str(save_as) if save_as else None,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return _summarize_step_output(idx, tool_name, raw_out, elapsed_ms)


def _summarize_step_output(
    idx: int, tool_name: str, raw_out: Optional[str], elapsed_ms: float
) -> Tuple[Dict[str, Any], bool]:
    record: Dict[str, Any] = {"step": idx, "tool": tool_name, "duration_ms": elapsed_ms}
    if raw_out is None:
        record.update({"status": "error", "error": f"Tool '{tool_name}' returned no output."})
        return record, False
    if raw_out.startswith("Error running "):
        record.update({"status": "error", "error": raw_out})
        return record, False

    try:
        parsed = json.loads(raw_out)
    except json.JSONDecodeError:
        record.update({"status": "ok", "output_preview": raw_out[:240]})
        return record, True

    if isinstance(parsed, dict) and "error" in parsed and len(parsed) <= 2:
        record.update({"status": "error", "error": str(parsed["error"])})
        return record, False

    if isinstance(parsed, dict) and parsed.get("status") == "stored_in_layer_store":
        record.update(
            {
                "status": "ok",
                "layer_handle": parsed.get("layer_handle"),
                "feature_count": parsed.get("feature_count"),
                "geometry_types": parsed.get("geometry_types"),
                "bbox": parsed.get("bbox"),
            }
        )
        return record, True

    record.update({"status": "ok", "result": parsed})
    return record, True


def run_spatial_pipeline(
    steps: Sequence[Dict[str, Any]],
    initial_layers: Optional[Dict[str, Any]] = None,
    stop_on_error: bool = True,
) -> str:
    """ArcGIS Equivalent: ModelBuilder -> Execute Sequential Spatial Pipeline.

    Executes an ordered sequence of Humboldt tools (`[{"tool": "...", "args": {...}, "save_as": "..."}]`),
    automatically storing GeoJSON results in the active @layer harness so downstream steps can reference
    `@layer_name` or `@last`.
    """
    if not isinstance(steps, (list, tuple)) or not steps:
        return _err("steps must be a non-empty list of {tool, args, save_as} objects.")
    if len(steps) > _MAX_PIPELINE_STEPS:
        return _err(f"Pipeline exceeds maximum of {_MAX_PIPELINE_STEPS} steps.")

    from humboldt_geoai.tool_registry import create_registry

    store = get_default_store()
    seed_err = _seed_initial_layers(store, initial_layers)
    if seed_err:
        return _err(seed_err)

    registry = create_registry()
    step_reports: List[Dict[str, Any]] = []
    failed_steps = 0
    last_handle: Optional[str] = None
    t_start = time.perf_counter()

    for idx, step in enumerate(steps, start=1):
        report, ok = _execute_step(registry, store, idx, step)
        step_reports.append(report)
        if report.get("layer_handle"):
            last_handle = str(report["layer_handle"])
        if not ok:
            failed_steps += 1
            if stop_on_error:
                break

    total_ms = _clean((time.perf_counter() - t_start) * 1000.0, 2)
    return json.dumps(
        {
            "operation": "run_spatial_pipeline",
            "status": "failed" if failed_steps else "completed",
            "requested_steps": len(steps),
            "executed_steps": len(step_reports),
            "failed_steps": failed_steps,
            "total_duration_ms": total_ms,
            "last_layer_handle": last_handle,
            "steps": step_reports,
        },
        indent=2,
    )


def _coords_within_wgs84(geom: Any) -> bool:
    minx, miny, maxx, maxy = geom.bounds
    if not (math.isfinite(minx) and math.isfinite(miny) and math.isfinite(maxx) and math.isfinite(maxy)):
        return False
    return is_valid_lat_lon(miny, minx) and is_valid_lat_lon(maxy, maxx)


def _winding_issues_for_polygon(poly: Any) -> List[str]:
    issues: List[str] = []
    if len(poly.exterior.coords) >= _MIN_RING_COORDS and not poly.exterior.is_ccw:
        issues.append("Exterior ring is clockwise (RFC 7946 requires counterclockwise).")
    for idx, interior in enumerate(poly.interiors):
        if len(interior.coords) >= _MIN_RING_COORDS and interior.is_ccw:
            issues.append(f"Interior hole {idx} is counterclockwise (RFC 7946 requires clockwise).")
    return issues


def _check_feature_geometry(
    geom_dict: Any,
    expected_types: Optional[Sequence[str]],
    check_wgs84: bool,
    check_winding: bool,
) -> List[str]:
    issues: List[str] = []
    if not isinstance(geom_dict, dict) or "type" not in geom_dict:
        return ["Missing or malformed geometry object."]
    try:
        geom = shape(geom_dict)
    except (ValueError, TypeError) as exc:
        return [f"Geometry parse error: {exc}"]

    if geom.is_empty:
        issues.append("Geometry is empty.")
        return issues
    if not geom.is_valid:
        issues.append(f"Invalid OGC geometry: {explain_validity(geom)}")
    if expected_types and geom.geom_type not in expected_types:
        issues.append(f"Unexpected geometry type '{geom.geom_type}' (expected {list(expected_types)}).")
    if check_wgs84 and not _coords_within_wgs84(geom):
        issues.append(
            f"Coordinates exceed WGS84 bounds (lon [-{_LON_MAX}, {_LON_MAX}], lat [-{_LAT_MAX}, {_LAT_MAX}])."
        )
    if check_winding and geom.geom_type in ("Polygon", "MultiPolygon"):
        parts = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
        for part in parts:
            issues.extend(_winding_issues_for_polygon(part))
    return issues


def _check_required_props(props: Any, req_props: Sequence[str]) -> List[str]:
    if not req_props:
        return []
    if not isinstance(props, dict):
        return [f"Missing properties dict (required: {list(req_props)})."]
    missing = [k for k in req_props if k not in props or props[k] is None]
    return [f"Missing or null required properties: {missing}"] if missing else []


def _audit_feature(
    idx: int,
    feat: Any,
    req_props: Sequence[str],
    exp_types: Sequence[str],
    flags: Tuple[bool, bool],
) -> Tuple[Optional[str], Optional[Dict[str, Any]], bool, bool]:
    if not isinstance(feat, dict):
        return None, {"feature_index": idx, "issues": ["Feature entry is not an object."]}, False, False
    geom_dict = feat.get("geometry")
    gtype = str(geom_dict["type"]) if isinstance(geom_dict, dict) and geom_dict.get("type") else None
    g_issues = _check_feature_geometry(geom_dict, exp_types, flags[0], flags[1])
    p_issues = _check_required_props(feat.get("properties"), req_props)
    all_issues = g_issues + p_issues
    has_winding = any("winding" in msg.lower() or "clockwise" in msg.lower() for msg in g_issues)
    has_ogc = any("Invalid OGC" in msg for msg in g_issues)
    finding = {"feature_index": idx, "issues": all_issues} if all_issues else None
    return gtype, finding, has_winding, has_ogc


def validate_geojson_schema(
    geojson_data: Union[str, Dict[str, Any]],
    required_properties: Optional[Sequence[str]] = None,
    expected_geometry_types: Optional[Sequence[str]] = None,
    check_wgs84_bounds: bool = True,
    check_winding_order: bool = True,
) -> str:
    """ArcGIS Equivalent: Data Reviewer -> Validate GeoJSON Schema & RFC 7946 Compliance.

    Audits a GeoJSON FeatureCollection, Feature, or Geometry for OGC geometry validity, WGS84 coordinate
    bounds, RFC 7946 right-hand-rule ring winding order, expected geometry types, and required attributes.
    """
    try:
        obj = load_geojson_input(geojson_data)
    except ValueError as exc:
        return _err(str(exc))

    root_type = obj.get("type")
    if root_type not in _GEOJSON_ROOT_TYPES:
        return _err(f"Invalid GeoJSON root type '{root_type}'.")

    features = (
        obj.get("features") if root_type == "FeatureCollection"
        else ([obj] if root_type == "Feature" else [{"type": "Feature", "geometry": obj, "properties": {}}])
    )
    if not isinstance(features, list):
        return _err("FeatureCollection 'features' must be a JSON array.")

    req_props = [str(p).strip() for p in (required_properties or []) if str(p).strip()]
    exp_types = [str(t).strip() for t in (expected_geometry_types or []) if str(t).strip()]
    findings: List[Dict[str, Any]] = []
    geom_counts: Dict[str, int] = {}
    winding_errors = 0
    invalid_ogc = 0
    flags = (bool(check_wgs84_bounds), bool(check_winding_order))

    for idx, feat in enumerate(features):
        gtype, finding, has_winding, has_ogc = _audit_feature(idx, feat, req_props, exp_types, flags)
        if gtype:
            geom_counts[gtype] = geom_counts.get(gtype, 0) + 1
        winding_errors += int(has_winding)
        invalid_ogc += int(has_ogc)
        if finding:
            findings.append(finding)

    return json.dumps(
        {
            "operation": "validate_geojson_schema",
            "rfc7946_compliant": not findings,
            "root_type": root_type,
            "feature_count": len(features),
            "valid_feature_count": len(features) - len(findings),
            "invalid_feature_count": len(findings),
            "invalid_ogc_count": invalid_ogc,
            "winding_order_issues": winding_errors,
            "geometry_type_counts": geom_counts,
            "findings": findings[:_MAX_FINDINGS],
            "findings_truncated": len(findings) > _MAX_FINDINGS,
        },
        indent=2,
    )


def register_tools(registry: Any) -> None:
    """Register workflow orchestration and GeoJSON QA/QC tools on a ToolRegistry."""
    registry.register_tool(
        name="run_spatial_pipeline",
        description=(
            "Execute an ordered multi-step GeoAI tool pipeline ({tool, args, save_as}) with automatic @layer "
            "chaining and step-by-step telemetry"
        ),
        parameters={
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "description": "Ordered list of {tool, args, save_as} objects (max 25 steps)",
                    "items": {"type": "object"},
                },
                "initial_layers": {
                    "type": "object",
                    "description": "Optional mapping of initial layer names to GeoJSON payloads",
                },
                "stop_on_error": {"type": "boolean", "default": True},
            },
            "required": ["steps"],
        },
        handler=lambda args: run_spatial_pipeline(
            args.get("steps") or [],
            args.get("initial_layers"),
            bool(args.get("stop_on_error", True)),
        ),
    )
    registry.register_tool(
        name="validate_geojson_schema",
        description=(
            "Audit GeoJSON for RFC 7946 ring winding order, OGC geometry validity, WGS84 bounds, expected geometry "
            "types, and required attributes"
        ),
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"description": "GeoJSON features, file path, or @layer handle"},
                "required_properties": {"type": "array", "items": {"type": "string"}},
                "expected_geometry_types": {"type": "array", "items": {"type": "string"}},
                "check_wgs84_bounds": {"type": "boolean", "default": True},
                "check_winding_order": {"type": "boolean", "default": True},
            },
            "required": ["geojson"],
        },
        handler=lambda args: validate_geojson_schema(
            args.get("geojson", ""),
            args.get("required_properties"),
            args.get("expected_geometry_types"),
            bool(args.get("check_wgs84_bounds", True)),
            bool(args.get("check_winding_order", True)),
        ),
    )
