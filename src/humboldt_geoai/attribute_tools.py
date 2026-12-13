"""Attribute Table Toolbox.

Open-standards equivalents of core ArcGIS Data Management and Statistics attribute tools:
- summarize_attributes: Summary Statistics / Frequency (group-by statistics over feature attributes).
- calculate_field: Calculate Field with a safe vectorized expression engine (no eval/exec).
- attribute_join: Add Join / Join Field (tabular records onto features by key, with match diagnostics).

Outputs derive only from caller-supplied features and tables. Nothing is fabricated.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from pyproj import Geod
from shapely.geometry import shape

from humboldt_geoai.safe_expression import evaluate_expression, expression_names
from humboldt_geoai.tool_common import (
    error_json as _err,
    features_of as _features_of,
    geodesic_polygon_area_m2 as _geodesic_polygon_area_m2,
    json_safe as _json_safe,
    round_or_none as _clean,
    to_float as _to_float,
)
from humboldt_geoai.validation import load_geojson_input

__all__ = ["summarize_attributes", "calculate_field", "attribute_join"]

_METERS_PER_KM = 1000.0
_SQ_METERS_PER_SQ_KM = 1_000_000.0
_MIN_SAMPLE_STD = 2
_MAX_GROUPS = 2000
_MAX_FIELD_NAME_LEN = 64
_MAX_UNMATCHED_REPORT = 20
_QUARTILE_LOW = 25.0
_QUARTILE_HIGH = 75.0
_GEOMETRY_VARS = ("_area_km2", "_length_km", "_centroid_lon", "_centroid_lat")
_DEFAULT_STATS = ("count", "sum", "mean", "median", "min", "max", "std")
_TABLE_ROW_KEYS = ("rows", "data", "records", "results")


# ---------------------------------------------------------------------------
# summarize_attributes
# ---------------------------------------------------------------------------


def _stat_sum(a: np.ndarray) -> float:
    return float(np.sum(a))


def _stat_mean(a: np.ndarray) -> float:
    return float(np.mean(a))


def _stat_median(a: np.ndarray) -> float:
    return float(np.median(a))


def _stat_min(a: np.ndarray) -> float:
    return float(np.min(a))


def _stat_max(a: np.ndarray) -> float:
    return float(np.max(a))


def _stat_range(a: np.ndarray) -> float:
    return float(np.max(a) - np.min(a))


def _stat_std(a: np.ndarray) -> Optional[float]:
    return float(np.std(a, ddof=1)) if a.size >= _MIN_SAMPLE_STD else None


def _stat_variance(a: np.ndarray) -> Optional[float]:
    return float(np.var(a, ddof=1)) if a.size >= _MIN_SAMPLE_STD else None


def _stat_q1(a: np.ndarray) -> float:
    return float(np.percentile(a, _QUARTILE_LOW))


def _stat_q3(a: np.ndarray) -> float:
    return float(np.percentile(a, _QUARTILE_HIGH))


_STAT_FUNCS: Dict[str, Callable[[np.ndarray], Optional[float]]] = {
    "sum": _stat_sum,
    "mean": _stat_mean,
    "median": _stat_median,
    "min": _stat_min,
    "max": _stat_max,
    "range": _stat_range,
    "std": _stat_std,
    "variance": _stat_variance,
    "q1": _stat_q1,
    "q3": _stat_q3,
}
_ALL_STATS = ("count", "null_count", "unique") + tuple(_STAT_FUNCS)


def _field_stats(raw: Sequence[Any], stats: Sequence[str]) -> Dict[str, Any]:
    nums = np.array([n for n in (_to_float(v) for v in raw) if n is not None], dtype=float)
    out: Dict[str, Any] = {}
    for name in stats:
        if name == "count":
            out[name] = int(nums.size)
        elif name == "null_count":
            out[name] = int(len(raw) - nums.size)
        elif name == "unique":
            out[name] = len({str(v) for v in raw if v is not None})
        elif nums.size:
            value = _STAT_FUNCS[name](nums)
            out[name] = _clean(value) if value is not None else None
        else:
            out[name] = None
    return out


def _group_sort_key(item: Tuple[Any, List[Dict[str, Any]]]) -> Tuple[int, Any]:
    key = item[0]
    num = _to_float(key)
    return (0, num) if num is not None else (1, str(key))


def _normalize_name_list(value: Union[str, Sequence[str], None]) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [p.strip() for p in value.split(",") if p.strip()]
    return [str(p).strip() for p in value if str(p).strip()]


def _check_summary_args(
    field_list: List[str], group_by: Optional[str], stat_list: List[str], sort_by: str
) -> Optional[str]:
    bad = [s for s in stat_list if s not in _ALL_STATS]
    if bad:
        return f"Unsupported statistics {bad}. Use any of: {', '.join(_ALL_STATS)}."
    if sort_by not in ("key", "count"):
        return "sort_groups_by must be 'key' or 'count'."
    if not field_list and not group_by:
        return "Provide `fields` (numeric statistics) and/or `group_by` (frequency table)."
    return None


def _group_properties(props_list: Sequence[Dict[str, Any]], group_by: Optional[str]) -> Dict[Any, List[Dict[str, Any]]]:
    groups: Dict[Any, List[Dict[str, Any]]] = {}
    for props in props_list:
        key = _json_safe(props.get(group_by)) if group_by else "__all__"
        groups.setdefault(key, []).append(props)
    return groups


def _count_sort_key(item: Tuple[Any, List[Dict[str, Any]]]) -> Tuple[int, str]:
    return (-len(item[1]), str(item[0]))


def _summary_rows(
    ordered: Sequence[Tuple[Any, List[Dict[str, Any]]]], field_list: List[str], stat_list: List[str]
) -> List[Dict[str, Any]]:
    rows = []
    for key, members in ordered:
        row: Dict[str, Any] = {"group": None if key == "__all__" else key, "count": len(members)}
        if field_list:
            row["fields"] = {f: _field_stats([m.get(f) for m in members], stat_list) for f in field_list}
        rows.append(row)
    return rows


def summarize_attributes(
    geojson_data: Union[str, Dict[str, Any]],
    fields: Union[str, Sequence[str], None] = None,
    group_by: Optional[str] = None,
    statistics: Union[str, Sequence[str], None] = None,
    sort_groups_by: str = "key",
    include_overall: bool = True,
) -> str:
    """ArcGIS Equivalent: Analysis Tools -> Statistics -> Summary Statistics / Frequency.

    Computes per-group (or overall) statistics of numeric attribute fields. Non-numeric or missing values are
    excluded from numeric statistics and reported. `std`/`variance` use the sample estimator (ddof=1).
    With no `fields`, returns a frequency table of `group_by` values.
    """
    field_list = _normalize_name_list(fields)
    stat_list = _normalize_name_list(statistics) or list(_DEFAULT_STATS)
    problem = _check_summary_args(field_list, group_by, stat_list, sort_groups_by)
    if problem:
        return _err(problem)
    try:
        feats = _features_of(load_geojson_input(geojson_data))
    except ValueError as exc:
        return _err(str(exc))
    if not feats:
        return _err("No features found to summarize.")

    props_list = [dict(f.get("properties") or {}) for f in feats]
    known = set().union(*[set(p) for p in props_list])
    wanted = field_list + ([group_by] if group_by else [])
    missing = [name for name in wanted if name not in known]
    if missing:
        return _err(f"Unknown attribute field(s) {missing}.", available_fields=sorted(known))

    groups = _group_properties(props_list, group_by)
    if len(groups) > _MAX_GROUPS:
        return _err(f"group_by '{group_by}' produced {len(groups)} groups, exceeding the cap of {_MAX_GROUPS}.")
    ordered = sorted(groups.items(), key=_count_sort_key if sort_groups_by == "count" else _group_sort_key)
    rows = _summary_rows(ordered, field_list, stat_list)

    result: Dict[str, Any] = {
        "operation": "summarize_attributes",
        "feature_count": len(feats),
        "group_by": group_by,
        "fields": field_list,
        "statistics": stat_list,
        "group_count": len(rows),
        "groups": rows,
    }
    if include_overall and field_list and group_by:
        result["overall"] = _summary_rows([("__all__", props_list)], field_list, stat_list)[0]["fields"]
    return json.dumps(result, indent=2)


# ---------------------------------------------------------------------------
# calculate_field
# ---------------------------------------------------------------------------


def _geometry_variables(geoms: Sequence[Any], needed: Sequence[str]) -> Dict[str, np.ndarray]:
    geod = Geod(ellps="WGS84")
    out: Dict[str, np.ndarray] = {}
    for name in needed:
        values = []
        for geom in geoms:
            if geom is None or geom.is_empty:
                values.append(np.nan)
            elif name == "_area_km2":
                values.append(_geodesic_polygon_area_m2(geod, geom) / _SQ_METERS_PER_SQ_KM)
            elif name == "_length_km":
                values.append(float(geod.geometry_length(geom)) / _METERS_PER_KM)
            elif name == "_centroid_lon":
                values.append(float(geom.centroid.x))
            else:
                values.append(float(geom.centroid.y))
        out[name] = np.array(values, dtype=float)
    return out


def _numeric_column(props_list: Sequence[Dict[str, Any]], name: str) -> np.ndarray:
    values = [_to_float(p.get(name)) for p in props_list]
    return np.array([np.nan if v is None else v for v in values], dtype=float)


def _expression_variables(
    feats: Sequence[Dict[str, Any]], props_list: Sequence[Dict[str, Any]], used: Sequence[str]
) -> Tuple[Dict[str, Any], set]:
    """Build the numeric variable table for an expression, raising ValueError for unknown fields."""
    known = set().union(*[set(p) for p in props_list])
    geom_needed = [n for n in used if n in _GEOMETRY_VARS and n not in known]
    field_names = [n for n in used if n not in geom_needed]
    unknown = sorted(n for n in field_names if n not in known)
    if unknown:
        raise ValueError(
            f"Expression references unknown field(s) {unknown}. Available fields: {sorted(known)}; "
            f"geometry variables: {list(_GEOMETRY_VARS)}."
        )
    variables: Dict[str, Any] = {n: _numeric_column(props_list, n) for n in field_names}
    geoms = [shape(f["geometry"]) if f.get("geometry") else None for f in feats]
    variables.update(_geometry_variables(geoms, geom_needed))
    return variables or {"_n": np.zeros(len(feats))}, known


def calculate_field(
    geojson_data: Union[str, Dict[str, Any]],
    expression: str,
    output_field: str,
    skip_invalid: bool = True,
) -> str:
    """ArcGIS Equivalent: Data Management Tools -> Fields -> Calculate Field.

    Evaluates a safe arithmetic expression per feature and writes it to `output_field`. Reference numeric
    attributes by name (e.g. `population / _area_km2`). Geometry variables: `_area_km2` (geodesic),
    `_length_km` (geodesic), `_centroid_lon`, `_centroid_lat`. Functions: abs, sqrt, exp, log, log10, log2, sin,
    cos, tan, arcsin, arccos, arctan, arctan2, radians, degrees, floor, ceil, round, minimum, maximum, clip, where,
    isnan, sign.
    Operators: + - * / // % **, comparisons, and/or/not, and `a if cond else b`. Division by zero yields null.
    """
    name = (output_field or "").strip()
    if not name or len(name) > _MAX_FIELD_NAME_LEN or not name.isprintable():
        return _err(f"output_field must be 1-{_MAX_FIELD_NAME_LEN} printable characters.")
    try:
        used = expression_names(expression)
        feats = _features_of(load_geojson_input(geojson_data))
        if not feats:
            return _err("No features found.")
        props_list = [dict(f.get("properties") or {}) for f in feats]
        variables, known = _expression_variables(feats, props_list, sorted(used))
        values = np.broadcast_to(evaluate_expression(expression, variables), (len(feats),))
    except ValueError as exc:
        return _err(str(exc))

    out_features = []
    for feat, props, val in zip(feats, props_list, values):
        new_props = dict(props)
        new_props[name] = float(val) if math.isfinite(float(val)) else None
        out_features.append({"type": "Feature", "geometry": feat.get("geometry"), "properties": new_props})
    finite = values[np.isfinite(values)]
    if not finite.size and not skip_invalid:
        return _err("Expression produced no finite values for any feature.")
    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": out_features,
            "properties": {
                "operation": "calculate_field",
                "expression": expression.strip(),
                "output_field": name,
                "overwrote_existing": name in known,
                "feature_count": len(feats),
                "computed_count": int(finite.size),
                "null_count": int(values.size - finite.size),
                "min": _clean(np.min(finite)) if finite.size else None,
                "max": _clean(np.max(finite)) if finite.size else None,
                "mean": _clean(np.mean(finite)) if finite.size else None,
            },
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# attribute_join
# ---------------------------------------------------------------------------


def _norm_key(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, bool):
        return str(value).casefold()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip().casefold() or None


def _rows_from_parsed(parsed: Any) -> List[Dict[str, Any]]:
    if isinstance(parsed, dict):
        for key in _TABLE_ROW_KEYS:
            if isinstance(parsed.get(key), list):
                parsed = parsed[key]
                break
        else:
            if parsed.get("type") == "FeatureCollection":
                parsed = [dict(f.get("properties") or {}) for f in parsed.get("features", []) if isinstance(f, dict)]
    if not isinstance(parsed, list) or not all(isinstance(r, dict) for r in parsed):
        raise ValueError("table must be a list of record objects, an object with a 'rows' list, or CSV text.")
    return parsed


def _load_table(table: Any) -> List[Dict[str, Any]]:
    if isinstance(table, (list, dict)):
        return _rows_from_parsed(table)
    if not isinstance(table, str) or not table.strip():
        raise ValueError("table is empty.")
    text = table.strip()
    if not text.startswith(("[", "{")) and "\n" not in text and os.path.isfile(text):
        with open(text, "r", encoding="utf-8") as handle:
            text = handle.read().strip()
    if text.startswith(("[", "{")):
        try:
            return _rows_from_parsed(json.loads(text))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid table JSON: {exc}") from exc
    return [dict(row) for row in csv.DictReader(io.StringIO(text))]


def _index_table(
    rows: Sequence[Dict[str, Any]], table_key: str, on_duplicate: str
) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    index: Dict[str, Dict[str, Any]] = {}
    duplicates: List[str] = []
    for row in rows:
        key = _norm_key(row.get(table_key))
        if key is None:
            continue
        if key in index:
            duplicates.append(key)
            if on_duplicate == "error":
                raise ValueError(f"Duplicate join key '{key}' in table. Use on_duplicate='first' or 'last'.")
            if on_duplicate == "first":
                continue
        index[key] = row
    return index, sorted(set(duplicates))


def _merge_row(
    props: Dict[str, Any], row: Dict[str, Any], skip: str, prefix: str, fields: Optional[List[str]]
) -> Tuple[Dict[str, Any], List[str]]:
    merged = dict(props)
    renamed: List[str] = []
    for field, value in row.items():
        if field == skip or (fields and field not in fields):
            continue
        out_name = f"{prefix}{field}"
        if out_name in merged:
            out_name = f"{out_name}_joined"
            renamed.append(field)
        merged[out_name] = _json_safe(value)
    return merged, renamed


def _join_features(
    feats: Sequence[Dict[str, Any]],
    index: Dict[str, Dict[str, Any]],
    features_key: str,
    table_key: str,
    join_type: str,
    prefix: str,
    fields: Optional[List[str]],
) -> Tuple[List[Dict[str, Any]], List[Any], set, set]:
    """Join indexed table rows onto features; returns (features, unmatched keys, used keys, renamed fields)."""
    used_keys: set = set()
    renamed_all: set = set()
    out_features: List[Dict[str, Any]] = []
    unmatched: List[Any] = []
    for feat in feats:
        props = dict(feat.get("properties") or {})
        key = _norm_key(props.get(features_key))
        row = index.get(key) if key is not None else None
        if row is None:
            unmatched.append(props.get(features_key))
            if join_type == "left":
                out_features.append({"type": "Feature", "geometry": feat.get("geometry"), "properties": props})
            continue
        used_keys.add(key)
        merged, renamed = _merge_row(props, row, table_key, prefix, fields)
        renamed_all.update(renamed)
        out_features.append({"type": "Feature", "geometry": feat.get("geometry"), "properties": merged})
    return out_features, unmatched, used_keys, renamed_all


def attribute_join(
    geojson_data: Union[str, Dict[str, Any]],
    table: Any,
    features_key: str,
    table_key: str,
    join_type: str = "left",
    table_fields: Union[str, Sequence[str], None] = None,
    on_duplicate: str = "error",
    prefix: str = "",
) -> str:
    """ArcGIS Equivalent: Data Management Tools -> Joins and Relates -> Add Join / Join Field.

    Joins tabular records onto features by key. Keys match case-insensitively after trimming; `250` equals "250".
    `table` may be a list of records, a JSON object with a 'rows' list (e.g. query_world_bank_indicator output),
    CSV text, or a path to a CSV/JSON file. Existing feature attributes are never overwritten: a clashing joined
    field is written as `<name>_joined`. Returns match diagnostics on both sides.
    """
    jtype = (join_type or "left").strip().lower()
    if jtype not in ("left", "inner"):
        return _err("join_type must be 'left' or 'inner'.")
    if on_duplicate not in ("error", "first", "last"):
        return _err("on_duplicate must be 'error', 'first', or 'last'.")
    if not features_key or not table_key:
        return _err("features_key and table_key are required.")
    try:
        feats = _features_of(load_geojson_input(geojson_data))
        rows = _load_table(table)
        index, duplicates = _index_table(rows, table_key, on_duplicate)
    except (ValueError, OSError, csv.Error) as exc:
        return _err(str(exc))
    if not feats:
        return _err("No features found to join onto.")
    if rows and table_key not in rows[0]:
        return _err(f"table_key '{table_key}' not found in table.", table_fields=sorted(rows[0]))

    out_features, unmatched, used_keys, renamed_all = _join_features(
        feats, index, features_key, table_key, jtype, prefix, _normalize_name_list(table_fields) or None
    )
    return json.dumps(
        {
            "type": "FeatureCollection",
            "features": out_features,
            "properties": {
                "operation": "attribute_join",
                "join_type": jtype,
                "features_key": features_key,
                "table_key": table_key,
                "input_feature_count": len(feats),
                "output_feature_count": len(out_features),
                "matched_features": len(feats) - len(unmatched),
                "unmatched_features": len(unmatched),
                "unmatched_feature_keys_sample": [_json_safe(k) for k in unmatched[:_MAX_UNMATCHED_REPORT]],
                "table_row_count": len(rows),
                "unmatched_table_rows": len(index) - len(used_keys),
                "duplicate_table_keys": duplicates[:_MAX_UNMATCHED_REPORT],
                "renamed_fields": sorted(renamed_all),
            },
        },
        indent=2,
    )


def register_tools(registry: Any) -> None:
    """Register this toolbox's tools on a ToolRegistry."""
    registry.register_tool(
        name="summarize_attributes",
        description=(
            "Group-by summary statistics or frequency table of feature attributes "
            "(count, sum, mean, median, min, max, range, std, variance, quartiles, unique)"
        ),
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"description": "GeoJSON features, file path, or @layer handle"},
                "fields": {"description": "Numeric attribute field(s): array or comma-separated string"},
                "group_by": {"type": "string", "description": "Attribute field to group by (omit for overall stats)"},
                "statistics": {"description": "Statistics to compute (default count,sum,mean,median,min,max,std)"},
                "sort_groups_by": {"type": "string", "enum": ["key", "count"], "default": "key"},
                "include_overall": {"type": "boolean", "default": True},
            },
            "required": ["geojson"],
        },
        handler=lambda args: summarize_attributes(
            args.get("geojson", ""),
            args.get("fields"),
            args.get("group_by"),
            args.get("statistics"),
            str(args.get("sort_groups_by", "key")),
            bool(args.get("include_overall", True)),
        ),
    )
    registry.register_tool(
        name="calculate_field",
        description=(
            "Compute a new attribute from a safe arithmetic expression over numeric fields and geodesic geometry "
            "variables (_area_km2, _length_km, _centroid_lon, _centroid_lat)"
        ),
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"description": "GeoJSON features, file path, or @layer handle"},
                "expression": {"type": "string", "description": "e.g. 'population / _area_km2' or 'sqrt(a*a + b*b)'"},
                "output_field": {"type": "string", "description": "Name of the attribute to create or overwrite"},
                "skip_invalid": {"type": "boolean", "default": True},
            },
            "required": ["geojson", "expression", "output_field"],
        },
        handler=lambda args: calculate_field(
            args.get("geojson", ""),
            str(args.get("expression", "")),
            str(args.get("output_field", "")),
            bool(args.get("skip_invalid", True)),
        ),
    )
    registry.register_tool(
        name="attribute_join",
        description=(
            "Join tabular records (list, JSON rows, CSV text, or file) onto features by key with match diagnostics"
        ),
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"description": "GeoJSON features, file path, or @layer handle"},
                "table": {"description": "Records: array of objects, {rows:[...]}, CSV text, or file path"},
                "features_key": {"type": "string", "description": "Feature attribute holding the join key"},
                "table_key": {"type": "string", "description": "Table column holding the join key"},
                "join_type": {"type": "string", "enum": ["left", "inner"], "default": "left"},
                "table_fields": {"description": "Table columns to bring over (default all)"},
                "on_duplicate": {"type": "string", "enum": ["error", "first", "last"], "default": "error"},
                "prefix": {"type": "string", "default": ""},
            },
            "required": ["geojson", "table", "features_key", "table_key"],
        },
        handler=lambda args: attribute_join(
            args.get("geojson", ""),
            args.get("table"),
            str(args.get("features_key", "")),
            str(args.get("table_key", "")),
            str(args.get("join_type", "left")),
            args.get("table_fields"),
            str(args.get("on_duplicate", "error")),
            str(args.get("prefix", "")),
        ),
    )
