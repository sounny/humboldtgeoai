"""Post-tool spatial sanity and methodology auditor for the Humboldt GeoAI harness.

Inspects successful tool outputs (JSON text and stored @layer GeoJSON) and emits
structured, actionable warnings back into the agent loop without modifying saved
@layer files or raw cache entries.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = ["AuditWarning", "audit_tool_output", "attach_audit_warnings_to_output"]

_MAX_OVERLAP_FEATURES = 250
_MAX_DOMAIN_FEATURES = 100
_MIN_UNIFORM_FEATURES = 5
_OVERLAP_MIN_RATIO = 0.01
_SMALL_POP_THRESHOLD = 500
_SMALL_DOMAIN_MIN_UNIQUE = 2
_SMALL_DOMAIN_MAX_UNIQUE = 15
_SMALL_DOMAIN_MAX_INT = 20

_GEOMETRY_MATH_TOOLS = {
    "buffer_geometry",
    "calculate_area",
    "calculate_shape_metrics",
    "spatial_overlay",
    "tabulate_intersection",
    "generate_multi_ring_buffer",
    "compute_per_capita_overlay",
}

_DOMAIN_NAME_HINTS = ("access", "status", "code", "class", "type", "zone", "desig", "cat")
_POP_FIELD_HINTS = ("pop", "pop100", "population", "residents")
_RATE_FIELD_HINTS = ("per_capita", "per_1000", "per_1k", "per_sqkm", "per_cap")
_GEOGRAPHIC_CRS_TOKENS = ("epsg:4326", "wgs84", "wgs 84", "crs84")
_SPATIAL_AUDIT_ERRORS = (ValueError, TypeError, KeyError, json.JSONDecodeError, ImportError, AttributeError)


@dataclass(frozen=True)
class AuditWarning:
    """Structured warning produced by the post-tool spatial auditor."""

    code: str
    severity: str
    message: str
    remediation: str

    def to_dict(self) -> Dict[str, str]:
        """Serialize the warning to a compact JSON-friendly dictionary."""
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "remediation": self.remediation,
        }


def _extract_geojson_candidate(
    output_text: str, layer_geojson: Optional[Dict[str, Any]]
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    parsed: Optional[Dict[str, Any]] = None
    try:
        loaded = json.loads(output_text) if output_text else None
        if isinstance(loaded, dict):
            parsed = loaded
    except (json.JSONDecodeError, TypeError):
        parsed = None

    if isinstance(layer_geojson, dict) and isinstance(layer_geojson.get("features"), list):
        return layer_geojson, parsed
    if parsed is not None and isinstance(parsed.get("features"), list):
        return parsed, parsed
    return None, parsed


def _check_geographic_crs(
    tool_name: str, args: Dict[str, Any], parsed_output: Optional[Dict[str, Any]]
) -> List[AuditWarning]:
    if tool_name not in _GEOMETRY_MATH_TOOLS:
        return []
    args_str = json.dumps(args, ensure_ascii=False).lower() if args else ""
    out_crs = ""
    if parsed_output is not None:
        props = parsed_output.get("properties") if isinstance(parsed_output.get("properties"), dict) else {}
        out_crs = str(
            parsed_output.get("crs")
            or parsed_output.get("units")
            or props.get("crs")
            or ""
        ).lower()

    has_deg_flag = (
        '"degrees"' in args_str
        or "area_deg" in (json.dumps(parsed_output, ensure_ascii=False).lower() if parsed_output else "")
        or "epsg:4326" in args_str
        or "wgs84" in args_str
    )
    if has_deg_flag or any(tok in out_crs for tok in _GEOGRAPHIC_CRS_TOKENS):
        return [
            AuditWarning(
                code="geographic_crs_area_or_buffer",
                severity="warning",
                message=f"{tool_name} appears to operate in geographic degrees (EPSG:4326/WGS84).",
                remediation="Reproject to an equal-area CRS (e.g., EPSG:5070) or local UTM before area/buffer math.",
            )
        ]
    return []


def _extract_polygon_geoms(features: Sequence[Dict[str, Any]]) -> List[Any]:
    try:
        from shapely import make_valid
        from shapely.geometry import shape
    except ImportError:
        return []

    geoms: List[Any] = []
    for feat in features[:_MAX_OVERLAP_FEATURES]:
        geom = feat.get("geometry")
        if not isinstance(geom, dict) or geom.get("type") not in ("Polygon", "MultiPolygon"):
            continue
        try:
            shp = make_valid(shape(geom))
            if not shp.is_empty and shp.area > 0:
                geoms.append(shp)
        except (ValueError, TypeError) as exc:
            logging.debug("Skipping unparseable polygon during overlap audit: %s", exc)
    return geoms


def _check_undissolved_overlap(fc: Dict[str, Any]) -> List[AuditWarning]:
    props = fc.get("properties") if isinstance(fc.get("properties"), dict) else {}
    if props.get("dissolved") is True:
        return []
    features = fc.get("features") or []
    if len(features) < 2:
        return []
    geoms = _extract_polygon_geoms(features)
    if len(geoms) < 2:
        return []

    try:
        from shapely.strtree import STRtree
    except ImportError:
        return []

    tree = STRtree(geoms)
    overlap_pairs = 0
    for idx, geom in enumerate(geoms):
        for cand_idx in tree.query(geom):
            if int(cand_idx) <= idx:
                continue
            other = geoms[int(cand_idx)]
            if not geom.intersects(other):
                continue
            min_area = min(geom.area, other.area)
            if min_area <= 0:
                continue
            if geom.intersection(other).area / min_area > _OVERLAP_MIN_RATIO:
                overlap_pairs += 1
                if overlap_pairs >= 5:
                    break
        if overlap_pairs >= 5:
            break

    if overlap_pairs == 0:
        return []
    return [
        AuditWarning(
            code="undissolved_polygon_overlap",
            severity="warning",
            message=f"Detected {overlap_pairs}+ overlapping polygon pair(s) in an undissolved layer.",
            remediation=(
                "Dissolve (unary_union) overlapping polygons before clipping "
                "or summing areas to avoid double-counting."
            ),
        )
    ]


def _is_small_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= _SMALL_DOMAIN_MAX_INT


def _check_coded_integer_domains(fc: Dict[str, Any]) -> List[AuditWarning]:
    props_meta = fc.get("properties") if isinstance(fc.get("properties"), dict) else {}
    known_domains = props_meta.get("coded_domains") if isinstance(props_meta.get("coded_domains"), dict) else {}
    features = (fc.get("features") or [])[:_MAX_DOMAIN_FEATURES]
    if len(features) < 2:
        return []

    sample_keys = set()
    for feat in features:
        fprops = feat.get("properties") or {}
        if isinstance(fprops, dict):
            sample_keys.update(fprops.keys())

    flagged: List[str] = []
    for key in sorted(sample_keys):
        kl = key.lower()
        if not any(h in kl for h in _DOMAIN_NAME_HINTS):
            continue
        if f"{key}_label" in sample_keys or key in known_domains:
            continue
        vals = [
            (feat.get("properties") or {}).get(key)
            for feat in features
            if (feat.get("properties") or {}).get(key) is not None
        ]
        if not vals:
            continue
        if all(_is_small_int(v) for v in vals):
            uniq = set(vals)
            if _SMALL_DOMAIN_MIN_UNIQUE <= len(uniq) <= _SMALL_DOMAIN_MAX_UNIQUE:
                flagged.append(f"{key} ({sorted(uniq)})")

    if not flagged:
        return []
    return [
        AuditWarning(
            code="coded_integer_domain",
            severity="warning",
            message=f"Possible undecoded integer domain field(s): {', '.join(flagged[:4])}.",
            remediation=(
                "Inspect service metadata (?f=pjson codedValue domain) "
                "before filtering or aggregating integer codes."
            ),
        )
    ]


def _check_small_denominators(fc: Dict[str, Any]) -> List[AuditWarning]:
    features = fc.get("features") or []
    affected = 0
    for feat in features:
        fprops = feat.get("properties") or {}
        if not isinstance(fprops, dict):
            continue
        pop_val: Optional[float] = None
        has_rate = False
        for key, val in fprops.items():
            kl = key.lower()
            if pop_val is None and any(h == kl or h in kl for h in _POP_FIELD_HINTS):
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    pop_val = float(val)
            if any(h in kl for h in _RATE_FIELD_HINTS):
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    has_rate = True
        if pop_val is not None and 0 < pop_val < _SMALL_POP_THRESHOLD and has_rate:
            affected += 1

    if affected == 0:
        return []
    return [
        AuditWarning(
            code="small_denominator_per_capita",
            severity="warning",
            message=f"{affected} feature(s) report per-capita rates with population < {_SMALL_POP_THRESHOLD}.",
            remediation=(
                "Exclude or flag low-population units (<500 residents) "
                "so small denominators do not distort rankings."
            ),
        )
    ]


def _collect_first_xy(coords: Any, out: List[Tuple[float, float]]) -> None:
    if len(out) >= 12 or not isinstance(coords, list):
        return
    if len(coords) >= 2 and isinstance(coords[0], (int, float)) and isinstance(coords[1], (int, float)):
        out.append((float(coords[0]), float(coords[1])))
        return
    for item in coords[:4]:
        _collect_first_xy(item, out)


def _check_geometry_and_uniform_fields(fc: Dict[str, Any]) -> List[AuditWarning]:
    warnings: List[AuditWarning] = []
    features = fc.get("features") or []
    null_geoms = 0
    oob_coords = 0
    for feat in features:
        geom = feat.get("geometry")
        if not isinstance(geom, dict) or not geom.get("coordinates"):
            null_geoms += 1
            continue
        pts: List[Tuple[float, float]] = []
        _collect_first_xy(geom.get("coordinates"), pts)
        if any(abs(x) > 180.0 or abs(y) > 90.0 for x, y in pts):
            oob_coords += 1

    if null_geoms or oob_coords:
        warnings.append(
            AuditWarning(
                code="invalid_geometry_or_bounds",
                severity="warning",
                message=f"Found {null_geoms} null/empty geometry(ies) and {oob_coords} out-of-WGS84-bounds feature(s).",
                remediation="Drop or repair null geometries and ensure RFC 7946 outputs are reprojected to EPSG:4326.",
            )
        )

    if len(features) >= _MIN_UNIFORM_FEATURES:
        keys: List[str] = []
        for feat in features[:_MAX_DOMAIN_FEATURES]:
            for k in (feat.get("properties") or {}):
                if k not in keys:
                    keys.append(k)
        uniform_cols: List[str] = []
        for k in keys:
            vals = [(feat.get("properties") or {}).get(k) for feat in features]
            if all(v is None or v == "" for v in vals):
                uniform_cols.append(f"{k}=null")
            elif all(isinstance(v, (int, float)) and not isinstance(v, bool) and v == 0 for v in vals):
                uniform_cols.append(f"{k}=0")
        if uniform_cols:
            warnings.append(
                AuditWarning(
                    code="uniform_null_or_zero_field",
                    severity="info",
                    message=(
                        f"Uniformly empty/zero column(s) across {len(features)} features: "
                        f"{', '.join(uniform_cols[:5])}."
                    ),
                    remediation="Verify upstream filter, join key, or field name before summarizing these columns.",
                )
            )
    return warnings


def audit_tool_output(
    tool_name: str,
    args: Dict[str, Any],
    output_text: str,
    layer_geojson: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Inspect a tool's output and return structured spatial sanity warnings."""
    found: List[AuditWarning] = []
    try:
        fc, parsed = _extract_geojson_candidate(output_text, layer_geojson)
        found.extend(_check_geographic_crs(tool_name, args or {}, parsed))
        if fc is not None:
            found.extend(_check_undissolved_overlap(fc))
            found.extend(_check_coded_integer_domains(fc))
            found.extend(_check_small_denominators(fc))
            found.extend(_check_geometry_and_uniform_fields(fc))
    except _SPATIAL_AUDIT_ERRORS as exc:
        logging.debug("Spatial auditor skipped check on %s: %s", tool_name, exc)
    return [w.to_dict() for w in found]


def attach_audit_warnings_to_output(
    output_text: str, warnings: Sequence[Dict[str, Any]], char_limit: int
) -> str:
    """Attach structured warnings to the LLM-facing output string without exceeding char_limit."""
    if not warnings:
        return output_text[:char_limit]
    compact_warnings = list(warnings[:6])
    try:
        parsed = json.loads(output_text) if output_text else None
        if isinstance(parsed, dict):
            parsed["_spatial_audit_warnings"] = compact_warnings
            rendered = json.dumps(parsed, ensure_ascii=False)
            if len(rendered) <= char_limit:
                return rendered
            warn_suffix = json.dumps({"_spatial_audit_warnings": compact_warnings}, ensure_ascii=False)
            room = max(0, char_limit - len(warn_suffix) - 24)
            return output_text[:room] + "\n" + warn_suffix
    except (json.JSONDecodeError, TypeError) as exc:
        logging.debug("Non-JSON tool output in spatial auditor (%s)", exc)

    lines = [
        f"[SPATIAL AUDIT WARNING:{w.get('code')}] {w.get('message')} Hint: {w.get('remediation')}"
        for w in compact_warnings
    ]
    suffix = "\n" + "\n".join(lines)
    room = max(0, char_limit - len(suffix))
    return output_text[:room] + suffix
