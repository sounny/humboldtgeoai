"""Self-improving GeoAI agent harness: schema normalization, knowledge-backed routing, coercion/repair, and cache."""

from __future__ import annotations

import difflib
import json
import logging
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

import requests

from humboldt_geoai.geo_cache import ToolResponseCache, is_cacheable_tool
from humboldt_geoai.layer_store import LayerStore, get_default_store, is_geojson_layer_payload
from humboldt_geoai.llm_clients import estimate_cost_usd, extract_token_usage
from humboldt_geoai.spatial_auditor import attach_audit_warnings_to_output, audit_tool_output

DEFAULT_KNOWLEDGE_PATH = Path(__file__).resolve().parent / "data" / "harness_knowledge.json"
_DEFAULT_TOP_K = 12
_DEFAULT_MAX_STEPS = 6
_DEFAULT_MISSION_MAX_STEPS = 12
_DISCOVER_LIMIT_DEFAULT = 8
_MAX_DISCOVER_LIMIT = 25
_RETRY_LIMIT = 3
_RETRY_BASE_SEC = 0.75
_TIMEOUT_SEC = 60
_CHARS_PER_TOKEN = 4
_TOOL_MSG_CHAR_LIMIT = 6000
_DEFAULT_CONTEXT_CHAR_BUDGET = 32000
_DEFAULT_MAX_CONTEXT_MESSAGES = 40
_REPEAT_ERROR_GUIDE_COUNT = 2
_REPEAT_ERROR_HALT_COUNT = 3
_SUGGESTION_CUTOFF = 0.45
_BM25_K1 = 1.4
_BM25_B = 0.55
_COOLDOWN_STATUSES = {429, 500, 502, 503, 504}
_HTTP_CLIENT_ERROR = 400
_MIN_QUERY_TOKEN_LEN = 2
_MAX_LAYER_CONTEXT_ITEMS = 8

_TYPE_HINTS: Dict[str, str] = {
    "geojson": "string", "geojson_data": "string", "layer_a": "string", "layer_b": "string",
    "input_geojson": "string", "near_geojson": "string", "demand_geojson": "string",
    "supply_geojson": "string", "centers_geojson": "string", "target_geojson": "string",
    "clip_geojson": "string", "join_geojson": "string", "layer_name": "string", "value": "string",
    "locations": "array", "coordinates": "array", "points": "array", "bands": "array",
    "steps": "array", "values": "array", "dates": "array", "records": "array",
    "initial_layers": "object", "weights": "object", "options": "object",
}

_PARAM_DESCRIPTIONS: Dict[str, str] = {
    "geojson": "GeoJSON FeatureCollection/Feature string, file path, or @layer handle",
    "layer_a": "Primary input layer as GeoJSON, file path, or @layer handle",
    "layer_b": "Secondary overlay/join layer as GeoJSON, file path, or @layer handle",
    "input_geojson": "Input GeoJSON, file path, or @layer handle",
    "near_geojson": "Candidate target GeoJSON, file path, or @layer handle",
    "cap_style": "Buffer end-cap geometry style ('round', 'flat', or 'square')",
    "quad_segs": "Number of segments used to approximate a quarter-circle arc",
    "operation": "Spatial or coordinate operation mode to execute",
    "predicate": "OGC spatial predicate (intersects, within, contains, overlaps)",
    "shape_type": "Tessellation cell geometry shape ('hexagon', 'square', or 'triangle')",
    "src_epsg": "Source EPSG CRS integer code", "dst_epsg": "Target EPSG CRS integer code",
    "lat": "Latitude in WGS84 decimal degrees", "lon": "Longitude in WGS84 decimal degrees",
    "latitude": "Latitude in WGS84 decimal degrees", "longitude": "Longitude in WGS84 decimal degrees",
    "lat1": "Origin latitude in decimal degrees", "lon1": "Origin longitude in decimal degrees",
    "lat2": "Destination latitude in decimal degrees", "lon2": "Destination longitude in decimal degrees",
    "confidence_level": "Statistical confidence level ('1sd', '2sd', or '3sd')",
    "bandwidth_km": "Kernel or regression bandwidth in km", "grid_size": "Grid resolution along longest axis",
    "min_samples": "Minimum neighbors for core cluster", "cell_size_meters": "Raster cell spacing in meters",
    "distance_meters": "Distance or radius in meters", "value_field": "Numeric feature property name",
    "group_field": "Grouping attribute field name", "locations": "List of coordinates or location inputs",
    "value": "Filter comparison value matched against target field",
}


def load_harness_knowledge(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load persisted synonyms, learned per-tool keywords, boost rules, and parameter aliases."""
    target = Path(path) if path else DEFAULT_KNOWLEDGE_PATH
    empty: Dict[str, Any] = {"version": 1, "synonyms": {}, "tool_keywords": {}, "boost_rules": [], "param_aliases": {}}
    if not target.is_file():
        return empty
    try:
        loaded = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            return empty
        for key, default_val in empty.items():
            if key not in loaded:
                loaded[key] = default_val
        return loaded
    except (OSError, json.JSONDecodeError) as exc:
        logging.debug("Unable to read harness knowledge %s: %s", target, exc)
        return empty


def _json_type_of_value(val: Any) -> Optional[str]:
    if isinstance(val, bool):
        return "boolean"
    if isinstance(val, int):
        return "integer"
    if isinstance(val, float):
        return "number"
    if isinstance(val, list):
        return "array"
    if isinstance(val, dict):
        return "object"
    return None


def _infer_param_type(pname: str, spec: Dict[str, Any]) -> str:
    if spec.get("type"):
        return str(spec["type"])
    enum_vals = spec.get("enum")
    if isinstance(enum_vals, list) and enum_vals:
        return _json_type_of_value(enum_vals[0]) or "string"
    if spec.get("default") is not None:
        inferred = _json_type_of_value(spec["default"])
        if inferred:
            return inferred
    if pname in _TYPE_HINTS:
        return _TYPE_HINTS[pname]
    if "geojson" in pname or pname.endswith("_field"):
        return "string"
    if "items" in spec:
        return "array"
    return "string"


def _infer_param_description(tool_name: str, pname: str, spec: Dict[str, Any]) -> str:
    existing = str(spec.get("description") or "").strip()
    if existing:
        return existing
    if pname in _PARAM_DESCRIPTIONS:
        return _PARAM_DESCRIPTIONS[pname]
    label = pname.replace("_", " ")
    enum_vals = spec.get("enum")
    if isinstance(enum_vals, list) and enum_vals:
        opts = ", ".join(str(v) for v in enum_vals)
        return f"{label.capitalize()} option for {tool_name} ({opts})"
    if "geojson" in pname:
        return "Input GeoJSON string, file path, or @layer handle"
    if "default" in spec and spec.get("default") is not None:
        return f"{label.capitalize()} for {tool_name} (default: {spec['default']})"
    return f"{label.capitalize()} for {tool_name}"


def normalize_parameters_schema(tool_name: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
    """Return a clean JSON Schema copy where every property has an explicit type and description."""
    normalized = dict(parameters or {})
    if not normalized.get("type"):
        normalized["type"] = "object"
    raw_props = normalized.get("properties")
    props = dict(raw_props) if isinstance(raw_props, dict) else {}
    fixed_props: Dict[str, Any] = {}
    for pname, raw_spec in props.items():
        spec = dict(raw_spec) if isinstance(raw_spec, dict) else {}
        spec["type"] = _infer_param_type(pname, spec)
        spec["description"] = _infer_param_description(tool_name, pname, spec)
        fixed_props[pname] = spec
    normalized["properties"] = fixed_props
    return normalized


def _tokenize(text: str) -> List[str]:
    return [tok for tok in re.split(r"[^a-z0-9@*]+", text.lower()) if len(tok) >= _MIN_QUERY_TOKEN_LEN]


def _expand_tool_tokens(
    tool: Any,
    synonyms: Dict[str, Sequence[str]],
    learned_keywords: Sequence[str],
) -> List[str]:
    name_parts = _tokenize(tool.name.replace("_", " "))
    desc_parts = _tokenize(tool.description)
    props = (tool.parameters or {}).get("properties") or {}
    param_parts: List[str] = []
    for pname, spec in props.items():
        param_parts.extend(_tokenize(pname.replace("_", " ")))
        param_parts.extend(_tokenize(str(spec.get("description") or "")))
    syn_parts: List[str] = []
    for key, extras in synonyms.items():
        if key in name_parts or key in desc_parts:
            syn_parts.extend(extras)
    learned_parts: List[str] = []
    for kw in learned_keywords:
        learned_parts.extend(_tokenize(str(kw)))
    return name_parts * 3 + learned_parts * 4 + syn_parts * 2 + desc_parts + param_parts


class ToolRouter:
    """BM25 + learned-keyword + domain-synonym tool selector reducing schema bloat."""

    def __init__(self, registry: Any, knowledge: Optional[Dict[str, Any]] = None) -> None:
        self._registry = registry
        self._knowledge = knowledge if knowledge is not None else load_harness_knowledge()
        self._synonyms: Dict[str, Sequence[str]] = self._knowledge.get("synonyms") or {}
        self._tool_keywords: Dict[str, Sequence[str]] = self._knowledge.get("tool_keywords") or {}
        self._boost_rules: List[Dict[str, Any]] = list(self._knowledge.get("boost_rules") or [])
        self._docs: Dict[str, List[str]] = {}
        self._df: Dict[str, int] = {}
        self._avg_len = 1.0
        self._build_index()

    def _build_index(self) -> None:
        total_len = 0
        for name in self._registry.list_tool_names():
            tool = self._registry.get_tool(name)
            if not tool:
                continue
            tokens = _expand_tool_tokens(tool, self._synonyms, self._tool_keywords.get(name) or ())
            self._docs[name] = tokens
            total_len += len(tokens)
            for tok in set(tokens):
                self._df[tok] = self._df.get(tok, 0) + 1
        if self._docs:
            self._avg_len = total_len / len(self._docs)

    def _domain_boost(self, name: str, q_lower: str) -> float:
        boost = 8.0 if name in q_lower else 0.0
        for rule in self._boost_rules:
            if rule.get("tool") != name:
                continue
            pos_pat = rule.get("pattern")
            neg_pat = rule.get("exclude")
            if pos_pat and re.search(pos_pat, q_lower):
                if not neg_pat or not re.search(neg_pat, q_lower):
                    boost += float(rule.get("weight", 0.0))
        return boost

    def _score_tool(self, name: str, q_tokens: Sequence[str], query_lower: str) -> float:
        tokens = self._docs.get(name, [])
        if not tokens:
            return 0.0
        tf: Dict[str, int] = {}
        for tok in tokens:
            tf[tok] = tf.get(tok, 0) + 1
        n_docs = max(1, len(self._docs))
        dl_norm = 1.0 - _BM25_B + _BM25_B * (len(tokens) / self._avg_len)
        score = 0.0
        for qt in set(q_tokens):
            if qt not in tf:
                continue
            df_val = self._df.get(qt, 0)
            idf = math.log(1.0 + (n_docs - df_val + 0.5) / (df_val + 0.5))
            freq = tf[qt]
            score += idf * ((freq * (_BM25_K1 + 1.0)) / (freq + _BM25_K1 * dl_norm))
        return score + self._domain_boost(name, query_lower)

    def score_tools(self, query: str) -> List[Tuple[float, Any]]:
        """Return every registered tool with its routing score, best first."""
        q_tokens = _tokenize(query)
        q_lower = (query or "").lower()
        scored: List[Tuple[float, Any]] = []
        for name in self._registry.list_tool_names():
            tool = self._registry.get_tool(name)
            if not tool:
                continue
            scored.append((self._score_tool(name, q_tokens, q_lower), tool))
        scored.sort(key=lambda item: (-item[0], item[1].name))
        return scored

    def top_score(self, query: str) -> float:
        """Routing score of the best matching tool (0.0 when nothing matches)."""
        scored = self.score_tools(query)
        return scored[0][0] if scored else 0.0

    def select_tools(
        self,
        query: str,
        top_k: int = _DEFAULT_TOP_K,
        pinned: Optional[Iterable[str]] = None,
    ) -> List[Any]:
        """Return top-K relevant ToolDefinitions plus optional pinned tool names."""
        scored = self.score_tools(query)

        selected: List[Any] = []
        seen: Set[str] = set()
        limit = max(1, int(top_k))
        for _score, tool in scored:
            if len(selected) >= limit:
                break
            selected.append(tool)
            seen.add(tool.name)

        for pin_name in pinned or ():
            if pin_name in seen:
                continue
            pin_tool = self._registry.get_tool(pin_name)
            if pin_tool:
                selected.append(pin_tool)
                seen.add(pin_name)
        return selected


def route_tools(
    query: str,
    registry: Any,
    top_k: int = _DEFAULT_TOP_K,
    knowledge: Optional[Dict[str, Any]] = None,
) -> List[Any]:
    """Stateless wrapper selecting top-K tools for a prompt using ToolRouter."""
    return ToolRouter(registry, knowledge=knowledge).select_tools(query, top_k=top_k)


def _matches_expected_type(value: Any, expected: str) -> bool:
    if value is None:
        return True
    if expected == "string":
        return isinstance(value, (str, dict))
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    return True


def _coerce_arg_value(pname: str, val: Any, expected: str) -> Tuple[Any, Optional[str]]:
    if not isinstance(val, str):
        return val, None
    trimmed = val.strip()
    if expected == "integer":
        try:
            if re.fullmatch(r"-?\d+", trimmed):
                return int(trimmed), f"Coerced '{pname}' str -> integer"
        except ValueError:
            return val, None
    if expected == "number":
        try:
            if re.fullmatch(r"-?\d+(?:\.\d+)?", trimmed):
                num_val = float(trimmed)
                return num_val, f"Coerced '{pname}' str -> number"
        except ValueError:
            return val, None
    if expected == "boolean" and trimmed.lower() in {"true", "false"}:
        return trimmed.lower() == "true", f"Coerced '{pname}' str -> boolean"
    return val, None


def _repair_enum_value(pname: str, val: Any, allowed: Sequence[Any]) -> Tuple[Any, Optional[str]]:
    if val in allowed or not isinstance(val, str):
        return val, None
    lower_map = {str(opt).lower(): opt for opt in allowed}
    matched = lower_map.get(val.strip().lower())
    if matched is not None:
        return matched, f"Normalized '{pname}' enum {val!r} -> {matched!r}"
    return val, None


def _apply_param_aliases(
    args: Dict[str, Any],
    props: Dict[str, Any],
    aliases: Dict[str, Sequence[str]],
) -> Tuple[Dict[str, Any], List[str]]:
    repaired = dict(args)
    repairs: List[str] = []
    for target_key, alias_list in aliases.items():
        if target_key not in props or target_key in repaired:
            continue
        for alias in alias_list:
            if alias in repaired:
                repaired[target_key] = repaired.pop(alias)
                repairs.append(f"Remapped parameter '{alias}' -> '{target_key}'")
                break
    return repaired, repairs


def _parse_raw_args_dict(raw_args: Any) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if raw_args is None or raw_args == "":
        return {}, None
    if isinstance(raw_args, dict):
        return dict(raw_args), None
    if isinstance(raw_args, str):
        try:
            decoded = json.loads(raw_args)
        except json.JSONDecodeError as exc:
            return None, f"Invalid JSON arguments: {exc}"
        if not isinstance(decoded, dict):
            return None, "Tool arguments JSON must decode to an object."
        return decoded, None
    return None, f"Unsupported argument payload type: {type(raw_args).__name__}"


def _suggest_tools(registry: Any, tool_name: str, knowledge: Dict[str, Any]) -> List[str]:
    names = registry.list_tool_names()
    close = difflib.get_close_matches(tool_name, names, n=3, cutoff=_SUGGESTION_CUTOFF)
    router = ToolRouter(registry, knowledge=knowledge)
    routed = [t.name for t in router.select_tools(tool_name.replace("_", " "), top_k=3)]
    merged: List[str] = []
    for item in close + routed:
        if item not in merged:
            merged.append(item)
    return merged[:3]


def _validate_param_values(
    repaired: Dict[str, Any],
    props: Dict[str, Any],
    store: LayerStore,
    repairs: List[str],
) -> Optional[Dict[str, Any]]:
    for pname in list(repaired.keys()):
        if pname not in props:
            continue
        spec = props[pname]
        expected_type = str(spec.get("type") or "string")
        coerced, coerce_msg = _coerce_arg_value(pname, repaired[pname], expected_type)
        if coerce_msg:
            repaired[pname] = coerced
            repairs.append(coerce_msg)
        if not _matches_expected_type(repaired[pname], expected_type):
            return {
                "valid": False,
                "error": f"Parameter '{pname}' expects type '{expected_type}', got {type(repaired[pname]).__name__}.",
                "repair_hint": f"Convert '{pname}' to {expected_type}.",
                "repairs": repairs,
            }
        allowed = spec.get("enum")
        if isinstance(allowed, list) and allowed:
            enum_val, enum_msg = _repair_enum_value(pname, repaired[pname], allowed)
            if enum_msg:
                repaired[pname] = enum_val
                repairs.append(enum_msg)
            if repaired[pname] not in allowed:
                return {
                    "valid": False,
                    "error": f"Invalid value {repaired[pname]!r} for '{pname}'. Allowed: {allowed}.",
                    "repair_hint": f"Pick '{pname}' from {allowed}.",
                    "repairs": repairs,
                }
        val = repaired[pname]
        if isinstance(val, str) and val.startswith("@") and not store.has_layer(val):
            avail = [m.get("layer_handle") for m in store.list_layers()]
            return {
                "valid": False,
                "error": f"Layer handle '{val}' does not exist in workspace LayerStore.",
                "repair_hint": f"Available layers: {avail or ['(none)']}.",
                "available_layers": avail,
                "repairs": repairs,
            }
    return None


def validate_and_repair_call(
    registry: Any,
    store: LayerStore,
    tool_name: str,
    raw_args: Any,
    knowledge: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Validate tool name, repair aliases/types/enums, and surface actionable hints."""
    know = knowledge if knowledge is not None else load_harness_knowledge()
    tool = registry.get_tool(tool_name)
    if not tool:
        suggestions = _suggest_tools(registry, tool_name, know)
        return {
            "valid": False,
            "error": f"Unknown tool '{tool_name}'.",
            "repair_hint": f"Did you mean one of: {', '.join(suggestions)}? Or call discover_tools.",
            "suggestions": suggestions,
            "repairs": [],
        }

    parsed, parse_err = _parse_raw_args_dict(raw_args)
    if parse_err is not None or parsed is None:
        return {"valid": False, "error": parse_err, "repair_hint": "Pass a valid JSON object.", "repairs": []}

    params = normalize_parameters_schema(tool_name, tool.parameters)
    props = params.get("properties") or {}
    aliases = know.get("param_aliases") or {}
    repaired, repairs = _apply_param_aliases(parsed, props, aliases)

    missing_req = [req for req in params.get("required") or [] if req not in repaired or repaired.get(req) is None]
    if missing_req:
        return {
            "valid": False,
            "error": f"Missing required parameter(s) for {tool_name}: {', '.join(missing_req)}.",
            "repair_hint": f"Provide {missing_req} (known properties: {', '.join(props.keys())}).",
            "expected_properties": list(props.keys()),
            "repairs": repairs,
        }

    val_err = _validate_param_values(repaired, props, store, repairs)
    if val_err is not None:
        return val_err

    return {"valid": True, "tool": tool_name, "args": repaired, "repairs": repairs}


RESERVED_ARGUMENTS = frozenset({"save_as"})


def find_unknown_parameters(
    registry: Any,
    tool_name: str,
    args: Dict[str, Any],
    knowledge: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Return argument names that are neither schema properties, known aliases nor reserved keys."""
    tool = registry.get_tool(tool_name)
    if not tool:
        return []
    know = knowledge if knowledge is not None else load_harness_knowledge()
    props = normalize_parameters_schema(tool_name, tool.parameters).get("properties") or {}
    remapped, _ = _apply_param_aliases(args, props, know.get("param_aliases") or {})
    return [k for k in remapped if k not in props and k not in RESERVED_ARGUMENTS]


DISCOVER_TOOLS_SCHEMA: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "discover_tools",
        "description": "Search all 120 Humboldt GIS/RS tools by keyword and load matching schemas.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Geospatial task or capability keywords"},
                "limit": {"type": "integer", "description": "Maximum matching tools to load", "default": 8},
            },
            "required": ["query"],
        },
    },
}
_PINNED_TOOLS = ("list_layers", "inspect_layer")


def _message_char_len(msg: Dict[str, Any]) -> int:
    total = len(str(msg.get("content") or ""))
    if msg.get("tool_calls"):
        total += len(json.dumps(msg["tool_calls"], ensure_ascii=False))
    if msg.get("function_call"):
        total += len(json.dumps(msg["function_call"], ensure_ascii=False))
    return total


def _group_atomic_messages(body: Sequence[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Group assistant tool_calls/function_call messages with their corresponding responses."""
    groups: List[List[Dict[str, Any]]] = []
    idx = 0
    total = len(body)
    while idx < total:
        msg = body[idx]
        role = msg.get("role")
        if role == "assistant" and isinstance(msg.get("tool_calls"), list) and msg["tool_calls"]:
            expected_ids = {
                str(tc.get("id")) for tc in msg["tool_calls"] if isinstance(tc, dict) and tc.get("id") is not None
            }
            group = [msg]
            j = idx + 1
            seen_ids: Set[str] = set()
            while j < total and body[j].get("role") == "tool":
                t_msg = body[j]
                group.append(t_msg)
                if t_msg.get("tool_call_id") is not None:
                    seen_ids.add(str(t_msg["tool_call_id"]))
                j += 1
            if not expected_ids or expected_ids.issubset(seen_ids):
                groups.append(group)
            idx = j
            continue
        if role == "assistant" and isinstance(msg.get("function_call"), dict):
            group = [msg]
            if idx + 1 < total and body[idx + 1].get("role") == "function":
                group.append(body[idx + 1])
                idx += 2
            else:
                idx += 1
            groups.append(group)
            continue
        if role in {"tool", "function"}:
            idx += 1
            continue
        groups.append([msg])
        idx += 1
    return groups


def trim_messages_preserving_pairs(
    messages: List[Dict[str, Any]],
    *,
    max_chars: int = _DEFAULT_CONTEXT_CHAR_BUDGET,
    max_messages: int = _DEFAULT_MAX_CONTEXT_MESSAGES,
    preserve_goal_index: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """Trim oldest conversation blocks while keeping system, goal, and tool_calls/tool pairs intact."""
    if not messages:
        return [], 0

    msg_limit = max(2, int(max_messages))
    char_limit = max(200, int(max_chars))

    has_orphans = False
    for idx, msg in enumerate(messages):
        if msg.get("role") in {"tool", "function"}:
            if idx == 0:
                has_orphans = True
                break
            prev_role = messages[idx - 1].get("role")
            if prev_role not in {"assistant", "tool"}:
                has_orphans = True
                break

    total_chars = sum(_message_char_len(m) for m in messages)
    if not has_orphans and len(messages) <= msg_limit and total_chars <= char_limit:
        return list(messages), 0

    head: List[Dict[str, Any]] = []
    body_start = 0
    if messages[0].get("role") == "system":
        head.append(messages[0])
        body_start = 1

    goal_msg: Optional[Dict[str, Any]] = None
    if preserve_goal_index is not None and body_start <= preserve_goal_index < len(messages):
        candidate = messages[preserve_goal_index]
        if candidate.get("role") == "user":
            goal_msg = candidate

    groups = _group_atomic_messages(messages[body_start:])
    if not groups:
        trimmed = list(head)
        return trimmed, max(0, len(messages) - len(trimmed))

    used_msgs = len(head) + (1 if goal_msg is not None else 0)
    used_chars = sum(_message_char_len(m) for m in head) + (_message_char_len(goal_msg) if goal_msg else 0)

    kept_tail_reversed: List[List[Dict[str, Any]]] = []
    goal_included_in_tail = False

    for g_idx in range(len(groups) - 1, -1, -1):
        group = groups[g_idx]
        contains_goal = goal_msg is not None and any(m is goal_msg for m in group)
        g_msgs = len(group)
        g_chars = sum(_message_char_len(m) for m in group)
        extra_msgs = 0 if contains_goal else g_msgs
        extra_chars = 0 if contains_goal else g_chars

        is_latest = g_idx == len(groups) - 1
        if not is_latest and (used_msgs + extra_msgs > msg_limit or used_chars + extra_chars > char_limit):
            break
        if contains_goal:
            goal_included_in_tail = True
        else:
            used_msgs += g_msgs
            used_chars += g_chars
        kept_tail_reversed.append(group)

    kept_tail = list(reversed(kept_tail_reversed))
    result: List[Dict[str, Any]] = list(head)
    if goal_msg is not None and not goal_included_in_tail:
        result.append(goal_msg)
    for group in kept_tail:
        result.extend(group)

    return result, max(0, len(messages) - len(result))


def _to_openai_tool_schema(tool: Any) -> Dict[str, Any]:
    params = normalize_parameters_schema(tool.name, tool.parameters)
    return {"type": "function", "function": {"name": tool.name, "description": tool.description, "parameters": params}}


def _extract_choice_message(data: Dict[str, Any]) -> Dict[str, Any]:
    choices = data.get("choices") or []
    if not choices:
        raise ValueError("LLM response contained no choices.")
    msg = choices[0].get("message")
    if not isinstance(msg, dict):
        raise ValueError("LLM response choice contained no message object.")
    return msg


class OpenAICompatibleClient:
    """Zero-dependency HTTP client for OpenAI, Gemini, OpenRouter, Ollama, and Foundry Local."""

    def __init__(self, base_url: str, api_key: str, timeout: int = _TIMEOUT_SEC) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def create_completion(
        self, *, model: str, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """POST /chat/completions with retry backoff and tools->functions fallback."""
        endpoint = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        payload: Dict[str, Any] = {"model": model, "messages": messages, "tools": tools, "tool_choice": "auto"}
        last_exc: Optional[Exception] = None
        for attempt in range(_RETRY_LIMIT):
            try:
                resp = requests.post(endpoint, headers=headers, json=payload, timeout=self.timeout)
                if resp.status_code == _HTTP_CLIENT_ERROR and "tools" in payload:
                    legacy_fns = [t["function"] for t in tools if "function" in t]
                    payload = {"model": model, "messages": messages, "functions": legacy_fns, "function_call": "auto"}
                    resp = requests.post(endpoint, headers=headers, json=payload, timeout=self.timeout)
                if resp.status_code in _COOLDOWN_STATUSES and attempt + 1 < _RETRY_LIMIT:
                    time.sleep(_RETRY_BASE_SEC * (2**attempt))
                    continue
                if resp.status_code >= _HTTP_CLIENT_ERROR:
                    raise RuntimeError(f"LLM HTTP {resp.status_code}: {resp.text[:300]}")
                return resp.json()
            except requests.RequestException as exc:
                last_exc = exc
                if attempt + 1 < _RETRY_LIMIT:
                    time.sleep(_RETRY_BASE_SEC * (2**attempt))
                    continue
        raise RuntimeError(f"LLM request failed after {_RETRY_LIMIT} attempts: {last_exc}")


@dataclass
class AgentTurnResult:
    """Structured output returned by HumboldtAgent.run_turn and HumboldtAgent.run_mission."""

    reply: str
    trace: List[Dict[str, Any]] = field(default_factory=list)
    created_layers: List[str] = field(default_factory=list)
    geojsons: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    schema_tokens_saved_pct: float = 0.0
    active_tools_count: int = 0
    messages: List[Dict[str, Any]] = field(default_factory=list)
    plan: List[str] = field(default_factory=list)
    report_markdown: str = ""
    session_id: Optional[str] = None
    telemetry: Dict[str, Any] = field(default_factory=dict)


def _extract_error_signature(
    tool_name: str, raw_args: Any, out_text: str, entry: Dict[str, Any]
) -> Optional[str]:
    if entry.get("ok"):
        return None
    args_obj = entry.get("args")
    if isinstance(args_obj, dict):
        args_key = json.dumps(args_obj, sort_keys=True, ensure_ascii=False)
    else:
        args_key = str(raw_args or "")
    err_key = out_text[:160]
    try:
        decoded = json.loads(out_text)
        if isinstance(decoded, dict) and decoded.get("error"):
            err_key = str(decoded["error"])[:160]
    except json.JSONDecodeError as exc:
        logging.debug("Plain text tool output in error signature (%s)", exc)
    return f"{tool_name}::{args_key}::{err_key}"


def _extract_plan_lines(content: Optional[str]) -> List[str]:
    text = str(content or "").strip()
    if not text:
        return []
    lines: List[str] = []
    for raw_line in text.splitlines():
        cleaned = re.sub(r"^(?:[-*]|\d+[.)])\s*", "", raw_line.strip()).strip()
        if cleaned and not cleaned.lower().startswith("plan:"):
            lines.append(cleaned)
    return lines[:8]


def _aggregate_telemetry(
    *,
    started_at: float,
    trace: Sequence[Dict[str, Any]],
    created_layers: Sequence[str],
    step_count: int,
    discovered_count: int,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    meta = extra or {}
    trimmed_messages_count = int(meta.get("trimmed_messages_count") or 0)
    loop_guard_reason: Optional[str] = meta.get("loop_guard_reason")
    usage = meta.get("usage_totals") or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    model = str(meta.get("model") or "")
    repairs_total = sum(len(e.get("repairs") or []) for e in trace)
    warnings_total = sum(len(e.get("audit_warnings") or []) for e in trace)
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    comp_toks = int(usage.get("completion_tokens") or 0)
    total_toks = int(usage.get("total_tokens") or (prompt_toks + comp_toks))
    est_cost = estimate_cost_usd(model, prompt_toks, comp_toks) if (model and total_toks > 0) else None
    telemetry: Dict[str, Any] = {
        "total_ms": round((time.perf_counter() - started_at) * 1000.0, 2),
        "tool_ms": round(sum(float(e.get("ms") or 0.0) for e in trace), 2),
        "step_count": step_count,
        "tool_calls_count": len(trace),
        "cache_hits": sum(1 for e in trace if e.get("cached")),
        "repairs": repairs_total,
        "repairs_count": repairs_total,
        "audit_warnings_count": warnings_total,
        "errors_count": sum(1 for e in trace if not e.get("ok")),
        "discovered_tools_count": discovered_count,
        "created_layers_count": len(created_layers),
        "trimmed_messages_count": trimmed_messages_count,
        "loop_guard_triggered": loop_guard_reason is not None,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "total_tokens": total_toks,
        "estimated_cost_usd": est_cost,
    }
    if loop_guard_reason is not None:
        telemetry["loop_guard_reason"] = loop_guard_reason
    return telemetry


def _add_usage(totals: Dict[str, int], completion: Any) -> None:
    u = extract_token_usage(completion)
    totals["prompt_tokens"] += u["prompt_tokens"]
    totals["completion_tokens"] += u["completion_tokens"]
    totals["total_tokens"] += u["total_tokens"]


class HumboldtAgent:
    """Unified multi-step GeoAI harness with dynamic routing, validation/repair, cache, and telemetry."""

    def __init__(
        self,
        *,
        registry: Any,
        client: Any,
        model: str,
        layer_store: Optional[LayerStore] = None,
        cache: Optional[ToolResponseCache] = None,
        **options: Any,
    ) -> None:
        """Initialize the agent; supports system_prompt, top_k, context_char_budget, and max_context_messages."""
        system_prompt = options.pop("system_prompt", None)
        top_k = options.pop("top_k", _DEFAULT_TOP_K)
        context_char_budget = options.pop("context_char_budget", _DEFAULT_CONTEXT_CHAR_BUDGET)
        max_context_messages = options.pop("max_context_messages", _DEFAULT_MAX_CONTEXT_MESSAGES)
        if options:
            unknown = ", ".join(sorted(options))
            raise TypeError(f"HumboldtAgent.__init__() got unexpected keyword argument(s): {unknown}")

        self.registry = registry
        self.client = client
        self.model = model
        self.layer_store = layer_store or get_default_store()
        self.knowledge = load_harness_knowledge()
        self.router = ToolRouter(registry, knowledge=self.knowledge)
        self.cache = cache
        self.top_k = max(1, int(top_k))
        self.max_steps = _DEFAULT_MAX_STEPS
        self.context_char_budget = max(500, int(context_char_budget))
        self.max_context_messages = max(4, int(max_context_messages))
        self.system_prompt = system_prompt or (
            "You are Humboldt, an expert GIS, Remote Sensing, and GeoAI Agent. "
            "Always call tools rather than guessing coordinates, statistics, or layers. "
            "GeoJSON outputs are stored automatically under @layer handles (or @last) for chaining. "
            "If the tool you need is missing from your active schema list, call discover_tools(query)."
        )

    def _active_layer_context(self) -> str:
        layers = self.layer_store.list_layers()
        if not layers:
            return ""
        summaries = []
        for meta in layers[-_MAX_LAYER_CONTEXT_ITEMS:]:
            geoms = ",".join(meta.get("geometry_types") or [])
            fields = ",".join((meta.get("property_keys") or [])[:6])
            summaries.append(f"{meta.get('layer_handle')} ({meta.get('feature_count')} {geoms}; fields: {fields})")
        return "\nActive workspace layers ready for @layer chaining: " + "; ".join(summaries)

    def _run_discover_tools(self, raw_args: Any, active_map: Dict[str, Any]) -> Dict[str, Any]:
        parsed, err = _parse_raw_args_dict(raw_args)
        if err or parsed is None:
            return {"error": err or "Invalid arguments", "loaded": []}
        query = str(parsed.get("query") or "").strip()
        try:
            raw_limit = int(parsed.get("limit") or _DISCOVER_LIMIT_DEFAULT)
        except (TypeError, ValueError):
            raw_limit = _DISCOVER_LIMIT_DEFAULT
        limit = min(_MAX_DISCOVER_LIMIT, max(1, raw_limit))
        found = self.router.select_tools(query, top_k=limit)
        loaded: List[Dict[str, str]] = []
        for tool in found:
            active_map[tool.name] = tool
            loaded.append({"name": tool.name, "description": tool.description})
        return {"discovered_count": len(loaded), "loaded_tools": loaded}

    def _invoke_with_cache(self, tool_name: str, repaired_args: Dict[str, Any]) -> Tuple[str, bool]:
        if self.cache is not None and is_cacheable_tool(tool_name, repaired_args):
            cached = self.cache.get(tool_name, repaired_args)
            if cached is not None:
                return cached, True
        t0 = time.perf_counter()
        output = self.registry.invoke(tool_name, repaired_args, compact_layers=True, layer_store=self.layer_store) or ""
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if self.cache is not None and is_cacheable_tool(tool_name, repaired_args):
            if output and not output.startswith(f"Error running {tool_name}:"):
                self.cache.put(tool_name, repaired_args, output, elapsed_ms=elapsed_ms)
        return output, False

    def _execute_tool_call(
        self, tool_name: str, raw_args: Any, active_map: Dict[str, Any], created_layers: List[str]
    ) -> Tuple[str, Dict[str, Any]]:
        t0 = time.perf_counter()
        if tool_name == "discover_tools":
            disc = self._run_discover_tools(raw_args, active_map)
            entry = {
                "tool": "discover_tools", "args": raw_args, "repairs": [], "cached": False,
                "ok": "error" not in disc, "layer_handle": None,
                "ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            return json.dumps(disc, ensure_ascii=False), entry

        check = validate_and_repair_call(self.registry, self.layer_store, tool_name, raw_args, self.knowledge)
        if not check["valid"]:
            err_payload = {
                "error": check["error"], "repair_hint": check.get("repair_hint", ""),
                "suggestions": check.get("suggestions", []),
            }
            entry = {
                "tool": tool_name, "args": raw_args, "repairs": check.get("repairs", []), "cached": False,
                "ok": False, "layer_handle": None, "ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            return json.dumps(err_payload, ensure_ascii=False), entry

        before_handles = {m.get("layer_handle") for m in self.layer_store.list_layers()}
        repaired_args = check["args"]
        output, was_cached = self._invoke_with_cache(tool_name, repaired_args)
        new_handle = None
        for meta in self.layer_store.list_layers():
            h = meta.get("layer_handle")
            if h and h not in before_handles:
                new_handle = h
                created_layers.append(h)

        is_ok = not output.startswith(f"Error running {tool_name}:")
        try:
            decoded = json.loads(output)
            if isinstance(decoded, dict) and decoded.get("error"):
                is_ok = False
        except json.JSONDecodeError as exc:
            logging.debug("Tool output for %s is plain text (%s)", tool_name, exc)

        audit_warnings: List[Dict[str, Any]] = []
        if is_ok:
            layer_data: Optional[Dict[str, Any]] = None
            if new_handle:
                try:
                    raw_layer = self.layer_store.get_layer(new_handle)
                    if is_geojson_layer_payload(raw_layer):
                        layer_data = raw_layer
                except KeyError:
                    layer_data = None
            audit_warnings = audit_tool_output(tool_name, repaired_args, output, layer_geojson=layer_data)

        entry = {
            "tool": tool_name, "args": repaired_args, "repairs": check.get("repairs", []),
            "audit_warnings": audit_warnings,
            "cached": was_cached, "ok": is_ok, "layer_handle": new_handle,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        return attach_audit_warnings_to_output(output, audit_warnings, _TOOL_MSG_CHAR_LIMIT), entry

    def _collect_geojsons(self, created_layers: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        geojsons: Dict[str, Dict[str, Any]] = {}
        for handle in created_layers:
            try:
                layer_data = self.layer_store.get_layer(handle)
                if is_geojson_layer_payload(layer_data):
                    geojsons[handle] = layer_data
            except KeyError:
                continue
        return geojsons

    def _record_trace(self, turn_result: AgentTurnResult) -> None:
        ws_dir = self.layer_store.workspace_dir
        if not ws_dir:
            return
        try:
            trace_path = Path(ws_dir) / "traces.jsonl"
            rec = {
                "model": self.model, "active_tools_count": turn_result.active_tools_count,
                "schema_tokens_saved_pct": turn_result.schema_tokens_saved_pct,
                "created_layers": turn_result.created_layers, "trace": turn_result.trace,
                "telemetry": turn_result.telemetry,
            }
            with trace_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError as exc:
            logging.debug("Unable to append harness trace: %s", exc)

    def _prepare_turn(
        self,
        user_message: str,
        *,
        history: Optional[List[Dict[str, Any]]] = None,
        extra_system_instruction: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], float, List[Dict[str, Any]], int]:
        routed = self.router.select_tools(user_message, top_k=self.top_k, pinned=_PINNED_TOOLS)
        active_map: Dict[str, Any] = {t.name: t for t in routed}
        full_bytes = len(json.dumps(self.registry.openai_tools(), ensure_ascii=False).encode("utf-8"))
        routed_schemas = [_to_openai_tool_schema(t) for t in active_map.values()] + [DISCOVER_TOOLS_SCHEMA]
        routed_bytes = len(json.dumps(routed_schemas, ensure_ascii=False).encode("utf-8"))
        saved_pct = round(100.0 * (1.0 - (routed_bytes / full_bytes)), 2) if full_bytes else 0.0

        sys_text = self.system_prompt
        if extra_system_instruction:
            sys_text = f"{sys_text}\n{extra_system_instruction}"
        sys_text += self._active_layer_context()
        messages: List[Dict[str, Any]] = [{"role": "system", "content": sys_text}]
        for item in history or []:
            if isinstance(item, dict) and item.get("role") in {"user", "assistant"} and item.get("content"):
                messages.append({"role": item["role"], "content": str(item["content"])})
        goal_idx = len(messages)
        messages.append({"role": "user", "content": user_message})
        return active_map, saved_pct, messages, goal_idx

    def _active_tool_schemas(self, active_map: Dict[str, Any]) -> List[Dict[str, Any]]:
        return [_to_openai_tool_schema(t) for t in active_map.values()] + [DISCOVER_TOOLS_SCHEMA]

    def _build_mission_report_markdown(
        self,
        *,
        goal: str,
        reply: str,
        plan: Sequence[str],
        trace: Sequence[Dict[str, Any]],
        created_layers: Sequence[str],
        telemetry: Dict[str, Any],
        session_id: Optional[str],
    ) -> str:
        lines: List[str] = [
            "# Humboldt GeoAI Mission Report",
            "",
            f"- **Goal:** {goal}",
            f"- **Model:** `{self.model}`",
        ]
        if session_id:
            lines.append(f"- **Session ID:** `{session_id}`")
        lines.extend(["", "## Execution Plan", ""])
        if plan:
            for item in plan:
                lines.append(f"- {item}")
        else:
            lines.append("- Direct synthesis completed without tool plan steps.")

        lines.extend(["", "## Tool Execution Steps", ""])
        if trace:
            lines.append("| Step | Tool | Status | Cached | Duration (ms) | Layer | Repairs |")
            lines.append("| --- | --- | --- | --- | --- | --- | --- |")
            for idx, entry in enumerate(trace, start=1):
                status = "OK" if entry.get("ok") else "ERROR"
                cached = "yes" if entry.get("cached") else "no"
                layer = str(entry.get("layer_handle") or "-")
                repairs = "; ".join(str(r) for r in (entry.get("repairs") or [])) or "-"
                repairs_safe = repairs.replace("|", "/")
                tool_label = entry.get("tool", "")
                duration_ms = entry.get("ms", 0.0)
                lines.append(
                    f"| {idx} | `{tool_label}` | {status} | {cached} "
                    f"| {duration_ms} | `{layer}` | {repairs_safe} |"
                )
        else:
            lines.append("_No tool calls were executed._")

        lines.extend(["", "## Created Layers", ""])
        if created_layers:
            for handle in created_layers:
                try:
                    meta = self.layer_store.inspect_layer(handle)
                    geoms = ", ".join(meta.get("geometry_types") or []) or "unknown"
                    bbox = meta.get("bbox")
                    fcount = meta.get("feature_count", 0)
                    lines.append(f"- `{handle}`: {fcount} feature(s), geometry [{geoms}], bbox {bbox}")
                except KeyError:
                    lines.append(f"- `{handle}`")
        else:
            lines.append("_No new spatial layers created._")

        lines.extend(
            [
                "",
                "## Telemetry Summary",
                "",
                f"- **Steps:** {telemetry.get('step_count', 0)}",
                f"- **Tool Calls:** {telemetry.get('tool_calls_count', 0)}",
                f"- **Total Duration (ms):** {telemetry.get('total_ms', 0.0)}",
                f"- **Cache Hits:** {telemetry.get('cache_hits', 0)}",
                f"- **Argument Repairs:** {telemetry.get('repairs_count', 0)}",
                f"- **Spatial Audit Warnings:** {telemetry.get('audit_warnings_count', 0)}",
                f"- **Total Tokens:** {telemetry.get('total_tokens', 0)}",
                f"- **Estimated Cost (USD):** {telemetry.get('estimated_cost_usd')}",
                f"- **Loop Guard Triggered:** {telemetry.get('loop_guard_triggered', False)}",
                "",
            ]
        )
        all_warnings = [
            (entry.get("tool", ""), w)
            for entry in trace
            for w in (entry.get("audit_warnings") or [])
        ]
        if all_warnings:
            lines.extend(["## Spatial Audit Warnings", ""])
            for tool_label, w in all_warnings:
                lines.append(f"- `{tool_label}` [{w.get('code')}]: {w.get('message')} ({w.get('remediation')})")
            lines.append("")
        lines.extend(
            [
                "## Final Output",
                "",
                reply,
                "",
            ]
        )
        return "\n".join(lines).strip() + "\n"

    @staticmethod
    def _extract_msg_calls(msg: Dict[str, Any]) -> Tuple[str, List[Tuple[str, str, Any]]]:
        """Return (mode, [(call_id, tool_name, raw_args), ...]) for a choice message."""
        tool_calls = msg.get("tool_calls") or []
        if tool_calls:
            items: List[Tuple[str, str, Any]] = []
            for tc in tool_calls:
                fn_obj = tc.get("function") or {}
                t_name = str(fn_obj.get("name") or "")
                tc_args = fn_obj.get("arguments") or "{}"
                tc_id = str(tc.get("id") or t_name)
                items.append((tc_id, t_name, tc_args))
            return "tool", items

        legacy_call = msg.get("function_call")
        if isinstance(legacy_call, dict) and legacy_call.get("name"):
            t_name = str(legacy_call["name"])
            lg_args = legacy_call.get("arguments") or "{}"
            return "function", [(t_name, t_name, lg_args)]

        return "reply", []

    @staticmethod
    def _apply_loop_guard(
        error_counts: Dict[str, int],
        tool_name: str,
        raw_args: Any,
        out_text: str,
        entry: Dict[str, Any],
    ) -> Tuple[str, Optional[str]]:
        err_sig = _extract_error_signature(tool_name, raw_args, out_text, entry)
        if err_sig is None:
            return out_text, None
        error_counts[err_sig] = error_counts.get(err_sig, 0) + 1
        repeat_count = error_counts[err_sig]
        if repeat_count == _REPEAT_ERROR_GUIDE_COUNT:
            guided = (
                out_text
                + f"\n[LOOP GUARD] Identical error repeated for '{tool_name}'. "
                "Fix arguments using repair_hint, call discover_tools, or choose another approach."
            )
            return guided, None
        if repeat_count >= _REPEAT_ERROR_HALT_COUNT:
            return out_text, f"Loop guard halted mission after {repeat_count} identical failures on '{tool_name}'."
        return out_text, None

    @staticmethod
    def _append_assistant_call_msg(mode: str, msg: Dict[str, Any], messages: List[Dict[str, Any]]) -> None:
        if mode == "tool":
            messages.append({"role": "assistant", "content": msg.get("content"), "tool_calls": msg.get("tool_calls")})
        else:
            messages.append({"role": "assistant", "content": None, "function_call": msg.get("function_call")})

    @staticmethod
    def _append_tool_result_msg(
        mode: str, call_id: str, tool_name: str, out_text: str, messages: List[Dict[str, Any]]
    ) -> None:
        if mode == "tool":
            messages.append({"role": "tool", "tool_call_id": call_id, "name": tool_name, "content": out_text})
        else:
            messages.append({"role": "function", "name": tool_name, "content": out_text})

    def _dispatch_step(
        self, msg: Dict[str, Any], messages: List[Dict[str, Any]], active_map: Dict[str, Any],
        trace: List[Dict[str, Any]], created_layers: List[str],
        step_callback: Optional[Callable[[Dict[str, Any]], None]],
    ) -> Optional[str]:
        mode, calls = self._extract_msg_calls(msg)
        if calls:
            self._append_assistant_call_msg(mode, msg, messages)
            for call_id, t_name, raw_args in calls:
                out_text, entry = self._execute_tool_call(t_name, raw_args, active_map, created_layers)
                trace.append(entry)
                if step_callback:
                    step_callback(entry)
                self._append_tool_result_msg(mode, call_id, t_name, out_text, messages)
            return None

        reply = str(msg.get("content") or "").strip()
        if reply:
            messages.append({"role": "assistant", "content": reply})
        return reply

    def run_turn(
        self,
        user_message: str,
        *,
        history: Optional[List[Dict[str, Any]]] = None,
        step_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        max_steps: Optional[int] = None,
    ) -> AgentTurnResult:
        """Execute a full routed multi-step agent turn and return reply + trace + created layers."""
        t0 = time.perf_counter()
        active_map, saved_pct, messages, _goal_idx = self._prepare_turn(user_message, history=history)

        trace: List[Dict[str, Any]] = []
        created_layers: List[str] = []
        usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        final_reply = ""
        steps_executed = 0

        step_limit = max(1, int(max_steps)) if max_steps is not None else self.max_steps
        for _step in range(step_limit):
            steps_executed += 1
            schemas = self._active_tool_schemas(active_map)
            completion = self.client.create_completion(model=self.model, messages=messages, tools=schemas)
            _add_usage(usage_totals, completion)
            msg = _extract_choice_message(completion)
            step_reply = self._dispatch_step(msg, messages, active_map, trace, created_layers, step_callback)
            if step_reply is not None:
                final_reply = step_reply
                break

        discovered_count = sum(1 for e in trace if e.get("tool") == "discover_tools" and e.get("ok"))
        telemetry = _aggregate_telemetry(
            started_at=t0,
            trace=trace,
            created_layers=created_layers,
            step_count=steps_executed,
            discovered_count=discovered_count,
            extra={"usage_totals": usage_totals, "model": self.model},
        )
        result = AgentTurnResult(
            reply=final_reply or "Completed maximum tool steps without a final text summary.",
            trace=trace,
            created_layers=created_layers,
            geojsons=self._collect_geojsons(created_layers),
            schema_tokens_saved_pct=saved_pct,
            active_tools_count=len(active_map),
            messages=messages,
            telemetry=telemetry,
        )
        self._record_trace(result)
        return result

    def stream_turn(
        self,
        user_message: str,
        *,
        history: Optional[List[Dict[str, Any]]] = None,
        max_steps: Optional[int] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Stream structured turn events (route, tool_start, tool_end, reply, done, error)."""
        t0 = time.perf_counter()
        active_map, saved_pct, messages, _goal_idx = self._prepare_turn(user_message, history=history)
        yield {
            "event": "route",
            "tools": list(active_map.keys()),
            "active_tools_count": len(active_map),
            "schema_tokens_saved_pct": saved_pct,
        }

        trace: List[Dict[str, Any]] = []
        created_layers: List[str] = []
        usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        final_reply = ""
        steps_executed = 0
        step_limit = max(1, int(max_steps)) if max_steps is not None else self.max_steps

        for step_idx in range(1, step_limit + 1):
            steps_executed = step_idx
            schemas = self._active_tool_schemas(active_map)
            try:
                completion = self.client.create_completion(model=self.model, messages=messages, tools=schemas)
                _add_usage(usage_totals, completion)
                msg = _extract_choice_message(completion)
            except (RuntimeError, ValueError, TypeError, LookupError, OSError, requests.RequestException) as exc:
                yield {"event": "error", "error": str(exc)}
                return

            mode, calls = self._extract_msg_calls(msg)
            if calls:
                self._append_assistant_call_msg(mode, msg, messages)
                for call_id, t_name, raw_args in calls:
                    yield {"event": "tool_start", "step": step_idx, "tool": t_name, "arguments": raw_args}
                    out_text, entry = self._execute_tool_call(t_name, raw_args, active_map, created_layers)
                    trace.append(entry)
                    self._append_tool_result_msg(mode, call_id, t_name, out_text, messages)
                    yield {
                        "event": "tool_end",
                        "step": step_idx,
                        "tool": t_name,
                        "ok": entry["ok"],
                        "cached": entry["cached"],
                        "ms": entry["ms"],
                        "layer_handle": entry["layer_handle"],
                        "repairs": entry["repairs"],
                        "output_preview": out_text[:300],
                        "entry": entry,
                    }
                continue

            final_reply = str(msg.get("content") or "").strip()
            if final_reply:
                messages.append({"role": "assistant", "content": final_reply})
            break

        resolved_reply = final_reply or "Completed maximum tool steps without a final text summary."
        yield {"event": "reply", "reply": resolved_reply}

        discovered_count = sum(1 for e in trace if e.get("tool") == "discover_tools" and e.get("ok"))
        telemetry = _aggregate_telemetry(
            started_at=t0,
            trace=trace,
            created_layers=created_layers,
            step_count=steps_executed,
            discovered_count=discovered_count,
            extra={"usage_totals": usage_totals, "model": self.model},
        )
        geojsons = self._collect_geojsons(created_layers)
        result = AgentTurnResult(
            reply=resolved_reply,
            trace=trace,
            created_layers=created_layers,
            geojsons=geojsons,
            schema_tokens_saved_pct=saved_pct,
            active_tools_count=len(active_map),
            messages=messages,
            telemetry=telemetry,
        )
        self._record_trace(result)
        yield {
            "event": "done",
            "reply": result.reply,
            "trace": result.trace,
            "created_layers": result.created_layers,
            "geojsons": result.geojsons,
            "schema_tokens_saved_pct": result.schema_tokens_saved_pct,
            "active_tools_count": result.active_tools_count,
            "telemetry": result.telemetry,
        }

    def run_mission(
        self,
        goal: str,
        *,
        max_steps: int = _DEFAULT_MISSION_MAX_STEPS,
        history: Optional[List[Dict[str, Any]]] = None,
        step_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        session_store: Optional[Any] = None,
        session_id: Optional[str] = None,
    ) -> AgentTurnResult:
        """Execute an autonomous multi-step GeoAI mission with loop guard, trimming, and reporting."""
        t0 = time.perf_counter()
        mission_prompt = (
            "Mission mode: plan your spatial workflow step by step, invoke discover_tools whenever "
            "needed, chain @layer handles between steps, and never repeat an identical failing tool call."
        )
        active_map, saved_pct, messages, initial_goal_idx = self._prepare_turn(
            goal, history=history, extra_system_instruction=mission_prompt
        )
        goal_msg_obj = messages[initial_goal_idx]
        goal_idx: Optional[int] = initial_goal_idx

        trace: List[Dict[str, Any]] = []
        created_layers: List[str] = []
        usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        plan: List[str] = []
        error_counts: Dict[str, int] = {}
        loop_guard_reason: Optional[str] = None
        final_reply = ""
        steps_executed = 0
        trimmed_total = 0

        step_limit = max(1, int(max_steps if max_steps is not None else _DEFAULT_MISSION_MAX_STEPS))
        for _step in range(step_limit):
            steps_executed += 1
            trimmed_msgs, trimmed_now = trim_messages_preserving_pairs(
                messages,
                max_chars=self.context_char_budget,
                max_messages=self.max_context_messages,
                preserve_goal_index=goal_idx,
            )
            trimmed_total += trimmed_now
            if trimmed_now > 0:
                messages = trimmed_msgs
                goal_idx = next((idx for idx, m in enumerate(messages) if m is goal_msg_obj), None)

            schemas = self._active_tool_schemas(active_map)
            completion = self.client.create_completion(model=self.model, messages=messages, tools=schemas)
            _add_usage(usage_totals, completion)
            msg = _extract_choice_message(completion)

            for line in _extract_plan_lines(msg.get("content")):
                if line not in plan:
                    plan.append(line)

            mode, calls = self._extract_msg_calls(msg)
            if calls:
                self._append_assistant_call_msg(mode, msg, messages)
                for call_id, t_name, raw_args in calls:
                    out_text, entry = self._execute_tool_call(t_name, raw_args, active_map, created_layers)
                    trace.append(entry)

                    layer_note = f" -> {entry['layer_handle']}" if entry.get("layer_handle") else ""
                    status_note = "cached" if entry.get("cached") else ("ok" if entry.get("ok") else "error")
                    plan.append(f"Run {t_name} ({status_note}{layer_note})")

                    out_text, loop_guard_reason = self._apply_loop_guard(
                        error_counts, t_name, raw_args, out_text, entry
                    )
                    if step_callback:
                        step_callback(entry)
                    self._append_tool_result_msg(mode, call_id, t_name, out_text, messages)
                    if loop_guard_reason is not None:
                        break
                if loop_guard_reason is not None:
                    final_reply = loop_guard_reason
                    break
                continue

            reply = str(msg.get("content") or "").strip()
            if reply:
                messages.append({"role": "assistant", "content": reply})
            final_reply = reply
            break

        resolved_reply = final_reply or "Completed maximum mission steps without a final text summary."
        discovered_count = sum(1 for e in trace if e.get("tool") == "discover_tools" and e.get("ok"))
        telemetry = _aggregate_telemetry(
            started_at=t0,
            trace=trace,
            created_layers=created_layers,
            step_count=steps_executed,
            discovered_count=discovered_count,
            extra={
                "trimmed_messages_count": trimmed_total,
                "loop_guard_reason": loop_guard_reason,
                "usage_totals": usage_totals,
                "model": self.model,
            },
        )

        active_session_id = session_id
        if session_store is not None:
            if active_session_id is None:
                active_session_id = session_store.create_session(
                    title=goal[:80],
                    metadata={"model": self.model, "mode": "mission"},
                )
            session_store.append_turn(active_session_id, goal, resolved_reply, trace, created_layers)

        report_markdown = self._build_mission_report_markdown(
            goal=goal,
            reply=resolved_reply,
            plan=plan,
            trace=trace,
            created_layers=created_layers,
            telemetry=telemetry,
            session_id=active_session_id,
        )
        result = AgentTurnResult(
            reply=resolved_reply,
            trace=trace,
            created_layers=created_layers,
            geojsons=self._collect_geojsons(created_layers),
            schema_tokens_saved_pct=saved_pct,
            active_tools_count=len(active_map),
            messages=messages,
            plan=plan,
            report_markdown=report_markdown,
            session_id=active_session_id,
            telemetry=telemetry,
        )
        self._record_trace(result)
        return result
