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
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import requests

from humboldt_geoai.geo_cache import ToolResponseCache, is_cacheable_tool
from humboldt_geoai.layer_store import LayerStore, get_default_store, is_geojson_layer_payload

DEFAULT_KNOWLEDGE_PATH = Path(__file__).resolve().parent / "data" / "harness_knowledge.json"
_DEFAULT_TOP_K = 12
_DEFAULT_MAX_STEPS = 6
_DISCOVER_LIMIT_DEFAULT = 8
_MAX_DISCOVER_LIMIT = 25
_RETRY_LIMIT = 3
_RETRY_BASE_SEC = 0.75
_TIMEOUT_SEC = 60
_CHARS_PER_TOKEN = 4
_TOOL_MSG_CHAR_LIMIT = 6000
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
    """Structured output returned by HumboldtAgent.run_turn."""

    reply: str
    trace: List[Dict[str, Any]] = field(default_factory=list)
    created_layers: List[str] = field(default_factory=list)
    geojsons: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    schema_tokens_saved_pct: float = 0.0
    active_tools_count: int = 0
    messages: List[Dict[str, Any]] = field(default_factory=list)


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
        system_prompt: Optional[str] = None,
        top_k: int = _DEFAULT_TOP_K,
    ) -> None:
        self.registry = registry
        self.client = client
        self.model = model
        self.layer_store = layer_store or get_default_store()
        self.knowledge = load_harness_knowledge()
        self.router = ToolRouter(registry, knowledge=self.knowledge)
        self.cache = cache
        self.top_k = max(1, int(top_k))
        self.max_steps = _DEFAULT_MAX_STEPS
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
        limit = min(_MAX_DISCOVER_LIMIT, max(1, int(parsed.get("limit") or _DISCOVER_LIMIT_DEFAULT)))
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

        entry = {
            "tool": tool_name, "args": repaired_args, "repairs": check.get("repairs", []),
            "cached": was_cached, "ok": is_ok, "layer_handle": new_handle,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        return output[:_TOOL_MSG_CHAR_LIMIT], entry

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
            }
            with trace_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError as exc:
            logging.debug("Unable to append harness trace: %s", exc)

    def _dispatch_step(
        self, msg: Dict[str, Any], messages: List[Dict[str, Any]], active_map: Dict[str, Any],
        trace: List[Dict[str, Any]], created_layers: List[str],
        step_callback: Optional[Callable[[Dict[str, Any]], None]],
    ) -> Optional[str]:
        tool_calls = msg.get("tool_calls") or []
        if tool_calls:
            messages.append({"role": "assistant", "content": msg.get("content"), "tool_calls": tool_calls})
            for tc in tool_calls:
                fn_obj = tc.get("function") or {}
                t_name = str(fn_obj.get("name") or "")
                tc_args = fn_obj.get("arguments") or "{}"
                out_text, entry = self._execute_tool_call(t_name, tc_args, active_map, created_layers)
                trace.append(entry)
                if step_callback:
                    step_callback(entry)
                tc_id = str(tc.get("id") or t_name)
                messages.append({"role": "tool", "tool_call_id": tc_id, "name": t_name, "content": out_text})
            return None

        legacy_call = msg.get("function_call")
        if isinstance(legacy_call, dict) and legacy_call.get("name"):
            t_name = str(legacy_call["name"])
            lg_args = legacy_call.get("arguments") or "{}"
            out_text, entry = self._execute_tool_call(t_name, lg_args, active_map, created_layers)
            trace.append(entry)
            if step_callback:
                step_callback(entry)
            messages.append({"role": "assistant", "content": None, "function_call": legacy_call})
            messages.append({"role": "function", "name": t_name, "content": out_text})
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
        routed = self.router.select_tools(user_message, top_k=self.top_k, pinned=_PINNED_TOOLS)
        active_map: Dict[str, Any] = {t.name: t for t in routed}
        full_bytes = len(json.dumps(self.registry.openai_tools(), ensure_ascii=False).encode("utf-8"))
        routed_schemas = [_to_openai_tool_schema(t) for t in active_map.values()] + [DISCOVER_TOOLS_SCHEMA]
        routed_bytes = len(json.dumps(routed_schemas, ensure_ascii=False).encode("utf-8"))
        saved_pct = round(100.0 * (1.0 - (routed_bytes / full_bytes)), 2) if full_bytes else 0.0

        sys_text = self.system_prompt + self._active_layer_context()
        messages: List[Dict[str, Any]] = [{"role": "system", "content": sys_text}]
        for item in history or []:
            if isinstance(item, dict) and item.get("role") in {"user", "assistant"} and item.get("content"):
                messages.append({"role": item["role"], "content": str(item["content"])})
        messages.append({"role": "user", "content": user_message})

        trace: List[Dict[str, Any]] = []
        created_layers: List[str] = []
        final_reply = ""

        step_limit = max(1, int(max_steps)) if max_steps is not None else self.max_steps
        for _step in range(step_limit):
            schemas = [_to_openai_tool_schema(t) for t in active_map.values()] + [DISCOVER_TOOLS_SCHEMA]
            completion = self.client.create_completion(model=self.model, messages=messages, tools=schemas)
            msg = _extract_choice_message(completion)
            step_reply = self._dispatch_step(msg, messages, active_map, trace, created_layers, step_callback)
            if step_reply is not None:
                final_reply = step_reply
                break

        result = AgentTurnResult(
            reply=final_reply or "Completed maximum tool steps without a final text summary.",
            trace=trace,
            created_layers=created_layers,
            geojsons=self._collect_geojsons(created_layers),
            schema_tokens_saved_pct=saved_pct,
            active_tools_count=len(active_map),
            messages=messages,
        )
        self._record_trace(result)
        return result
