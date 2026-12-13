"""Empirical 138-tool benchmark and recursive self-improvement evaluator for Humboldt GeoAI."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from humboldt_geoai.geo_cache import ToolResponseCache, is_cacheable_tool
from humboldt_geoai.layer_store import LayerStore, set_default_store
from humboldt_geoai.tool_registry import ToolDefinition, ToolRegistry, create_registry

_CHARS_PER_TOKEN = 4
_DEFAULT_TOP_K = 12
_TOP_FIVE = 5
_TOP_PREVIEW = 5
_MIN_WORD_LEN = 2
_MS_PER_SEC = 1000.0
_PACKAGE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PACKAGE_DIR.parents[1]
_BENCHMARK_PATH = _PACKAGE_DIR / "data" / "harness_benchmark_prompts.json"
_HELDOUT_PATH = _PACKAGE_DIR / "data" / "harness_heldout_prompts.json"


def load_routing_benchmark(path: Optional[Path] = None) -> List[Tuple[str, str]]:
    """Load the train benchmark (one prompt per tool). The optimizer tunes against this set only."""
    target = Path(path) if path else _BENCHMARK_PATH
    rows = json.loads(target.read_text(encoding="utf-8"))
    return [(str(prompt), str(tool)) for prompt, tool in rows]


ROUTING_BENCHMARK: List[Tuple[str, str]] = load_routing_benchmark()


def load_heldout_benchmark(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load the held-out routing set that is never used for tuning.

    Returns ``paraphrases`` (prompt, tool), ``multi_tool`` (prompt, tools that must all be reachable),
    ``ambiguous`` (prompt, tools of which any is acceptable) and ``negative`` (prompts that need no tool).
    """
    target = Path(path) if path else _HELDOUT_PATH
    raw = json.loads(target.read_text(encoding="utf-8"))
    return {
        "paraphrases": [(str(prompt), str(tool)) for prompt, tool in raw.get("paraphrases") or []],
        "multi_tool": [(str(row["prompt"]), [str(t) for t in row["expected"]]) for row in raw.get("multi_tool") or []],
        "ambiguous": [(str(row["prompt"]), [str(t) for t in row["acceptable"]]) for row in raw.get("ambiguous") or []],
        "negative": [str(prompt) for prompt in raw.get("negative") or []],
    }


def audit_tool_schemas(registry: Optional[ToolRegistry] = None) -> Dict[str, Any]:
    """Audit all registered tool schemas for missing types, descriptions, or required mismatches."""
    reg = registry or create_registry()
    tools = reg.openai_tools()
    serialized = json.dumps(tools, ensure_ascii=False)
    schema_bytes = len(serialized.encode("utf-8"))

    missing_tool_desc: List[str] = []
    missing_param_desc: List[Dict[str, str]] = []
    missing_param_type: List[Dict[str, str]] = []
    invalid_required: List[Dict[str, str]] = []

    for item in tools:
        fn = item.get("function") or {}
        name = str(fn.get("name") or "")
        if not str(fn.get("description") or "").strip():
            missing_tool_desc.append(name)
        params = fn.get("parameters") or {}
        props = params.get("properties") or {}
        for pname, spec in props.items():
            if not str(spec.get("description") or "").strip():
                missing_param_desc.append({"tool": name, "param": pname})
            if not spec.get("type"):
                missing_param_type.append({"tool": name, "param": pname})
        for req in params.get("required") or []:
            if req not in props:
                invalid_required.append({"tool": name, "required": req})

    return {
        "tool_count": len(tools),
        "schema_bytes": schema_bytes,
        "est_tokens": schema_bytes // _CHARS_PER_TOKEN,
        "missing_tool_descriptions": len(missing_tool_desc),
        "missing_param_descriptions": len(missing_param_desc),
        "missing_param_types": len(missing_param_type),
        "invalid_required_fields": len(invalid_required),
        "sample_missing_param_types": missing_param_type[:_TOP_PREVIEW],
        "sample_missing_param_descriptions": missing_param_desc[:_TOP_PREVIEW],
    }


def _naive_substring_router(
    query: str,
    registry: ToolRegistry,
    top_k: int = _DEFAULT_TOP_K,
) -> List[ToolDefinition]:
    words = {w.strip(".,?!'\"()").lower() for w in query.split() if len(w.strip(".,?!'\"()")) > _MIN_WORD_LEN}
    scored: List[Tuple[int, ToolDefinition]] = []
    for name in registry.list_tool_names():
        tool = registry.get_tool(name)
        if not tool:
            continue
        blob = f"{tool.name.replace('_', ' ')} {tool.description}".lower()
        hits = sum(1 for w in words if w in blob)
        scored.append((hits, tool))
    scored.sort(key=lambda pair: (-pair[0], pair[1].name))
    return [pair[1] for pair in scored[:top_k]]


def evaluate_tool_routing(
    router_fn: Optional[Callable[[str, ToolRegistry, int], List[ToolDefinition]]] = None,
    registry: Optional[ToolRegistry] = None,
    top_k: int = _DEFAULT_TOP_K,
    benchmark: Optional[Sequence[Tuple[str, str]]] = None,
) -> Dict[str, Any]:
    """Measure Recall@K, Recall@5, Top-1 accuracy, MRR, and token savings across every registered tool."""
    reg = registry or create_registry()
    fn = router_fn or _naive_substring_router
    cases = list(benchmark or load_routing_benchmark())
    full_bytes = len(json.dumps(reg.openai_tools(), ensure_ascii=False).encode("utf-8"))

    hits_k = 0
    hits_5 = 0
    top1_hits = 0
    rr_sum = 0.0
    selected_bytes_sum = 0
    misses: List[Dict[str, Any]] = []
    suboptimal: List[Dict[str, Any]] = []

    for prompt, expected_tool in cases:
        selected = fn(prompt, reg, top_k)
        names = [t.name for t in selected]
        schemas = [
            {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
            for t in selected
        ]
        selected_bytes_sum += len(json.dumps(schemas, ensure_ascii=False).encode("utf-8"))
        if expected_tool in names:
            hits_k += 1
            rank = names.index(expected_tool) + 1
            rr_sum += 1.0 / rank
            if rank <= _TOP_FIVE:
                hits_5 += 1
            if rank == 1:
                top1_hits += 1
            else:
                suboptimal.append(
                    {"prompt": prompt, "expected": expected_tool, "rank": rank, "top_predicted": names[:_TOP_PREVIEW]}
                )
        else:
            miss_row = {
                "prompt": prompt,
                "expected": expected_tool,
                "rank": None,
                "top_predicted": names[:_TOP_PREVIEW],
            }
            misses.append(miss_row)
            suboptimal.append(miss_row)

    total = len(cases)
    avg_bytes = round(selected_bytes_sum / total, 1) if total else 0.0
    reduction_pct = round(100.0 * (1.0 - (avg_bytes / full_bytes)), 2) if full_bytes else 0.0

    return {
        "benchmark_size": total,
        "top_k": top_k,
        "recall_at_k": round(hits_k / total, 4) if total else 0.0,
        "recall_at_5": round(hits_5 / total, 4) if total else 0.0,
        "top1_accuracy": round(top1_hits / total, 4) if total else 0.0,
        "mrr": round(rr_sum / total, 4) if total else 0.0,
        "full_schema_bytes": full_bytes,
        "avg_routed_schema_bytes": avg_bytes,
        "avg_routed_est_tokens": int(avg_bytes // _CHARS_PER_TOKEN),
        "token_reduction_pct": reduction_pct,
        "miss_count": len(misses),
        "misses": misses,
        "suboptimal_count": len(suboptimal),
        "suboptimal": suboptimal,
    }


def _rate(numerator: float, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def _auc(positive_scores: Sequence[float], negative_scores: Sequence[float]) -> float:
    """Probability that a random positive prompt outscores a random negative one (ties count half)."""
    if not positive_scores or not negative_scores:
        return 0.0
    wins = 0.0
    for pos in positive_scores:
        for neg in negative_scores:
            wins += 1.0 if pos > neg else 0.5 if pos == neg else 0.0
    return round(wins / (len(positive_scores) * len(negative_scores)), 4)


def evaluate_heldout_routing(
    router_fn: Optional[Callable[[str, ToolRegistry, int], List[ToolDefinition]]] = None,
    registry: Optional[ToolRegistry] = None,
    top_k: int = _DEFAULT_TOP_K,
    benchmark: Optional[Dict[str, Any]] = None,
    score_fn: Optional[Callable[[str], float]] = None,
) -> Dict[str, Any]:
    """Score routing on prompts the optimizer never saw.

    ``paraphrases`` use the same metrics as the train set. ``multi_tool`` prompts need every listed tool inside the
    top-K. ``ambiguous`` prompts accept any of several tools. ``negative`` prompts need no tool; when ``score_fn``
    (top-1 router score) is given, reports how well that score separates real requests from negatives (AUC).
    """
    reg = registry or create_registry()
    fn = router_fn or _naive_substring_router
    data = benchmark or load_heldout_benchmark()

    paraphrase = evaluate_tool_routing(router_fn=fn, registry=reg, top_k=top_k, benchmark=data["paraphrases"])

    multi_rows: List[Dict[str, Any]] = []
    coverage_sum = 0.0
    for prompt, expected in data["multi_tool"]:
        names = [t.name for t in fn(prompt, reg, top_k)]
        found = [tool for tool in expected if tool in names]
        coverage_sum += len(found) / len(expected)
        multi_rows.append({"prompt": prompt, "expected": expected, "missing": [t for t in expected if t not in names]})
    multi_total = len(multi_rows)
    multi_complete = sum(1 for row in multi_rows if not row["missing"])

    amb_top1 = 0
    amb_any = 0
    amb_misses: List[Dict[str, Any]] = []
    for prompt, acceptable in data["ambiguous"]:
        names = [t.name for t in fn(prompt, reg, top_k)]
        if names and names[0] in acceptable:
            amb_top1 += 1
        if any(tool in names for tool in acceptable):
            amb_any += 1
        else:
            amb_misses.append({"prompt": prompt, "acceptable": acceptable, "top_predicted": names[:_TOP_PREVIEW]})
    amb_total = len(data["ambiguous"])

    negative: Dict[str, Any] = {"prompt_count": len(data["negative"]), "skipped": "no router score available"}
    if score_fn is not None:
        positive_scores = [score_fn(prompt) for prompt, _ in data["paraphrases"]]
        negative_scores = [score_fn(prompt) for prompt in data["negative"]]
        negative = {
            "prompt_count": len(negative_scores),
            "auc": _auc(positive_scores, negative_scores),
            "mean_negative_score": round(sum(negative_scores) / len(negative_scores), 3) if negative_scores else 0.0,
            "mean_positive_score": round(sum(positive_scores) / len(positive_scores), 3) if positive_scores else 0.0,
        }

    return {
        "split": "heldout",
        "paraphrase": paraphrase,
        "multi_tool": {
            "prompt_count": multi_total,
            "all_tools_in_top_k": _rate(multi_complete, multi_total),
            "mean_coverage": _rate(coverage_sum, multi_total),
            "incomplete": [row for row in multi_rows if row["missing"]],
        },
        "ambiguous": {
            "prompt_count": amb_total,
            "top1_acceptable": _rate(amb_top1, amb_total),
            "any_acceptable_in_top_k": _rate(amb_any, amb_total),
            "misses": amb_misses,
        },
        "negative": negative,
    }


def _baseline_validator(
    registry: ToolRegistry,
    _store: LayerStore,
    tool_name: str,
    raw_args: Dict[str, Any],
) -> Dict[str, Any]:
    tool = registry.get_tool(tool_name)
    if not tool:
        return {"valid": False, "error": f"Unknown tool: {tool_name}", "repairs": []}
    return {"valid": True, "args": dict(raw_args), "repairs": []}


def _repair_cases() -> List[Dict[str, Any]]:
    return [
        {
            "name": "unknown_typo",
            "tool": "geocode_locatons",
            "args": {"locations": "Paris"},
            "expect_valid": False,
            "expect_hint": "geocode_locations",
        },
        {
            "name": "alias_lat_lon",
            "tool": "detect_optimal_utm",
            "args": {"lat": 48.58, "lon": 7.75},
            "expect_valid": True,
            "expect_key": "latitude",
        },
        {
            "name": "alias_distance",
            "tool": "buffer_geometry",
            "args": {"geojson": "@pts", "distance": 500},
            "expect_valid": True,
            "expect_key": "distance_meters",
            "setup_layer": "pts",
        },
        {
            "name": "alias_geojson_data",
            "tool": "calculate_spatial_segregation_indices",
            "args": {"geojson_data": "@hex", "group_a_field": "a", "group_b_field": "b"},
            "expect_valid": True,
            "expect_key": "geojson",
            "setup_layer": "hex",
        },
        {
            "name": "missing_required",
            "tool": "geocode_locations",
            "args": {},
            "expect_valid": False,
            "expect_hint": "locations",
        },
        {
            "name": "bad_enum",
            "tool": "buffer_geometry",
            "args": {"geojson": "@pts", "distance_meters": 250, "cap_style": "triangle"},
            "expect_valid": False,
            "expect_hint": "cap_style",
            "setup_layer": "pts",
        },
        {
            "name": "missing_layer",
            "tool": "buffer_geometry",
            "args": {"geojson": "@does_not_exist", "distance_meters": 250},
            "expect_valid": False,
            "expect_hint": "@does_not_exist",
        },
        {
            "name": "bad_type_array",
            "tool": "calculate_pca_spectral_bands",
            "args": {"bands": "not_a_list"},
            "expect_valid": False,
            "expect_hint": "bands",
        },
        {
            "name": "bad_type_number",
            "tool": "detect_optimal_utm",
            "args": {"latitude": "north", "longitude": 7.75},
            "expect_valid": False,
            "expect_hint": "latitude",
        },
        {
            "name": "valid_clean",
            "tool": "plus_code_convert",
            "args": {"operation": "encode", "latitude": 48.58, "longitude": 7.75},
            "expect_valid": True,
        },
        {
            "name": "coerce_str_int",
            "tool": "plus_code_convert",
            "args": {"operation": "encode", "latitude": 48.58, "longitude": 7.75, "code_length": "10"},
            "expect_valid": True,
            "expect_val": ("code_length", 10),
        },
        {
            "name": "coerce_str_float",
            "tool": "detect_optimal_utm",
            "args": {"latitude": "48.58", "longitude": "7.75"},
            "expect_valid": True,
            "expect_val": ("latitude", 48.58),
        },
        {
            "name": "coerce_str_bool",
            "tool": "validate_geojson_schema",
            "args": {"geojson": "@pts", "check_wgs84_bounds": "true"},
            "expect_valid": True,
            "expect_val": ("check_wgs84_bounds", True),
            "setup_layer": "pts",
        },
        {
            "name": "repair_enum_case",
            "tool": "buffer_geometry",
            "args": {"geojson": "@pts", "distance_meters": 250, "cap_style": "ROUND"},
            "expect_valid": True,
            "expect_val": ("cap_style", "round"),
            "setup_layer": "pts",
        },
        {
            "name": "json_str_args",
            "tool": "detect_optimal_utm",
            "args": '{"latitude": 48.58, "longitude": 7.75}',
            "expect_valid": True,
            "expect_key": "latitude",
        },
    ]


def _seed_layer(store: LayerStore, name: str) -> None:
    store.save_layer(
        {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [7.7511, 48.5819]},
                    "properties": {"a": 10, "b": 20},
                }
            ],
        },
        name=name,
        source_tool="harness_eval",
    )


def _matches_expected_value(actual_v: Any, expected_v: Any) -> bool:
    if isinstance(expected_v, bool):
        return isinstance(actual_v, bool) and actual_v is expected_v
    if isinstance(actual_v, bool):
        return False
    if isinstance(expected_v, int):
        return isinstance(actual_v, int) and actual_v == expected_v
    if isinstance(expected_v, float):
        return isinstance(actual_v, float) and actual_v == expected_v
    if isinstance(expected_v, str):
        return isinstance(actual_v, str) and actual_v == expected_v
    return actual_v == expected_v


def evaluate_arg_validation_and_repair(
    validator_fn: Optional[Callable[[ToolRegistry, LayerStore, str, Any], Dict[str, Any]]] = None,
    registry: Optional[ToolRegistry] = None,
) -> Dict[str, Any]:
    """Evaluate 15 pre-execution validation, alias repair, coercion, and diagnostic cases."""
    reg = registry or create_registry()
    fn = validator_fn or _baseline_validator
    passed = 0
    failed_cases: List[Dict[str, Any]] = []
    cases = _repair_cases()

    for case in cases:
        store = LayerStore()
        if case.get("setup_layer"):
            _seed_layer(store, str(case["setup_layer"]))
        res = fn(reg, store, case["tool"], case["args"])
        ok = bool(res.get("valid")) == bool(case["expect_valid"])
        if ok and case.get("expect_key"):
            ok = case["expect_key"] in (res.get("args") or {})
        if ok and case.get("expect_val"):
            k, expected_v = case["expect_val"]
            actual_v = (res.get("args") or {}).get(k)
            ok = _matches_expected_value(actual_v, expected_v)
        if ok and case.get("expect_hint"):
            blob = json.dumps(res, ensure_ascii=False).lower()
            ok = case["expect_hint"].lower() in blob
        if ok:
            passed += 1
        else:
            failed_cases.append({"case": case["name"], "result": res})

    total = len(cases)
    return {
        "case_count": total,
        "passed": passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "failed_cases": failed_cases,
    }


def _check_json_ok(raw: Optional[str]) -> Tuple[bool, str]:
    if not raw:
        return False, "Empty tool output"
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        return False, f"Invalid JSON: {exc}"
    if isinstance(parsed, dict) and parsed.get("error"):
        return False, str(parsed.get("error"))
    return True, "ok"


_FIXTURES_SKIPPED = "example fixtures (examples/) are not part of the installed package; run from a source checkout"


def _fixtures_available() -> bool:
    return (_REPO_ROOT / "examples" / "args").is_dir()


def _load_json_args(rel_path: str) -> Dict[str, Any]:
    return json.loads((_REPO_ROOT / rel_path).read_text(encoding="utf-8"))


def evaluate_e2e_workflows(registry: Optional[ToolRegistry] = None) -> Dict[str, Any]:
    """Run real offline geospatial workflows on empirical repo fixtures."""
    if not _fixtures_available():
        return {
            "workflow_count": 0, "passed": 0, "pass_rate": 0.0, "total_ms": 0.0, "results": [],
            "skipped": _FIXTURES_SKIPPED,
        }
    reg = registry or create_registry()
    store = LayerStore()
    set_default_store(store)
    t0 = time.perf_counter()
    results: List[Dict[str, Any]] = []

    checks: List[Tuple[str, Callable[[], Tuple[bool, str]]]] = [
        (
            "strasbourg_pipeline_chaining",
            lambda: _check_json_ok(
                reg.invoke(
                    "run_spatial_pipeline",
                    _load_json_args("examples/args/pipeline_strasbourg_stops.json"),
                    layer_store=store,
                )
            ),
        ),
        (
            "urban_2sfca_strasbourg",
            lambda: _check_json_ok(
                reg.invoke(
                    "calculate_two_step_fca_accessibility",
                    _load_json_args("examples/args/urban_2sfca_strasbourg.json"),
                    layer_store=store,
                )
            ),
        ),
        (
            "pysal_lisa_strasbourg_hex",
            lambda: _check_json_ok(
                reg.invoke(
                    "local_morans_i_lisa",
                    {
                        "geojson": str(_REPO_ROOT / "examples/strasbourg_hex_grid_1km.geojson"),
                        "value_field": "point_count",
                        "permutations": 99,
                    },
                    layer_store=store,
                )
            ),
        ),
        (
            "rs_pca_vosges_terrain",
            lambda: _check_json_ok(
                reg.invoke(
                    "calculate_pca_spectral_bands",
                    _load_json_args("examples/args/pca_vosges_terrain.json"),
                    layer_store=store,
                )
            ),
        ),
        (
            "rs_ndvi_phenology_austin",
            lambda: _check_json_ok(
                reg.invoke(
                    "analyze_ndvi_phenology_timeseries",
                    _load_json_args("examples/args/phenology_austin_solar.json"),
                    layer_store=store,
                )
            ),
        ),
        (
            "validate_geojson_rfc7946",
            lambda: _check_json_ok(
                reg.invoke(
                    "validate_geojson_schema",
                    {
                        "geojson": str(_REPO_ROOT / "examples/strasbourg_tram_stops.geojson"),
                        "required_properties": ["name"],
                    },
                    layer_store=store,
                )
            ),
        ),
    ]

    passed = 0
    for wf_name, wf_fn in checks:
        w_start = time.perf_counter()
        ok, detail = wf_fn()
        if ok:
            passed += 1
        results.append(
            {
                "workflow": wf_name,
                "ok": ok,
                "detail": detail,
                "ms": round((time.perf_counter() - w_start) * _MS_PER_SEC, 2),
            }
        )

    total = len(checks)
    return {
        "workflow_count": total,
        "passed": passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "total_ms": round((time.perf_counter() - t0) * _MS_PER_SEC, 2),
        "results": results,
    }


def evaluate_cache_speedup(registry: Optional[ToolRegistry] = None) -> Dict[str, Any]:
    """Verify TTL cache miss->hit behavior and speedup on deterministic workflows."""
    if not _fixtures_available():
        return {
            "workloads": 0, "warm_hits": 0, "cold_ms": 0.0, "warm_ms": 0.0, "speedup_factor": 0.0,
            "cache_stats": {}, "skipped": _FIXTURES_SKIPPED,
        }
    reg = registry or create_registry()
    cache = ToolResponseCache()
    workloads = [
        ("calculate_two_step_fca_accessibility", _load_json_args("examples/args/urban_2sfca_strasbourg.json")),
        ("calculate_pca_spectral_bands", _load_json_args("examples/args/pca_vosges_terrain.json")),
        ("analyze_ndvi_phenology_timeseries", _load_json_args("examples/args/phenology_austin_solar.json")),
        ("query_sun_moon_ephemeris", {"lat": 48.5819, "lon": 7.7511, "date_utc": "2026-06-21"}),
    ]

    t_cold0 = time.perf_counter()
    for tname, targs in workloads:
        assert is_cacheable_tool(tname, targs)
        assert cache.get(tname, targs) is None
        t0 = time.perf_counter()
        out = reg.invoke(tname, targs) or ""
        cache.put(tname, targs, out, elapsed_ms=(time.perf_counter() - t0) * _MS_PER_SEC)
    cold_ms = (time.perf_counter() - t_cold0) * _MS_PER_SEC

    t_warm0 = time.perf_counter()
    warm_hits = 0
    for tname, targs in workloads:
        if cache.get(tname, targs) is not None:
            warm_hits += 1
    warm_ms = max(0.01, (time.perf_counter() - t_warm0) * _MS_PER_SEC)

    return {
        "workloads": len(workloads),
        "warm_hits": warm_hits,
        "cold_ms": round(cold_ms, 2),
        "warm_ms": round(warm_ms, 2),
        "speedup_factor": round(cold_ms / warm_ms, 1),
        "cache_stats": cache.stats(),
    }


def run_harness_eval(
    *,
    top_k: int = _DEFAULT_TOP_K,
    registry: Optional[ToolRegistry] = None,
    router_fn: Optional[Callable[[str, ToolRegistry, int], List[ToolDefinition]]] = None,
    validator_fn: Optional[Callable[[ToolRegistry, LayerStore, str, Any], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run all empirical harness audits (schema, train and held-out routing, repair, E2E, cache)."""
    reg = registry or create_registry()
    score_fn: Optional[Callable[[str], float]] = None
    if router_fn is None or validator_fn is None:
        try:
            from humboldt_geoai import agent_harness

            router = agent_harness.ToolRouter(reg)
            if router_fn is None:

                def router_fn(query: str, _reg: ToolRegistry, k: int) -> List[ToolDefinition]:
                    return router.select_tools(query, top_k=k)

                score_fn = router.top_score
            validator_fn = validator_fn or agent_harness.validate_and_repair_call
        except ImportError:
            router_fn = router_fn or _naive_substring_router
            validator_fn = validator_fn or _baseline_validator

    train_routing = evaluate_tool_routing(router_fn=router_fn, registry=reg, top_k=top_k)
    train_routing["split"] = "train"
    return {
        "schema_audit": audit_tool_schemas(reg),
        "routing_eval": train_routing,
        "routing_heldout": evaluate_heldout_routing(router_fn=router_fn, registry=reg, top_k=top_k, score_fn=score_fn),
        "arg_repair_eval": evaluate_arg_validation_and_repair(validator_fn=validator_fn, registry=reg),
        "e2e_workflows": evaluate_e2e_workflows(reg),
        "cache_eval": evaluate_cache_speedup(reg),
    }


def _format_heldout_lines(held: Optional[Dict[str, Any]]) -> List[str]:
    if not held:
        return []
    para = held["paraphrase"]
    multi = held["multi_tool"]
    amb = held["ambiguous"]
    neg = held["negative"]
    lines = [
        f"Routing HELD-OUT paraphrases ({para['benchmark_size']} prompts, never tuned on): "
        f"Recall@{para['top_k']}={para['recall_at_k']:.4f}, Recall@5={para['recall_at_5']:.4f}, "
        f"Top1={para['top1_accuracy']:.4f}, MRR={para['mrr']:.4f}",
        f"Held-out multi-tool ({multi['prompt_count']} prompts): all tools in top-{para['top_k']}="
        f"{multi['all_tools_in_top_k']:.4f}, mean coverage={multi['mean_coverage']:.4f}",
        f"Held-out ambiguous ({amb['prompt_count']} prompts): top1 acceptable={amb['top1_acceptable']:.4f}, "
        f"any acceptable in top-{para['top_k']}={amb['any_acceptable_in_top_k']:.4f}",
    ]
    if neg.get("skipped"):
        lines.append(f"Held-out negatives ({neg['prompt_count']} prompts): skipped ({neg['skipped']})")
    else:
        lines.append(
            f"Held-out negatives ({neg['prompt_count']} prompts): score AUC={neg['auc']:.4f} "
            f"(mean top score {neg['mean_negative_score']} vs {neg['mean_positive_score']} for real requests)"
        )
    return lines


def format_eval_summary(report: Dict[str, Any]) -> str:
    """Return a concise multi-line text summary of a harness eval report."""
    sa = report["schema_audit"]
    rt = report["routing_eval"]
    ar = report["arg_repair_eval"]
    e2e = report["e2e_workflows"]
    ce = report.get("cache_eval") or {}
    rt_line = (
        f"Routing train Top-{rt['top_k']} ({rt['benchmark_size']} prompts, tuned on): "
        f"Recall@K={rt['recall_at_k']:.4f}, "
        f"Recall@5={rt['recall_at_5']:.4f}, Top1={rt['top1_accuracy']:.4f}, MRR={rt['mrr']:.4f}, "
        f"Tokens=~{rt['avg_routed_est_tokens']} (-{rt['token_reduction_pct']}%)"
    )
    sa_line = (
        f"Schema gaps: missing_types={sa['missing_param_types']}, "
        f"missing_param_desc={sa['missing_param_descriptions']}, bad_req={sa['invalid_required_fields']}"
    )
    e2e_line = (
        f"E2E workflows: skipped ({e2e['skipped']})"
        if e2e.get("skipped")
        else f"E2E workflows: {e2e['passed']}/{e2e['workflow_count']} ({e2e['pass_rate']:.2%}, {e2e['total_ms']} ms)"
    )
    cache_line = (
        "Cache speedup: skipped (fixtures not installed)"
        if ce.get("skipped")
        else (
            f"Cache speedup: {ce.get('warm_hits', 0)}/{ce.get('workloads', 0)} hits "
            f"({ce.get('cold_ms', 0)} ms -> {ce.get('warm_ms', 0)} ms, {ce.get('speedup_factor', 0)}x)"
        )
    )
    held_lines = _format_heldout_lines(report.get("routing_heldout"))
    return "\n".join(
        [
            f"Tools: {sa['tool_count']} | Full schema tokens: ~{sa['est_tokens']} ({sa['schema_bytes']} B)",
            sa_line,
            rt_line,
            *held_lines,
            f"Arg validation & coercion: {ar['passed']}/{ar['case_count']} ({ar['pass_rate']:.2%})",
            e2e_line,
            cache_line,
        ]
    )
