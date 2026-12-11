"""Empirical benchmark and recursive self-improvement evaluator for Humboldt GeoAI."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from layer_store import LayerStore, set_default_store
from tool_registry import ToolDefinition, ToolRegistry, create_registry

_CHARS_PER_TOKEN = 4
_DEFAULT_TOP_K = 12
_TOP_PREVIEW = 5
_MIN_WORD_LEN = 2
_MS_PER_SEC = 1000.0
_REPO_ROOT = Path(__file__).resolve().parent

ROUTING_BENCHMARK: List[Tuple[str, str]] = [
    ("Geocode Strasbourg Cathedral and Gare de Strasbourg", "geocode_locations"),
    ("What city and address are at 48.5819, 7.7511", "reverse_geocode_coordinates"),
    ("Convert 29.6519, -82.3248 to degrees minutes seconds DMS", "convert_dd_to_dms"),
    ("Calculate geodesic distance between Paris and Marrakech", "calculate_distance"),
    ("Download ADM0 country boundary polygon GeoJSON for France", "fetch_geo_boundaries"),
    ("Buffer Strasbourg tram stops by 500 meters in UTM", "buffer_geometry"),
    ("Create 3 concentric multi-ring buffer zones around a hospital", "generate_multi_ring_buffer"),
    ("Compute intersection spatial overlay between parks and flood zones", "spatial_overlay"),
    ("Join tram stops points into census hex polygons spatially", "spatial_join"),
    ("Validate GeoJSON RFC 7946 winding order and WGS84 bounds", "validate_geojson_schema"),
    ("Fix self-intersecting rings and invalid OGC geometries", "validate_and_repair_geometries"),
    ("Detect optimal WGS84 UTM EPSG zone for 48.58, 7.75", "detect_optimal_utm"),
    ("Generate antimeridian split great-circle flight arcs from SFO to Tokyo", "generate_great_circle_arcs"),
    ("Convert coordinates between WGS84 ECEF and local ENU", "convert_ecef_and_enu"),
    ("Encode latitude longitude into MGRS military grid reference", "grid_reference_convert"),
    ("Compute Mars great circle geodesic distance and horizon", "planetary_geodesy"),
    ("Run Local Moran's I LISA hotspot clusters HH LL HL LH", "local_morans_i_lisa"),
    ("Compute Getis-Ord Gi* hot spot z-scores on earthquake events", "hot_spot_analysis_getis_ord"),
    ("Classify choropleth values with Fisher-Jenks natural breaks", "classify_choropleth_breaks"),
    ("Interpolate elevation surface using Ordinary Kriging and variogram", "ordinary_kriging_interpolation"),
    ("Fit Geographically Weighted Regression GWR local coefficients", "geographically_weighted_regression"),
    ("Calculate spatial segregation Duncan Dissimilarity index", "calculate_spatial_segregation_indices"),
    ("Compute Huff gravity retail patronage probability and market share", "compute_huff_gravity_model"),
    ("Measure 2SFCA two-step floating catchment accessibility to transit", "calculate_two_step_fca_accessibility"),
    ("Compute slope aspect and hillshade from digital elevation model", "calculate_slope_aspect_hillshade"),
    (
        "Fill DEM depressions Priority-Flood and extract Strahler watersheds",
        "fill_depressions_and_delineate_watersheds",
    ),
    ("Compute curvature-corrected binary viewshed from summit observer", "calculate_viewshed_grid"),
    ("Calculate street driving route and duration via OSRM", "calculate_route"),
    ("Compute NDVI NDWI NDBI spectral indices and burn severity dNBR", "calculate_spectral_indices"),
    ("Run PCA principal component analysis across 3 raster bands", "calculate_pca_spectral_bands"),
    ("Unsupervised K-means landcover clustering on multi-band raster", "unsupervised_kmeans_raster"),
    ("Analyze NDVI phenology SOS POS EOS season dates and Mann-Kendall", "analyze_ndvi_phenology_timeseries"),
    ("Query live USGS M4.5+ earthquakes in the Pacific", "query_earthquakes"),
    ("Track live International Space Station ISS coordinates and visibility", "query_iss_position_and_passes"),
    ("Calculate sunrise sunset golden hour and moon phase ephemeris", "query_sun_moon_ephemeris"),
    ("Chain multiple spatial steps in one @layer pipeline workflow", "run_spatial_pipeline"),
    ("Query GBIF biodiversity wildlife observations near Strasbourg", "query_gbif_occurrences"),
    ("Check Copernicus CAMS air quality PM2.5 in Europe", "query_air_quality"),
    ("Query GloFAS watershed river flood discharge forecast", "query_watershed_flood_discharge"),
    ("Find nearby Wikipedia landmark articles around coordinates", "query_wikipedia_nearby"),
    ("Summarize OpenStreetMap Overpass urban landuse buildings parks", "query_overpass_landuse_summary"),
    ("Search Sentinel-2 STAC satellite imagery catalog", "search_stac_imagery"),
]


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
    """Iteration 0 baseline router counting simple query-word overlaps."""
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
) -> Dict[str, Any]:
    """Measure Recall@K, MRR, and schema token savings over the 36-prompt benchmark."""
    reg = registry or create_registry()
    fn = router_fn or _naive_substring_router
    full_bytes = len(json.dumps(reg.openai_tools(), ensure_ascii=False).encode("utf-8"))

    hits = 0
    rr_sum = 0.0
    selected_bytes_sum = 0
    misses: List[Dict[str, Any]] = []

    for prompt, expected_tool in ROUTING_BENCHMARK:
        selected = fn(prompt, reg, top_k)
        names = [t.name for t in selected]
        schemas = [
            {
                "type": "function",
                "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
            }
            for t in selected
        ]
        selected_bytes_sum += len(json.dumps(schemas, ensure_ascii=False).encode("utf-8"))
        if expected_tool in names:
            hits += 1
            rank = names.index(expected_tool) + 1
            rr_sum += 1.0 / rank
        else:
            misses.append({"prompt": prompt, "expected": expected_tool, "top_predicted": names[:_TOP_PREVIEW]})

    total = len(ROUTING_BENCHMARK)
    avg_bytes = round(selected_bytes_sum / total, 1) if total else 0.0
    reduction_pct = round(100.0 * (1.0 - (avg_bytes / full_bytes)), 2) if full_bytes else 0.0

    return {
        "benchmark_size": total,
        "top_k": top_k,
        "recall_at_k": round(hits / total, 4) if total else 0.0,
        "mrr": round(rr_sum / total, 4) if total else 0.0,
        "full_schema_bytes": full_bytes,
        "avg_routed_schema_bytes": avg_bytes,
        "avg_routed_est_tokens": int(avg_bytes // _CHARS_PER_TOKEN),
        "token_reduction_pct": reduction_pct,
        "miss_count": len(misses),
        "misses": misses,
    }


def _baseline_validator(
    registry: ToolRegistry,
    _store: LayerStore,
    tool_name: str,
    raw_args: Dict[str, Any],
) -> Dict[str, Any]:
    """Iteration 0 baseline validator before parameter repair or pre-checks."""
    tool = registry.get_tool(tool_name)
    if not tool:
        return {"valid": False, "error": f"Unknown tool: {tool_name}", "repairs": []}
    return {"valid": True, "args": dict(raw_args), "repairs": []}


def _repair_cases() -> List[Dict[str, Any]]:
    """Deterministic malformed tool-call test cases modeling real LLM slips."""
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


def evaluate_arg_validation_and_repair(
    validator_fn: Optional[Callable[[ToolRegistry, LayerStore, str, Dict[str, Any]], Dict[str, Any]]] = None,
    registry: Optional[ToolRegistry] = None,
) -> Dict[str, Any]:
    """Evaluate pre-execution validation, alias repair, and error diagnostics."""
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


def _load_json_args(rel_path: str) -> Dict[str, Any]:
    return json.loads((_REPO_ROOT / rel_path).read_text(encoding="utf-8"))


def evaluate_e2e_workflows(registry: Optional[ToolRegistry] = None) -> Dict[str, Any]:
    """Run real offline geospatial workflows on empirical repo fixtures."""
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


def run_harness_eval(
    *,
    top_k: int = _DEFAULT_TOP_K,
    registry: Optional[ToolRegistry] = None,
    router_fn: Optional[Callable[[str, ToolRegistry, int], List[ToolDefinition]]] = None,
    validator_fn: Optional[Callable[[ToolRegistry, LayerStore, str, Dict[str, Any]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run all 4 empirical harness audits and return a unified JSON report."""
    reg = registry or create_registry()
    if router_fn is None or validator_fn is None:
        try:
            import agent_harness

            router_fn = router_fn or agent_harness.route_tools
            validator_fn = validator_fn or agent_harness.validate_and_repair_call
        except ImportError:
            router_fn = router_fn or _naive_substring_router
            validator_fn = validator_fn or _baseline_validator

    return {
        "schema_audit": audit_tool_schemas(reg),
        "routing_eval": evaluate_tool_routing(router_fn=router_fn, registry=reg, top_k=top_k),
        "arg_repair_eval": evaluate_arg_validation_and_repair(validator_fn=validator_fn, registry=reg),
        "e2e_workflows": evaluate_e2e_workflows(reg),
    }


def format_eval_summary(report: Dict[str, Any]) -> str:
    """Return a concise multi-line text summary of a harness eval report."""
    sa = report["schema_audit"]
    rt = report["routing_eval"]
    ar = report["arg_repair_eval"]
    e2e = report["e2e_workflows"]
    rt_line = (
        f"Routing Top-{rt['top_k']}: Recall={rt['recall_at_k']:.4f}, "
        f"MRR={rt['mrr']:.4f}, Routed tokens=~{rt['avg_routed_est_tokens']} (-{rt['token_reduction_pct']}%)"
    )
    sa_line = (
        f"Schema gaps: missing_types={sa['missing_param_types']}, "
        f"missing_param_desc={sa['missing_param_descriptions']}, bad_req={sa['invalid_required_fields']}"
    )
    return "\n".join(
        [
            f"Tools: {sa['tool_count']} | Full schema tokens: ~{sa['est_tokens']} ({sa['schema_bytes']} B)",
            sa_line,
            rt_line,
            f"Arg validation & repair: {ar['passed']}/{ar['case_count']} ({ar['pass_rate']:.2%})",
            f"E2E offline workflows: {e2e['passed']}/{e2e['workflow_count']} "
            f"({e2e['pass_rate']:.2%}, {e2e['total_ms']} ms)",
        ]
    )
