"""Tests for v0.8.0 workflow, urban geography, RS time-series, and live space/OSM tools."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from humboldt_geoai import layer_store
from humboldt_geoai import live_space_geo_tools as lsg
from humboldt_geoai import rs_timeseries_tools as rst
from humboldt_geoai import urban_carto_tools as uct
from humboldt_geoai import workflow_tools as wt
from humboldt_geoai.tool_registry import ToolRegistry

EXAMPLES = REPO_ROOT / "examples"
ARGS = EXAMPLES / "args"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "live_space_geo_tools"
JSON_TYPES = {"string", "integer", "number", "boolean", "array", "object"}


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# workflow_tools
# ---------------------------------------------------------------------------


def test_run_spatial_pipeline_multi_step_and_errors(tmp_path):
    layer_store.set_default_store(layer_store.LayerStore(workspace_dir=str(tmp_path)))
    args = _load(ARGS / "pipeline_strasbourg_stops.json")
    res = json.loads(wt.run_spatial_pipeline(**args))
    assert res["status"] == "completed"
    assert res["executed_steps"] == 2
    assert res["failed_steps"] == 0
    assert res["last_layer_handle"] == "@tram_shapes"
    assert res["steps"][0]["feature_count"] == 80
    assert res["steps"][1]["feature_count"] == 80

    # Block recursive calls and bad tools
    bad = json.loads(wt.run_spatial_pipeline([{"tool": "run_spatial_pipeline", "args": {}}]))
    assert bad["status"] == "failed"
    assert bad["failed_steps"] == 1
    assert "error" in json.loads(wt.run_spatial_pipeline([]))


def test_validate_geojson_schema_real_and_winding_detection():
    good = json.loads(
        wt.validate_geojson_schema(
            str(EXAMPLES / "strasbourg_hex_grid_1km.geojson"),
            required_properties=["point_count", "area_sq_km"],
            expected_geometry_types=["Polygon"],
        )
    )
    assert good["rfc7946_compliant"] is True
    assert good["feature_count"] == 77

    # Clockwise outer ring violates RFC 7946 right-hand rule
    cw_poly = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[7.7, 48.5], [7.7, 48.6], [7.8, 48.6], [7.8, 48.5], [7.7, 48.5]]],
                },
                "properties": {},
            }
        ],
    }
    bad = json.loads(wt.validate_geojson_schema(cw_poly, required_properties=["name"]))
    assert bad["rfc7946_compliant"] is False
    assert bad["winding_order_issues"] == 1


# ---------------------------------------------------------------------------
# urban_carto_tools
# ---------------------------------------------------------------------------


def test_2sfca_huff_segregation_and_great_circle_arcs():
    fca = json.loads(uct.calculate_two_step_fca_accessibility(**_load(ARGS / "urban_2sfca_strasbourg.json")))
    assert fca["properties"]["demand_count"] == 77
    assert fca["properties"]["max_accessibility"] > 0.0

    huff = json.loads(uct.compute_huff_gravity_model(**_load(ARGS / "urban_huff_strasbourg.json")))
    assert huff["properties"]["demand_count"] == 77
    share_sum = sum(c["market_share_pct"] for c in huff["properties"]["centers"])
    assert abs(share_sum - 100.0) < 0.05

    seg = json.loads(uct.calculate_spatial_segregation_indices(**_load(ARGS / "segregation_strasbourg_hex.json")))
    d_idx = seg["properties"]["dissimilarity_index_d"]
    assert 0.0 <= d_idx <= 1.0
    assert "lq_group_a" in seg["features"][0]["properties"]

    # Great-circle arcs including an antimeridian crossing (Tokyo -> San Francisco)
    arcs = json.loads(
        uct.generate_great_circle_arcs(
            [
                {"name": "SFO-HND", "from_lat": 37.6213, "from_lon": -122.379, "to_lat": 35.5494, "to_lon": 139.7798},
                {"name": "SXB-HOU", "from_lat": 48.5819, "from_lon": 7.7511, "to_lat": 29.7604, "to_lon": -95.3698},
            ],
            num_points=40,
        )
    )
    assert arcs["properties"]["arc_count"] == 2
    assert arcs["features"][0]["properties"]["crosses_antimeridian"] is True
    assert arcs["features"][0]["geometry"]["type"] == "MultiLineString"
    assert 8200.0 < arcs["features"][0]["properties"]["distance_km"] < 8400.0


# ---------------------------------------------------------------------------
# rs_timeseries_tools
# ---------------------------------------------------------------------------


def test_pca_kmeans_and_ndvi_phenology():
    pca = json.loads(rst.calculate_pca_spectral_bands(**_load(ARGS / "pca_vosges_terrain.json")))
    assert pca["n_components"] == 2
    assert abs(pca["cumulative_variance_ratio"][-1] - 1.0) <= 0.15
    assert len(pca["component_grids"]["PC1"]) == 5

    km = json.loads(rst.unsupervised_kmeans_raster(**_load(ARGS / "kmeans_vosges_terrain.json")))
    assert km["n_clusters"] == 3
    assert sum(c["pixel_count"] for c in km["classes"]) == 25

    pheno = json.loads(rst.analyze_ndvi_phenology_timeseries(**_load(ARGS / "phenology_austin_solar.json")))
    assert pheno["observation_count"] == 12
    assert pheno["phenology"]["peak_of_season_date"] == "2024-07-15"
    assert pheno["phenology"]["length_of_season_days"] > 150.0

    # Monotonically rising sequence must trigger significant increasing Mann-Kendall trend
    dates = [f"2020-0{i}-01" for i in range(1, 10)]
    vals = [0.20, 0.25, 0.30, 0.36, 0.42, 0.48, 0.55, 0.62, 0.70]
    trend_res = json.loads(rst.analyze_ndvi_phenology_timeseries(dates, vals))
    assert trend_res["trend"]["trend_direction"] == "increasing"
    assert trend_res["trend"]["p_value_two_sided"] < 0.01


# ---------------------------------------------------------------------------
# live_space_geo_tools (pure parsers on real captured fixtures + offline ephemeris)
# ---------------------------------------------------------------------------


def test_iss_parser_on_real_fixture_and_validation():
    raw_iss = _load(FIXTURES / "iss_25544.json")
    coll = lsg._build_iss_collection(raw_iss, observer=(48.5819, 7.7511))
    assert coll["type"] == "FeatureCollection"
    assert coll["properties"]["operation"] == "query_iss_position_and_passes"
    assert len(coll["features"]) == 2
    pt_props = coll["features"][0]["properties"]
    assert pt_props["norad_id"] == 25544
    assert "observer_pass" in pt_props
    assert coll["features"][1]["geometry"]["type"] == "Polygon"

    assert "error" in json.loads(lsg.query_iss_position_and_passes(lat=48.5))
    assert "error" in json.loads(lsg.query_iss_position_and_passes(lat=95.0, lon=0.0))


def test_sun_moon_ephemeris_offline_accuracy():
    res = json.loads(lsg.query_sun_moon_ephemeris(48.5819, 7.7511, "2026-12-10T12:00:00Z"))
    assert res["operation"] == "query_sun_moon_ephemeris"
    assert 15.0 < res["solar"]["altitude_deg"] < 25.0
    assert res["solar"]["sunrise_utc"] is not None
    assert 0.0 <= res["lunar"]["illumination_fraction"] <= 1.0
    assert "error" in json.loads(lsg.query_sun_moon_ephemeris(120.0, 0.0))


def test_overpass_summary_parser_on_real_fixture():
    raw_ov = _load(FIXTURES / "overpass_strasbourg.json")
    parsed = lsg._parse_overpass_summary(raw_ov, 48.5818885, 7.7510521, 250)
    assert parsed["operation"] == "query_overpass_landuse_summary"
    assert parsed["total_elements_returned"] == len(raw_ov["elements"])
    assert parsed["counts"]["buildings"] > 0
    assert parsed["counts"]["amenities"] > 0
    assert "error" in json.loads(lsg.query_overpass_landuse_summary(95.0, 7.75))


# ---------------------------------------------------------------------------
# Schema check for all 12 v0.8.0 tools
# ---------------------------------------------------------------------------


def test_all_v08_tools_register_valid_schemas():
    reg = ToolRegistry()
    for mod in (wt, uct, rst, lsg):
        mod.register_tools(reg)
    assert len(reg.list_tool_names()) == 12
    for name in reg.list_tool_names():
        tool = reg.get_tool(name)
        assert tool is not None and tool.description
        props = tool.parameters.get("properties") or {}
        for req in tool.parameters.get("required") or []:
            assert req in props, f"{name}: required '{req}' missing from properties"
        json.dumps(tool.parameters)
