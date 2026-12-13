"""Tests for v0.7.0 offline geospatial, attribute, raster, geostatistical, and planetary toolboxes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from humboldt_geoai import attribute_tools
from humboldt_geoai import geometry_design_tools
from humboldt_geoai import geostatistics_tools
from humboldt_geoai import landscape_metrics_tools
from humboldt_geoai import planetary_grid_tools
from humboldt_geoai import raster_analysis_tools
from humboldt_geoai import safe_expression
from humboldt_geoai import spatial_relationships_tools
from humboldt_geoai.tool_registry import ToolRegistry

EXAMPLES = REPO_ROOT / "examples"
HEX_PATH = str(EXAMPLES / "strasbourg_hex_grid_1km.geojson")
QUAKES_PATH = str(EXAMPLES / "usgs_earthquakes_m45_30d.geojson")
STOPS_PATH = str(EXAMPLES / "strasbourg_tram_stops.geojson")
CATHEDRAL_BUF_PATH = str(EXAMPLES / "strasbourg_cathedral_1km.geojson")
KILI_DEM_PATH = EXAMPLES / "args" / "kilimanjaro_dem_32x32.json"

ALL_NEW_OFFLINE_MODULES = [
    attribute_tools,
    geometry_design_tools,
    raster_analysis_tools,
    landscape_metrics_tools,
    geostatistics_tools,
    spatial_relationships_tools,
    planetary_grid_tools,
]


def _load_kili_dem() -> dict:
    return json.loads(KILI_DEM_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# safe_expression
# ---------------------------------------------------------------------------


def test_safe_expression_evaluates_math_and_rejects_unsafe_syntax():
    env = {"a": np.array([4.0, 9.0, 0.0]), "b": np.array([2.0, 3.0, 0.0])}
    res = safe_expression.evaluate_expression("where(b > 0, sqrt(a) / b, 0)", env)
    np.testing.assert_allclose(res, [1.0, 1.0, 0.0])
    assert safe_expression.expression_names("a + pi * cos(b)") == {"a", "b"}

    for bad in ("__import__('os')", "a.__class__", "unknown_var + 1", "abs(x=1)", ""):
        with pytest.raises(ValueError):
            safe_expression.evaluate_expression(bad, env)


# ---------------------------------------------------------------------------
# attribute_tools
# ---------------------------------------------------------------------------


def test_summarize_attributes_grouped_and_frequency():
    overall = json.loads(
        attribute_tools.summarize_attributes(HEX_PATH, fields="point_count", statistics="count,sum,mean,max")
    )
    assert overall["groups"][0]["fields"]["point_count"]["sum"] == 80.0
    assert overall["groups"][0]["fields"]["point_count"]["max"] == 10.0

    grouped = json.loads(
        attribute_tools.summarize_attributes(
            QUAKES_PATH, fields=["magnitude"], group_by="magnitude_type", sort_groups_by="count"
        )
    )
    assert grouped["groups"][0]["group"] == "mb"
    assert grouped["groups"][0]["count"] == 150
    assert grouped["overall"]["magnitude"]["count"] == 200


def test_calculate_field_with_geometry_vars_and_errors():
    res = json.loads(attribute_tools.calculate_field(HEX_PATH, "point_count / _area_km2", "stops_per_km2"))
    assert res["properties"]["computed_count"] == 77
    assert res["features"][0]["properties"]["stops_per_km2"] == 0.0

    err = json.loads(attribute_tools.calculate_field(HEX_PATH, "missing_col + 1", "out"))
    assert "error" in err


def test_attribute_join_csv_left_inner_and_duplicates():
    fc = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [7.7, 48.5]}, "properties": {"iso": "FRA", "name": "France"}},
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [7.8, 48.6]}, "properties": {"iso": "DEU", "name": "Germany"}},
        ],
    }
    csv_table = "iso3,name,pop_m\nfra,French Republic,68.0\n"
    left = json.loads(attribute_tools.attribute_join(fc, csv_table, "iso", "iso3", join_type="left"))
    assert left["properties"]["matched_features"] == 1
    assert left["properties"]["unmatched_features"] == 1
    assert "name" in left["properties"]["renamed_fields"]
    assert left["features"][0]["properties"]["name_joined"] == "French Republic"

    inner = json.loads(attribute_tools.attribute_join(fc, csv_table, "iso", "iso3", join_type="inner"))
    assert len(inner["features"]) == 1

    dup_err = json.loads(
        attribute_tools.attribute_join(fc, [{"iso3": "FRA", "v": 1}, {"iso3": "FRA", "v": 2}], "iso", "iso3")
    )
    assert "error" in dup_err


# ---------------------------------------------------------------------------
# geometry_design_tools
# ---------------------------------------------------------------------------


def test_calculate_shape_metrics_hex_and_line():
    res = json.loads(geometry_design_tools.calculate_shape_metrics(HEX_PATH))
    assert res["properties"]["feature_count"] == 77
    first = res["features"][0]["properties"]
    assert 0.89 < first["polsby_popper"] < 0.92
    assert first["convexity_solidity"] == 1.0

    route = json.loads(
        geometry_design_tools.calculate_shape_metrics(str(EXAMPLES / "strasbourg_station_to_cathedral_route.geojson"))
    )
    assert route["features"][0]["properties"]["sinuosity"] >= 1.0


def test_generate_sampling_locations_methods_and_seed():
    r1 = json.loads(geometry_design_tools.generate_sampling_locations(HEX_PATH, 30, method="random", seed=123))
    r2 = json.loads(geometry_design_tools.generate_sampling_locations(HEX_PATH, 30, method="random", seed=123))
    assert r1["properties"]["generated_points"] == 30
    assert r1["features"] == r2["features"]

    syst = json.loads(geometry_design_tools.generate_sampling_locations(CATHEDRAL_BUF_PATH, 25, method="systematic", seed=5))
    strat = json.loads(geometry_design_tools.generate_sampling_locations(CATHEDRAL_BUF_PATH, 25, method="stratified", seed=5))
    assert syst["properties"]["generated_points"] > 0
    assert strat["properties"]["generated_points"] == 25


# ---------------------------------------------------------------------------
# raster_analysis_tools & landscape_metrics_tools
# ---------------------------------------------------------------------------


def test_raster_focal_reclass_lcp_and_algebra_on_real_dem():
    dem = _load_kili_dem()
    grid = dem["elevation_grid"]

    focal = json.loads(raster_analysis_tools.raster_focal_statistics(grid, statistic="mean", radius_cells=1))
    assert focal["footprint_cells"] == 5
    assert focal["result_stats"]["valid_cells"] == 1024

    reclass = json.loads(
        raster_analysis_tools.raster_reclassify(
            grid, method="equal_interval", n_classes=4, cell_size_meters=dem["cell_size_meters"]
        )
    )
    assert len(reclass["classes"]) == 4

    lcp = json.loads(
        raster_analysis_tools.calculate_least_cost_path(
            grid,
            start=[31, 0],
            end=[15, 15],
            mode="tobler",
            cell_size_meters=dem["cell_size_meters"],
            georeference=[dem["origin_lon"], dem["origin_lat"], dem["cell_size_deg"]],
        )
    )
    assert lcp["properties"]["total_ascent_m"] > 3000.0
    assert lcp["features"][0]["geometry"]["type"] == "LineString"

    alg = json.loads(raster_analysis_tools.raster_map_algebra("where(elev > 4000, 1, 0)", {"elev": grid}))
    assert 0.0 < alg["result_stats"]["mean"] < 1.0


def test_calculate_landscape_metrics_exact_hand_grid():
    hand = [[1, 1, 2, 2], [1, 1, 2, 2], [3, 3, 3, 3], [3, 3, 3, 3]]
    res = json.loads(landscape_metrics_tools.calculate_landscape_metrics(hand, cell_size_meters=100))
    assert res["landscape"]["patch_count_np"] == 3
    assert res["landscape"]["total_area_ha"] == 16.0
    assert res["landscape"]["total_edge_te_m"] == 600.0
    assert res["landscape"]["largest_patch_index_lpi"] == 50.0


# ---------------------------------------------------------------------------
# geostatistics_tools & spatial_relationships_tools
# ---------------------------------------------------------------------------


def test_ordinary_kriging_and_gwr_on_real_data():
    dem = _load_kili_dem()
    grid = np.array(dem["elevation_grid"], dtype=float)
    lon0, lat0, step = dem["origin_lon"], dem["origin_lat"], dem["cell_size_deg"]
    feats = [
        {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [lon0 + (c + 0.5) * step, lat0 - (r + 0.5) * step]},
            "properties": {"elev": float(grid[r, c])},
        }
        for r in range(0, 32, 4)
        for c in range(0, 32, 4)
    ]
    samples = {"type": "FeatureCollection", "features": feats}
    krig = json.loads(geostatistics_tools.ordinary_kriging_interpolation(samples, "elev", grid_size=6))
    assert krig["properties"]["feature_count"] == 36
    assert krig["properties"]["loocv"]["r_squared"] > 0.8

    quakes = json.loads(Path(QUAKES_PATH).read_text(encoding="utf-8"))
    regional = [
        f
        for f in quakes["features"]
        if 120 <= f["geometry"]["coordinates"][0] <= 150 and 20 <= f["geometry"]["coordinates"][1] <= 50
    ]
    gwr = json.loads(
        geostatistics_tools.geographically_weighted_regression(
            {"type": "FeatureCollection", "features": regional}, "magnitude", ["depth_km"]
        )
    )
    assert gwr["properties"]["feature_count"] == len(regional)
    assert "ols_comparison" in gwr["properties"]


def test_gearys_c_and_find_nearest_features():
    geary = json.loads(
        spatial_relationships_tools.spatial_autocorrelation_gearys_c(
            HEX_PATH, "point_count", weights="queen", permutations=99, seed=42
        )
    )
    assert geary["gearys_c"] < 1.0
    assert geary["permutation_test"]["p_value_two_sided"] <= 0.05

    cathedral = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [7.7510521, 48.5818885]},
                "properties": {"name": "Strasbourg Cathedral"},
            }
        ],
    }
    near = json.loads(spatial_relationships_tools.find_nearest_features(cathedral, STOPS_PATH, k_nearest=3))
    assert near["properties"]["match_count"] == 3
    assert near["features"][0]["geometry"]["type"] == "LineString"
    assert near["features"][0]["properties"]["distance_m"] < 400.0


# ---------------------------------------------------------------------------
# planetary_grid_tools & schema verification
# ---------------------------------------------------------------------------


def test_planetary_geodesy_and_grid_reference_roundtrips():
    mars = json.loads(
        planetary_grid_tools.planetary_geodesy("mars", "distance", [[18.65, -133.8, -14.6, 175.5]])
    )
    assert 3500.0 < mars["results"][0]["distance_km"] < 3600.0

    mgrs_enc = json.loads(planetary_grid_tools.grid_reference_convert("mgrs", "encode", 48.8566, 2.3522, precision=5))
    mgrs_dec = json.loads(planetary_grid_tools.grid_reference_convert("mgrs", "decode", code=mgrs_enc["mgrs"]))
    assert abs(mgrs_dec["cell_center"]["latitude"] - 48.8566) < 0.001
    assert abs(mgrs_dec["cell_center"]["longitude"] - 2.3522) < 0.001

    bergen = json.loads(planetary_grid_tools.grid_reference_convert("utm", "encode", 60.3913, 5.3221))
    svalbard = json.loads(planetary_grid_tools.grid_reference_convert("utm", "encode", 78.2232, 15.6267))
    assert bergen["zone"] == 32
    assert svalbard["zone"] == 33

    mh = json.loads(planetary_grid_tools.grid_reference_convert("maidenhead", "encode", 48.5819, 7.7511, precision=6))
    assert mh["locator"] == "JN38vn"


def test_all_new_offline_tool_schemas_are_valid():
    reg = ToolRegistry()
    for mod in ALL_NEW_OFFLINE_MODULES:
        mod.register_tools(reg)
    assert len(reg.list_tool_names()) == 16
    for name in reg.list_tool_names():
        tool = reg.get_tool(name)
        assert tool is not None
        params = tool.parameters
        assert params.get("type") == "object"
        props = params.get("properties") or {}
        for req in params.get("required") or []:
            assert req in props, f"{name}: required '{req}' missing from properties"
