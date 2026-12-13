"""Tests for analysis_extras_tools.py using real Strasbourg & Kilimanjaro fixtures."""

from __future__ import annotations

import json
import math
from pathlib import Path

from humboldt_geoai.analysis_extras_tools import (
    central_tendency_metrics,
    euclidean_distance_raster,
    hypsometric_analysis,
    locate_points_along_route,
    raster_aggregate_resample,
    tabulate_intersection,
)
from humboldt_geoai.tool_registry import create_registry

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAM_PATH = str(REPO_ROOT / "examples" / "strasbourg_tram_stops.geojson")
ROUTE_PATH = str(REPO_ROOT / "examples" / "strasbourg_station_to_cathedral_route.geojson")
HEX_PATH = str(REPO_ROOT / "examples" / "strasbourg_hex_grid_1km.geojson")
CATHEDRAL_PATH = str(REPO_ROOT / "examples" / "strasbourg_cathedral_1km.geojson")
KILI_PATH = REPO_ROOT / "examples" / "args" / "kilimanjaro_dem_32x32.json"
EDT_PATH = REPO_ROOT / "examples" / "args" / "edt_kilimanjaro_summit.json"


def test_analysis_extras_tools_registered():
    reg = create_registry()
    expected = {
        "central_tendency_metrics",
        "tabulate_intersection",
        "locate_points_along_route",
        "euclidean_distance_raster",
        "raster_aggregate_resample",
        "hypsometric_analysis",
    }
    assert expected.issubset(set(reg.list_tool_names()))


def test_central_tendency_tabulate_and_route_locate():
    ct = json.loads(central_tendency_metrics(TRAM_PATH))
    kinds = [f["properties"]["metric"] for f in ct["features"]]
    assert kinds == ["mean_center", "median_center", "central_feature", "standard_distance_circle"]
    assert ct["features"][0]["properties"]["standard_distance_m"] > 1000.0
    assert "error" in json.loads(central_tendency_metrics(TRAM_PATH, weight_field="nonexistent_weight"))

    tab = json.loads(tabulate_intersection(HEX_PATH, CATHEDRAL_PATH, zone_field="point_count", class_field="name"))
    assert tab["row_count"] >= 1
    assert all(0.0 < r["percent_of_zone"] <= 100.0 for r in tab["table"])
    assert "error" in json.loads(tabulate_intersection(HEX_PATH, CATHEDRAL_PATH, zone_field="", class_field="name"))

    lr = json.loads(locate_points_along_route(ROUTE_PATH, TRAM_PATH, max_distance_meters=150.0))
    route_len = lr["properties"]["route_length_m"]
    assert lr["properties"]["matched_count"] >= 3
    for feat in lr["features"]:
        props = feat["properties"]
        assert 0.0 <= props["measure_m"] <= route_len
        assert props["offset_meters"] <= 150.0
        assert props["side"] in ("left", "right", "on_route")
    assert "error" in json.loads(locate_points_along_route(TRAM_PATH, TRAM_PATH))


def test_edt_aggregate_and_hypsometric_on_real_kilimanjaro_dem():
    edt_args = json.loads(EDT_PATH.read_text(encoding="utf-8"))
    edt = json.loads(
        euclidean_distance_raster(
            edt_args["grid"],
            edt_args["cell_size_meters"],
            source_value=edt_args["source_value"],
        )
    )
    assert edt["shape"] == [32, 32]
    assert edt["source_cell_count"] == 1
    assert edt["min_distance_m"] == 0.0
    assert edt["max_distance_m"] > 10000.0
    assert "error" in json.loads(euclidean_distance_raster(edt_args["grid"], 556.6, source_value=999))

    kili = json.loads(KILI_PATH.read_text(encoding="utf-8"))
    elev = kili["elevation_grid"]
    factor = 5
    agg = json.loads(raster_aggregate_resample(elev, factor=factor, method="mean"))
    assert agg["output_shape"] == [math.ceil(32 / factor), math.ceil(32 / factor)]
    assert agg["min_value"] >= 2092.0 and agg["max_value"] <= 5843.0
    assert "error" in json.loads(raster_aggregate_resample(elev, factor=1, method="mean"))

    hyp = json.loads(hypsometric_analysis(elev, bins=10))
    assert hyp["valid_cell_count"] == 1024
    assert 0.0 < hyp["hypsometric_integral"] < 1.0
    assert hyp["hypsometric_curve"][0]["relative_area"] == 1.0
    assert hyp["hypsometric_curve"][-1]["relative_area"] < 0.05
    assert "error" in json.loads(hypsometric_analysis(elev, bins=1))
