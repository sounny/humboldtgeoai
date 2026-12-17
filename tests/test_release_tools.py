"""Analytical, edge-case, real-fixture, and @layer chaining tests for the 12 Pro GIS/RS tools."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from pyproj import Geod

from humboldt_geoai import geoprocessing_pro_tools as gp
from humboldt_geoai import layer_store as ls_mod
from humboldt_geoai import remote_sensing_pro_tools as rs
from humboldt_geoai import tool_registry
from humboldt_geoai.agent_harness import normalize_parameters_schema
from humboldt_geoai.layer_store import LayerStore, get_default_store

REPO_ROOT = Path(__file__).resolve().parent.parent

_GEOD = Geod(ellps="WGS84")


def _pro_registry() -> tool_registry.ToolRegistry:
    reg = tool_registry.ToolRegistry()
    gp.register_geoprocessing_pro_tools(reg)
    rs.register_remote_sensing_pro_tools(reg)
    return reg


# ---------------------------------------------------------------------------
# 1. Registration, Tool Count (150), and Schema Hygiene
# ---------------------------------------------------------------------------


def test_registration_count_and_schema_hygiene():
    reg = tool_registry.create_registry()
    names = reg.list_tool_names()
    assert len(names) == 150, f"Expected 150 total tools, got {len(names)}"

    pro_reg = _pro_registry()
    pro_names = pro_reg.list_tool_names()
    assert len(pro_names) == 12
    assert set(pro_names).issubset(set(names))
    for name in pro_names:
        tdef = pro_reg.get_tool(name)
        assert tdef is not None
        norm = normalize_parameters_schema(name, tdef.parameters)
        for pname, spec in norm["properties"].items():
            assert spec.get("type"), f"{name}.{pname} missing type"
            assert spec.get("description"), f"{name}.{pname} missing description"


# ---------------------------------------------------------------------------
# 2. Geoprocessing Pro Tools: Analytical & Edge Cases
# ---------------------------------------------------------------------------


def test_create_fishnet_and_graticule_modes_and_layer(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    store = LayerStore()
    reg = _pro_registry()

    bbox = [7.73, 48.57, 7.77, 48.59]
    res = json.loads(gp.create_fishnet_and_graticule(bbox=bbox, mode="fishnet_polygons", rows=3, cols=4, include_centroids=True))
    cells = [f for f in res["features"] if f["properties"]["role"] == "cell"]
    centroids = [f for f in res["features"] if f["properties"]["role"] == "centroid"]
    assert len(cells) == 12
    assert len(centroids) == 12
    assert res["properties"]["utm_epsg"] == 32632

    lines_res = json.loads(gp.create_fishnet_and_graticule(bbox=bbox, mode="fishnet_lines", rows=2, cols=3))
    assert len(lines_res["features"]) == (2 + 1) + (3 + 1)

    grat_lines = json.loads(gp.create_fishnet_and_graticule(bbox=bbox, mode="graticule_lines", step_lon_deg=0.02, step_lat_deg=0.01))
    assert any(f["properties"]["role"] == "parallel" for f in grat_lines["features"])
    assert any(f["properties"]["role"] == "meridian" for f in grat_lines["features"])

    grat_poly = json.loads(gp.create_fishnet_and_graticule(bbox=bbox, mode="graticule_polygons", rows=2, cols=2))
    assert len(grat_poly["features"]) == 4

    # Derive bbox from @layer
    cat = json.loads((REPO_ROOT / "examples" / "strasbourg_cathedral_1km.geojson").read_text(encoding="utf-8"))
    store.save_layer(cat, name="cat_zone", source_tool="test")
    get_default_store().save_layer(cat, name="cat_zone", source_tool="test")
    layer_res = json.loads(reg.invoke("create_fishnet_and_graticule", {"geojson": "@cat_zone", "rows": 2, "cols": 2}, compact_layers=False, layer_store=store))
    assert len(layer_res["features"]) == 4

    # Error checks
    assert "error" in json.loads(gp.create_fishnet_and_graticule())
    assert "error" in json.loads(gp.create_fishnet_and_graticule(bbox=[10, 48, 7, 49]))
    assert "error" in json.loads(gp.create_fishnet_and_graticule(bbox=bbox, mode="invalid"))


def test_polygon_to_centerline_and_skeleton_corridor_and_circle():
    # Elongated ~1km x 100m corridor around (7.75, 48.58)
    corridor = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[7.740, 48.5800], [7.752, 48.5800], [7.752, 48.5809], [7.740, 48.5809], [7.740, 48.5800]]],
                },
                "properties": {"corridor": "rect"},
            }
        ],
    }
    out = json.loads(gp.polygon_to_centerline_and_skeleton(corridor, output_mode="both", prune_spurs_meters=60.0))
    cl = [f for f in out["features"] if f["properties"]["role"] == "centerline"]
    sk = [f for f in out["features"] if f["properties"]["role"] == "skeleton"]
    assert len(cl) == 1 and len(sk) == 1
    assert 700.0 < cl[0]["properties"]["centerline_length_m"] < 950.0
    assert 85.0 < cl[0]["properties"]["mean_width_m"] < 115.0

    # Circle (symmetric buffer)
    cat_path = str(REPO_ROOT / "examples" / "strasbourg_cathedral_1km.geojson")
    circ_out = json.loads(gp.polygon_to_centerline_and_skeleton(cat_path, output_mode="centerline"))
    assert len(circ_out["features"]) == 1
    assert 900.0 < circ_out["features"][0]["properties"]["centerline_length_m"] < 2100.0
    assert circ_out["features"][0]["properties"]["max_width_m"] > 1900.0

    # Invalid input
    pt_err = json.loads(gp.polygon_to_centerline_and_skeleton({"type": "Point", "coordinates": [7.75, 48.58]}))
    assert "error" in pt_err


def test_spatial_index_join_nearest_k_accuracy_and_cutoff():
    targets = {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [7.750, 48.580]}, "properties": {"tid": "T1"}}],
    }
    joins = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [7.755, 48.580]}, "properties": {"jid": "J_mid"}},
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [7.751, 48.580]}, "properties": {"jid": "J_near"}},
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [7.800, 48.580]}, "properties": {"jid": "J_far"}},
        ],
    }
    res = json.loads(gp.spatial_index_join_nearest_k(targets, joins, k=2, include_connectors=True))
    matches = [f for f in res["features"] if f["properties"].get("role") != "connector"]
    conns = [f for f in res["features"] if f["properties"].get("role") == "connector"]
    assert len(matches) == 2 and len(conns) == 2
    assert matches[0]["properties"]["join_jid"] == "J_near"
    assert matches[1]["properties"]["join_jid"] == "J_mid"
    _, _, expected_d = _GEOD.inv(7.750, 48.580, 7.751, 48.580)
    assert abs(matches[0]["properties"]["distance_m"] - expected_d) < 0.05

    # Max distance cutoff leaves target unmatched
    cutoff = json.loads(gp.spatial_index_join_nearest_k(targets, joins, k=1, max_distance_meters=5.0, include_unmatched=True))
    assert cutoff["properties"]["unmatched_target_count"] == 1
    assert cutoff["features"][0]["properties"]["join_matched"] is False

    assert "error" in json.loads(gp.spatial_index_join_nearest_k(targets, joins, k=0))


def test_split_polygon_by_lines_two_and_four_parts():
    poly = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[7.74, 48.57], [7.76, 48.57], [7.76, 48.59], [7.74, 48.59], [7.74, 48.57]]],
                },
                "properties": {"parcel": "A"},
            }
        ],
    }
    lines = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[7.75, 48.565], [7.75, 48.595]]}, "properties": {}},
            {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[7.735, 48.58], [7.765, 48.58]]}, "properties": {}},
        ],
    }
    res = json.loads(gp.split_polygon_by_lines(poly, lines))
    assert res["properties"]["output_polygon_count"] == 4
    assert res["properties"]["split_polygon_count"] == 1
    shares = [f["properties"]["area_share_pct"] for f in res["features"]]
    assert pytest.approx(sum(shares), abs=0.1) == 100.0
    for s in shares:
        assert 23.0 < s < 27.0


def test_calculate_service_area_isochrone_network_offline():
    # Simple cross network centered at (7.750, 48.580)
    network = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[7.750, 48.580], [7.760, 48.580]]}, "properties": {}},
            {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[7.750, 48.580], [7.740, 48.580]]}, "properties": {}},
            {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[7.750, 48.580], [7.750, 48.585]]}, "properties": {}},
        ],
    }
    origin = {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [7.750, 48.580]}, "properties": {"id": "hub"}}],
    }
    res = json.loads(
        gp.calculate_service_area_isochrone_network(
            network, origin, thresholds=[200.0, 500.0], cost_unit="meters", buffer_meters=30.0, non_overlapping=True
        )
    )
    assert res["properties"]["service_area_count"] == 2
    f0, f1 = res["features"]
    assert f0["properties"]["threshold"] == 200.0
    assert f1["properties"]["threshold"] == 500.0
    assert f1["properties"]["reachable_network_km"] > f0["properties"]["reachable_network_km"]

    # Minutes mode
    res_min = json.loads(
        gp.calculate_service_area_isochrone_network(
            network, origin, thresholds=[3.0, 6.0], cost_unit="minutes", default_speed_kmh=6.0
        )
    )
    assert res_min["properties"]["cost_unit"] == "minutes"
    assert res_min["properties"]["service_area_count"] == 2

    # Error when origin is far outside snap_tolerance_m
    far_origin = {"type": "Point", "coordinates": [8.500, 49.000]}
    assert "error" in json.loads(gp.calculate_service_area_isochrone_network(network, far_origin, thresholds=[100.0], snap_tolerance_m=50.0))


def test_generate_spatial_report_markdown_zero_dashes(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    out = json.loads(
        gp.generate_spatial_report_markdown(
            "examples/strasbourg_hex_grid_1km.geojson",
            title="Strasbourg Accessibility Audit",
            secondary_geojson="examples/strasbourg_cathedral_1km.geojson",
            focus_fields=["point_count", "area_sq_km"],
        )
    )
    md = out["report_markdown"]
    assert "# Strasbourg Accessibility Audit" in md
    assert "Numeric Attribute Summary" in md
    assert "\u2014" not in md and "\u2013" not in md
    assert out["secondary_comparison"]["primary_intersecting_secondary"] >= 1


# ---------------------------------------------------------------------------
# 3. Remote Sensing Pro Tools: Analytical & Edge Cases
# ---------------------------------------------------------------------------


def test_compute_glcm_texture_features_constant_and_checkerboard():
    const_grid = [[5.0] * 6 for _ in range(6)]
    c_res = json.loads(rs.compute_glcm_texture_features(const_grid, levels=8, distance=1))
    iso = c_res["isotropic_mean"]
    assert iso["contrast"] == 0.0
    assert iso["homogeneity"] == 1.0
    assert iso["asm"] == 1.0
    assert iso["entropy"] == 0.0
    assert iso["correlation"] == 1.0

    checker = [[(r + c) % 2 for c in range(6)] for r in range(6)]
    ch_res = json.loads(rs.compute_glcm_texture_features(checker, levels=2, distance=1, angles_deg=[0, 90], window_size=3))
    assert ch_res["isotropic_mean"]["contrast"] == pytest.approx(1.0, abs=1e-6)
    assert ch_res["isotropic_mean"]["correlation"] == pytest.approx(-1.0, abs=1e-6)
    assert "contrast_grid" in ch_res

    assert "error" in json.loads(rs.compute_glcm_texture_features(const_grid, angles_deg=[33]))
    assert "error" in json.loads(rs.compute_glcm_texture_features(const_grid, window_size=4))


def test_raster_otsu_and_adaptive_threshold():
    bimodal = [
        [10.0, 11.0, 10.5, 90.0, 91.0, 92.0],
        [11.0, 10.0, 12.0, 91.0, 90.5, 91.5],
        [10.0, 11.5, 10.5, 92.0, 91.0, 90.0],
        [12.0, 10.5, 11.0, 90.0, 92.0, 91.0],
    ]
    otsu = json.loads(rs.raster_otsu_and_adaptive_threshold(bimodal, method="otsu", n_bins=64, cell_size_meters=10.0))
    assert 12.0 < otsu["threshold"] < 90.0
    assert otsu["foreground_count"] == 12
    assert otsu["background_count"] == 12
    assert otsu["separability_eta"] > 0.99
    assert otsu["foreground_area_km2"] == pytest.approx(1200.0 / 1_000_000.0, abs=1e-9)

    trimodal = [[1.0, 1.0, 50.0, 50.0, 100.0, 100.0] for _ in range(4)]
    m_otsu = json.loads(rs.raster_otsu_and_adaptive_threshold(trimodal, method="multi_otsu", n_bins=32))
    assert len(m_otsu["thresholds"]) == 2
    assert m_otsu["mask_grid"][0] == [0, 0, 1, 1, 2, 2]

    adap = json.loads(rs.raster_otsu_and_adaptive_threshold(bimodal, method="adaptive_gaussian", window_size=3, invert=True))
    assert adap["valid_cells"] == 24


def test_raster_morphological_filter_spike_removal_and_gradient():
    noisy = [
        [0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ]
    opened = json.loads(rs.raster_morphological_filter(noisy, operation="opening", radius_cells=1, shape="square"))
    assert opened["stats"]["max"] == 0.0

    hole = [
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 0, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
    ]
    closed = json.loads(rs.raster_morphological_filter(hole, operation="closing", radius_cells=1, shape="square"))
    assert closed["stats"]["min"] == 1.0

    grad = json.loads(rs.raster_morphological_filter(noisy, operation="gradient", radius_cells=1, shape="circle"))
    assert grad["stats"]["max"] == 1.0


def test_calculate_confusion_matrix_accuracy_analytical():
    ref = ["A", "A", "A", "B", "B", "B", "C", "C"]
    pred = ["A", "A", "B", "B", "B", "C", "C", "C"]
    # Correct = 6 / 8 = 0.75; row_sums = [3, 3, 2], col_sums = [2, 3, 3]
    # pe = (3*2 + 3*3 + 2*3) / 64 = (6 + 9 + 6) / 64 = 21 / 64 = 0.328125
    # kappa = (0.75 - 0.328125) / (1 - 0.328125) = 0.421875 / 0.671875 = 27/43
    res = json.loads(rs.calculate_confusion_matrix_accuracy(reference=ref, predicted=pred))
    assert res["overall_accuracy"] == pytest.approx(0.75, abs=1e-6)
    assert res["cohens_kappa"] == pytest.approx(27.0 / 43.0, abs=1e-6)
    assert res["per_class"]["A"]["producers_accuracy"] == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert res["per_class"]["A"]["users_accuracy"] == pytest.approx(1.0, abs=1e-6)

    # GeoJSON feature mode
    gj = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [0, 0]}, "properties": {"gt": "water", "pred": "water"}},
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [1, 1]}, "properties": {"gt": "urban", "pred": "urban"}},
        ],
    }
    gj_res = json.loads(rs.calculate_confusion_matrix_accuracy(geojson=gj, reference_field="gt", predicted_field="pred"))
    assert gj_res["overall_accuracy"] == 1.0
    assert gj_res["cohens_kappa"] == 1.0


def test_calculate_raster_slope_position_landforms_peak_and_valley():
    # 9x9 Gaussian peak centered at (4, 4)
    yy, xx = np.mgrid[0:9, 0:9]
    dem = 500.0 + 300.0 * np.exp(-((yy - 4.0) ** 2 + (xx - 4.0) ** 2) / 4.5)
    res = json.loads(
        rs.calculate_raster_slope_position_landforms(
            dem.tolist(), cell_size_meters=30.0, small_radius_cells=1, large_radius_cells=3, slope_threshold_deg=5.0
        )
    )
    # Center cell (4, 4) must be Mountain Tops / High Ridges (class 10)
    assert res["landform_grid"][4][4] == 10
    assert "Mountain Tops / High Ridges" in res["landform_counts"]

    # Error if large_radius <= small_radius
    err = json.loads(rs.calculate_raster_slope_position_landforms(dem.tolist(), small_radius_cells=3, large_radius_cells=3))
    assert "error" in err


def test_extract_raster_profile_transect_planar_and_geographic():
    # Linear ramp grid: Z = 100 + 10 * col
    ramp = [[100.0 + 10.0 * c for c in range(6)] for _ in range(5)]
    gp_res = json.loads(
        rs.extract_raster_profile_transect(
            ramp, grid_points=[[2, 0], [2, 5]], cell_size_meters=10.0, num_samples=6, interpolation="bilinear"
        )
    )
    vals = [s["value"] for s in gp_res["samples"]]
    assert vals == pytest.approx([100.0, 110.0, 120.0, 130.0, 140.0, 150.0], abs=1e-5)
    assert gp_res["profile_summary"]["total_gain"] == pytest.approx(50.0, abs=1e-5)
    assert gp_res["profile_summary"]["total_loss"] == 0.0

    # Geographic mode returning GeoJSON FeatureCollection
    geo_res = json.loads(
        rs.extract_raster_profile_transect(
            ramp,
            waypoints=[[7.005, 48.095], [7.055, 48.095]],
            origin_lon=7.0,
            origin_lat=48.1,
            cell_size_deg=0.01,
            num_samples=6,
            interpolation="bilinear",
        )
    )
    assert geo_res["type"] == "FeatureCollection"
    assert geo_res["properties"]["net_change"] == pytest.approx(50.0, abs=1e-4)


# ---------------------------------------------------------------------------
# 4. Real-Fixture Examples & @layer Multi-Step Chaining
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "arg_file",
    sorted((REPO_ROOT / "examples" / "args").glob("release_*.json")),
    ids=lambda p: p.stem,
)
def test_release_example_files_execute_cleanly(arg_file, monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    reg = _pro_registry()
    tool_name = arg_file.stem[len("release_") :]
    args = json.loads(arg_file.read_text(encoding="utf-8"))
    out = reg.invoke(tool_name, args)
    assert out is not None and not out.startswith("Error running "), out
    parsed = json.loads(out)
    assert "error" not in parsed, f"{tool_name} returned error: {parsed}"


def test_layer_chaining_pipeline(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)

    store = LayerStore()
    monkeypatch.setattr(ls_mod, "_DEFAULT_STORE", store)
    reg = _pro_registry()

    # Step 1: Fishnet over Strasbourg Cathedral 1km zone -> @grid
    r1 = json.loads(
        reg.invoke(
            "create_fishnet_and_graticule",
            {"geojson": "examples/strasbourg_cathedral_1km.geojson", "rows": 2, "cols": 2},
            compact_layers=True,
            layer_store=store,
            save_as="grid",
        )
    )
    assert r1["layer_handle"] == "@grid"

    # Step 2: Split @grid by OSRM route -> @split_grid
    r2 = json.loads(
        reg.invoke(
            "split_polygon_by_lines",
            {
                "polygons_geojson": "@grid",
                "lines_geojson": "examples/strasbourg_station_to_cathedral_route.geojson",
                "extend_lines_meters": 1000.0,
            },
            compact_layers=True,
            layer_store=store,
            save_as="split_grid",
        )
    )
    assert r2["layer_handle"] == "@split_grid"
    assert r2["feature_count"] >= 4

    # Step 3: Nearest-k join onto @split_grid from tram stops -> @joined
    r3 = json.loads(
        reg.invoke(
            "spatial_index_join_nearest_k",
            {
                "target_geojson": "@split_grid",
                "join_geojson": "examples/strasbourg_tram_stops.geojson",
                "k": 1,
                "join_fields": ["name"],
            },
            compact_layers=True,
            layer_store=store,
            save_as="joined",
        )
    )
    assert r3["layer_handle"] == "@joined"

    # Step 4: Markdown report comparing @joined against @grid
    rep = json.loads(
        reg.invoke(
            "generate_spatial_report_markdown",
            {
                "geojson": "@joined",
                "secondary_geojson": "@grid",
                "title": "Chained Layer Spatial Report",
            },
            compact_layers=False,
            layer_store=store,
        )
    )
    assert "# Chained Layer Spatial Report" in rep["report_markdown"]
    assert rep["secondary_comparison"]["primary_intersection_pct"] == 100.0
