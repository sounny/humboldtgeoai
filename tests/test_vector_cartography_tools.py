"""Tests for vector_cartography_tools.py using real Strasbourg GeoJSON fixtures."""

from __future__ import annotations

import json
from pathlib import Path

from layer_store import LayerStore, set_default_store
from tool_registry import create_registry
from vector_cartography_tools import (
    eliminate_sliver_polygons,
    line_intersections,
    merge_layers,
    minimum_bounding_geometry,
    offset_lines,
    snap_geometries,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAM_PATH = str(REPO_ROOT / "examples" / "strasbourg_tram_stops.geojson")
ROUTE_PATH = str(REPO_ROOT / "examples" / "strasbourg_station_to_cathedral_route.geojson")
HEX_PATH = str(REPO_ROOT / "examples" / "strasbourg_hex_grid_1km.geojson")
CATHEDRAL_PATH = str(REPO_ROOT / "examples" / "strasbourg_cathedral_1km.geojson")


def test_vector_cartography_tools_registered():
    reg = create_registry()
    expected = {
        "minimum_bounding_geometry",
        "offset_lines",
        "snap_geometries",
        "line_intersections",
        "eliminate_sliver_polygons",
        "merge_layers",
    }
    assert expected.issubset(set(reg.list_tool_names()))


def test_minimum_bounding_geometry_shapes_and_area_invariant():
    hull = json.loads(minimum_bounding_geometry(TRAM_PATH, geometry_type="convex_hull"))
    rect = json.loads(minimum_bounding_geometry(TRAM_PATH, geometry_type="oriented_rectangle"))
    circle = json.loads(minimum_bounding_geometry(TRAM_PATH, geometry_type="circle"))
    env = json.loads(minimum_bounding_geometry(TRAM_PATH, geometry_type="envelope"))

    hull_area = hull["features"][0]["properties"]["area_km2"]
    rect_props = rect["features"][0]["properties"]
    assert rect_props["area_km2"] >= hull_area
    assert rect_props["width_m"] > 0 and rect_props["length_m"] >= rect_props["width_m"]
    assert 0.0 <= rect_props["orientation_deg"] < 180.0
    assert circle["features"][0]["properties"]["area_km2"] >= hull_area
    assert env["features"][0]["properties"]["area_km2"] >= rect_props["area_km2"]
    assert "error" in json.loads(minimum_bounding_geometry(TRAM_PATH, geometry_type="triangle"))


def test_offset_lines_and_snap_geometries():
    off_left = json.loads(offset_lines(ROUTE_PATH, distance_meters=15.0, side="left", join_style="round"))
    assert off_left["type"] == "FeatureCollection"
    lp = off_left["features"][0]["properties"]
    assert lp["original_length_m"] > 3000.0
    assert abs(lp["offset_length_m"] - lp["original_length_m"]) < 500.0
    assert "error" in json.loads(offset_lines(ROUTE_PATH, distance_meters=-5.0))

    snapped = json.loads(snap_geometries(TRAM_PATH, ROUTE_PATH, tolerance_meters=100.0))
    assert snapped["properties"]["feature_count"] == 80
    assert snapped["properties"]["moved_vertices_total"] > 0
    assert "error" in json.loads(snap_geometries(TRAM_PATH, ROUTE_PATH, tolerance_meters=0.0))


def test_line_intersections_eliminate_slivers_and_merge_layers(tmp_path):
    store = LayerStore(workspace_dir=str(tmp_path))
    set_default_store(store)

    inter = json.loads(line_intersections(ROUTE_PATH, HEX_PATH))
    assert inter["type"] == "FeatureCollection"
    assert inter["properties"]["intersection_count"] >= 4
    assert "error" in json.loads(line_intersections(TRAM_PATH))

    elim = json.loads(eliminate_sliver_polygons(HEX_PATH, max_area_m2=866025.403784, mode="longest_border"))
    assert elim["properties"]["input_count"] == 77
    assert elim["properties"]["eliminated_count"] == 14
    assert elim["properties"]["remaining_count"] == 63
    assert "error" in json.loads(eliminate_sliver_polygons(HEX_PATH, max_area_m2=-10.0))

    store.save_layer(json.loads(Path(CATHEDRAL_PATH).read_text(encoding="utf-8")), name="cath", source_tool="fixture")
    merged = json.loads(merge_layers(["@cath", TRAM_PATH], source_field="src"))
    assert merged["properties"]["feature_count"] == 81
    assert merged["features"][0]["properties"]["src"] == "@cath"
    assert "error" in json.loads(merge_layers([]))
