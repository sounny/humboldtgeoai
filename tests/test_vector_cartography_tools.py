"""Tests for vector_cartography_tools.py using real Strasbourg GeoJSON fixtures."""

from __future__ import annotations

import json
from pathlib import Path

from humboldt_geoai.layer_store import LayerStore, set_default_store
from humboldt_geoai.tool_registry import create_registry
from humboldt_geoai.vector_cartography_tools import (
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

    # Every hex cell is a 1 km grid cell of about 866025.4 m2 in UTM, so a threshold just under
    # the nominal area eliminates nothing. A threshold equal to the nominal area is a float-noise
    # coin toss and is deliberately avoided; elimination is pinned by the analytic test below.
    elim = json.loads(eliminate_sliver_polygons(HEX_PATH, max_area_m2=860000.0, mode="longest_border"))
    assert elim["properties"]["input_count"] == 77
    assert elim["properties"]["eliminated_count"] == 0
    assert elim["properties"]["remaining_count"] == 77
    assert "error" in json.loads(eliminate_sliver_polygons(HEX_PATH, max_area_m2=-10.0))

    store.save_layer(json.loads(Path(CATHEDRAL_PATH).read_text(encoding="utf-8")), name="cath", source_tool="fixture")
    merged = json.loads(merge_layers(["@cath", TRAM_PATH], source_field="src"))
    assert merged["properties"]["feature_count"] == 81
    assert merged["features"][0]["properties"]["src"] == "@cath"
    assert "error" in json.loads(merge_layers([]))


def _utm31_rect_to_lonlat_ring(x0, y0, x1, y1):
    from pyproj import Transformer

    inv = Transformer.from_crs("EPSG:32631", "EPSG:4326", always_xy=True)
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    return [list(inv.transform(x, y)) for x, y in corners]


def test_eliminate_sliver_polygons_analytic_strip():
    """Hand-computed case in UTM zone 31N metres (central meridian 3 E, easting 500000).

    A 1000 x 1000 m block, a 10 x 1000 m sliver on its east side (area 10000 m2, shared border 1000 m)
    and a 100 x 100 m square on its west side (area 10000 m2, shared border 100 m). With a 20000 m2
    threshold both small polygons merge into the block: 2 eliminated, 1 remaining, area 1,020,000 m2.
    """
    base_x, base_y = 500000.0, 5400000.0
    rects = {
        "block": (base_x, base_y, base_x + 1000.0, base_y + 1000.0),
        "sliver": (base_x + 1000.0, base_y, base_x + 1010.0, base_y + 1000.0),
        "tiny": (base_x - 100.0, base_y, base_x, base_y + 100.0),
    }
    fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"name": name},
                "geometry": {"type": "Polygon", "coordinates": [_utm31_rect_to_lonlat_ring(*bounds)]},
            }
            for name, bounds in rects.items()
        ],
    }
    for mode in ("largest_neighbor", "longest_border"):
        out = json.loads(eliminate_sliver_polygons(fc, max_area_m2=20000.0, mode=mode))
        props = out["properties"]
        assert props["utm_epsg"] == 32631
        assert props["input_count"] == 3
        assert props["eliminated_count"] == 2
        assert props["remaining_count"] == 1
        survivor = out["features"][0]
        assert survivor["properties"]["name"] == "block"
        assert survivor["properties"]["merged_sliver_count"] == 2

        from pyproj import Transformer
        from shapely.geometry import shape
        from shapely.ops import transform as shapely_transform

        fwd = Transformer.from_crs("EPSG:4326", "EPSG:32631", always_xy=True)
        area_m2 = shapely_transform(fwd.transform, shape(survivor["geometry"])).area
        assert abs(area_m2 - 1_020_000.0) < 1.0

    unchanged = json.loads(eliminate_sliver_polygons(fc, max_area_m2=5000.0))
    assert unchanged["properties"]["eliminated_count"] == 0
    assert unchanged["properties"]["remaining_count"] == 3
