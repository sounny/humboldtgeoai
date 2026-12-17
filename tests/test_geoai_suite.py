"""Comprehensive unit and regression tests for GeoAI Agents."""

from __future__ import annotations

import io
import json
import math
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import requests

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from humboldt_geoai import conversion_tools
from humboldt_geoai import dd2dms
from humboldt_geoai import distance
from humboldt_geoai import file_loaders
from humboldt_geoai import geocode
from humboldt_geoai import geodesy_tools
from humboldt_geoai import hazard_tools
from humboldt_geoai import layer_store
from humboldt_geoai import llm_config
from humboldt_geoai import mcp_profiles
from humboldt_geoai import mcp_server
from humboldt_geoai import network_routing
from humboldt_geoai import osm_harvesting
from humboldt_geoai import pysal_stats_tools
from humboldt_geoai import raster_hydro_grid_tools
from humboldt_geoai import raster_tools
from humboldt_geoai import spatial_analysis_tools
from humboldt_geoai import spatial_stats
from humboldt_geoai import terrain_tools
from humboldt_geoai import tool_registry
from humboldt_geoai import turf_geometry_tools
from humboldt_geoai import validation
from humboldt_geoai import vector_tools


# ---------------------------------------------------------------------------
# 1. Validation, DD2DMS, Distance, File Loaders, Geocode
# ---------------------------------------------------------------------------


def test_validation_bounds_and_utm_clamping():
    assert validation.is_valid_lat_lon(0.0, 0.0)
    assert validation.is_valid_lat_lon(-90.0, 180.0)
    assert not validation.is_valid_lat_lon(91.0, 0.0)
    assert not validation.is_valid_lat_lon(0.0, 181.0)
    assert not validation.is_valid_lat_lon(float("nan"), 0.0)

    # Regression: lon=180 must clamp to Zone 60 (EPSG:32660), not invalid 32661
    assert validation.detect_utm_epsg(10.0, 180.0) == 32660
    assert validation.detect_utm_epsg(-10.0, 180.0) == 32760
    assert validation.detect_utm_epsg(48.5234, 7.7381) == 32632

    with pytest.raises(ValueError):
        validation.detect_utm_epsg(95.0, 0.0)


def test_dd2dms_negative_subdegree_hemisphere():
    # Regression: -0.5 lat must be S (not N), -0.25 lon must be W (not E)
    table = dd2dms.convert_dd_to_dms("-0.5, -0.25; 29.6516, -82.3248")
    assert "0°30'00.00\" S" in table
    assert "0°15'00.00\" W" in table
    assert "29°39'05.76\" N" in table
    assert "82°19'29.28\" W" in table


def test_distance_haversine_known_pair():
    # 1 degree along equator is ~111.195 km
    out = distance.calculate_distance("0,0,0,1; 999,0,0,0")
    assert "111.19" in out or "111.20" in out
    assert "Skipped invalid inputs" in out


def test_file_loaders_geojson_kml_csv():
    gj = json.dumps(
        {
            "type": "FeatureCollection",
            "features": [
                {"type": "Feature", "geometry": {"type": "Point", "coordinates": [7.7381, 48.5234]}, "properties": {}}
            ],
        }
    )
    assert "48.5234" in file_loaders.load_geojson(gj)
    assert "Error parsing GeoJSON" in file_loaders.load_geojson("{bad json")

    # KML without namespace AND with KML 2.1 namespace (regression)
    kml_no_ns = "<kml><Document><Placemark><Point><coordinates>7.7381,48.5234,0</coordinates></Point></Placemark></Document></kml>"
    assert "48.5234" in file_loaders.load_kml(kml_no_ns)

    kml_21 = '<kml xmlns="http://earth.google.com/kml/2.1"><Placemark><Point><coordinates>-82.3248,29.6516</coordinates></Point></Placemark></kml>'
    assert "29.6516" in file_loaders.load_kml(kml_21)

    csv_text = " name , lat , lon \nISU, 48.5234 , 7.7381 \nInvalid, 999, 0\n"
    csv_out = file_loaders.load_csv(csv_text)
    assert "48.5234" in csv_out
    assert "999" not in csv_out


def test_geocode_zero_coordinate_not_dropped(monkeypatch):
    # Regression: Equator/Prime Meridian (0.0, 0.0) must not be treated as falsy ""
    monkeypatch.setattr(
        geocode, "lookup_location", lambda loc: geocode.GeocodeResult("Null Island", 0.0, 0.0)
    )
    table = geocode.geocode_locations("Null Island")
    assert "0.000000" in table


# ---------------------------------------------------------------------------
# 2. Vector Tools
# ---------------------------------------------------------------------------


def test_vector_buffer_overlay_clip_dissolve_hull_tessellation():
    pt = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [7.7381, 48.5234]}, "properties": {"name": "ISU"}}
        ],
    }
    buf = json.loads(vector_tools.buffer_geometry(pt, 1000.0))
    assert buf["type"] == "FeatureCollection"
    assert buf["properties"]["utm_projection_used"] == "EPSG:32632"
    assert buf["features"][0]["geometry"]["type"] == "Polygon"

    sq_a = {"type": "Polygon", "coordinates": [[[0, 0], [2, 0], [2, 2], [0, 2], [0, 0]]]}
    sq_b = {"type": "Polygon", "coordinates": [[[1, 1], [3, 1], [3, 3], [1, 3], [1, 1]]]}

    inter = json.loads(vector_tools.spatial_overlay(sq_a, sq_b, "intersection"))
    assert inter["properties"]["is_empty"] is False
    assert len(inter["features"]) == 1

    clipped = json.loads(vector_tools.clip_features(sq_a, sq_b))
    assert clipped["properties"]["clipped_feature_count"] == 1

    fc_dissolve = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": sq_a, "properties": {"grp": "A"}},
            {"type": "Feature", "geometry": sq_b, "properties": {"grp": "A"}},
        ],
    }
    dissolved = json.loads(vector_tools.dissolve_features(fc_dissolve, "grp"))
    assert dissolved["properties"]["unique_groups"] == 1

    hull = json.loads(vector_tools.convex_hull_and_bbox(fc_dissolve))
    assert len(hull["features"]) == 3

    tess = json.loads(vector_tools.generate_tessellation([7.65, 48.45, 7.80, 48.55], "hexagon", 5.0))
    assert tess["properties"]["count"] > 0

    # Guardrail against OOM tiny cell size over huge bbox
    too_big = json.loads(vector_tools.generate_tessellation([-10, 40, 10, 55], "square", 0.1))
    assert "error" in too_big


def test_vector_spatial_join_nearest_shapely2_regression():
    # Regression: Shapely 2.x STRtree.nearest returns an int index; previously matched 0!
    targets = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [7.74, 48.52]}, "properties": {"id": "T1"}},
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [2.35, 48.85]}, "properties": {"id": "T2"}},
        ],
    }
    joins = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [7.75, 48.53]}, "properties": {"city": "Strasbourg"}},
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [2.36, 48.86]}, "properties": {"city": "Paris"}},
        ],
    }
    res = json.loads(vector_tools.spatial_join(targets, joins, predicate="nearest"))
    assert res["properties"]["matched_count"] == 2
    assert res["features"][0]["properties"]["join_city"] == "Strasbourg"
    assert res["features"][1]["properties"]["join_city"] == "Paris"


# ---------------------------------------------------------------------------
# 3. Geodesy Tools
# ---------------------------------------------------------------------------


def test_geodesy_polygon_with_hole_area_regression():
    # Outer 2x2 deg square at equator with 1x1 deg interior hole -> area must be ~3/4 of outer
    outer_only = {
        "type": "Polygon",
        "coordinates": [[[0, 0], [2, 0], [2, 2], [0, 2], [0, 0]]],
    }
    with_hole = {
        "type": "Polygon",
        "coordinates": [
            [[0, 0], [2, 0], [2, 2], [0, 2], [0, 0]],
            [[0.5, 0.5], [1.5, 0.5], [1.5, 1.5], [0.5, 1.5], [0.5, 0.5]],
        ],
    }
    area_outer = json.loads(geodesy_tools.calculate_geodesic_geometry(outer_only))["results"][0]["area_sq_km"]
    area_holed = json.loads(geodesy_tools.calculate_geodesic_geometry(with_hole))["results"][0]["area_sq_km"]
    ratio = area_holed / area_outer
    assert 0.74 < ratio < 0.76


def test_geodesy_utm_reproject_and_azimuth():
    utm = json.loads(geodesy_tools.detect_optimal_utm(48.5234, 7.7381))
    assert utm["epsg"] == "EPSG:32632"

    pt = {"type": "Point", "coordinates": [0.0, 0.0]}
    reproj = json.loads(geodesy_tools.reproject_geometry(pt, "EPSG:4326", "EPSG:3857"))
    assert reproj["coordinates"] == [0.0, 0.0]

    az = json.loads(geodesy_tools.calculate_azimuth_bearing(0.0, 0.0, 0.0, 1.0))
    assert math.isclose(az["compass_bearing_degrees"], 90.0, abs_tol=0.1)
    assert 111.0 < az["distance_km"] < 112.0


# ---------------------------------------------------------------------------
# 4. Spatial Statistics
# ---------------------------------------------------------------------------


def test_spatial_stats_morans_ellipse_kde_dbscan():
    # Clustered points with high values in east, low values in west
    pts = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [0.0, 0.0]}, "properties": {"val": 10}},
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [0.01, 0.0]}, "properties": {"val": 11}},
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [0.0, 0.01]}, "properties": {"val": 12}},
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [5.0, 5.0]}, "properties": {"val": 90}},
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [5.01, 5.0]}, "properties": {"val": 92}},
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [5.0, 5.01]}, "properties": {"val": 91}},
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [10.0, 10.0]}, "properties": {"val": 50}},
        ],
    }

    moran = json.loads(spatial_stats.spatial_autocorrelation_morans_i(pts, "val", distance_threshold_km=20.0))
    assert moran["morans_i_index"] > 0.5

    # Missing value_field must report an explicit error, not silent 1.0 values
    missing = json.loads(spatial_stats.spatial_autocorrelation_morans_i(pts, "nonexistent_field"))
    assert "error" in missing

    ellipse = json.loads(spatial_stats.directional_distribution_ellipse(pts, 0.95))
    assert len(ellipse["features"]) == 3
    assert ellipse["features"][2]["properties"]["chi2_scale_factor"] > 2.0

    # Collinear points must not crash KDE (regression vs SciPy gaussian_kde LinAlgError)
    collinear = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [0.0, 0.0]}, "properties": {}},
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [0.1, 0.0]}, "properties": {}},
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [0.2, 0.0]}, "properties": {}},
        ],
    }
    kde = json.loads(spatial_stats.kernel_density_estimation(collinear, bandwidth_km=5.0, grid_size=20))
    assert kde["units"] == "points_per_sq_km"
    assert kde["max_density"] > 0

    dbscan = json.loads(spatial_stats.spatial_clustering_dbscan(pts, eps_km=5.0, min_samples=3))
    assert dbscan["properties"]["clusters_found"] == 2
    assert dbscan["properties"]["noise_points_count"] == 1


# ---------------------------------------------------------------------------
# 5. Terrain, Raster, Conversion & Security
# ---------------------------------------------------------------------------


def test_terrain_horn_slope_and_circular_aspect():
    # Plane sloping uniformly down toward the East (higher on west, lower on east) -> Aspect = 90 deg
    grid = [
        [300, 200, 100],
        [300, 200, 100],
        [300, 200, 100],
    ]
    res = json.loads(terrain_tools.calculate_slope_aspect_hillshade(grid, cell_size_meters=100.0))
    assert math.isclose(res["slope_degrees"]["mean"], 45.0, abs_tol=0.1)
    assert math.isclose(res["aspect_summary"]["circular_mean_azimuth"], 90.0, abs_tol=0.1)

    bad = json.loads(terrain_tools.calculate_slope_aspect_hillshade(grid, cell_size_meters=0.0))
    assert "error" in bad


def test_spectral_indices_band_math():
    red = [[0.1, 0.2], [0.1, 0.4]]
    nir = [[0.7, 0.6], [0.8, 0.4]]
    ndvi = json.loads(raster_tools.calculate_spectral_indices(red, nir, index_type="ndvi"))
    assert ndvi["index"] == "NDVI"
    assert ndvi["statistics"]["max"] > 0.7

    mismatch = json.loads(raster_tools.calculate_spectral_indices([[0.1]], nir, index_type="ndvi"))
    assert "error" in mismatch


def test_conversion_kml_escaping_and_leaflet_xss_safety():
    evil = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [7.7381, 48.5234]},
                "properties": {"name": "A & B <script>alert(1)</script>"},
            }
        ],
    }
    kml_out = conversion_tools.convert_spatial_format(evil, "kml")
    # Must parse as strictly valid XML without syntax error
    ET.fromstring(kml_out)

    html_out = conversion_tools.generate_leaflet_html(evil, title="<script>bad()</script>")
    assert "<title>&lt;script&gt;bad()&lt;/script&gt;</title>" in html_out
    assert "</script>alert" not in html_out
    assert "function escapeHtml" in html_out
    assert "cartocdn.com" not in html_out
    assert "cartocdn.com" not in (REPO_ROOT / "index.html").read_text(encoding="utf-8")
    assert "CartoDB" not in (REPO_ROOT / "src" / "humboldt_geoai" / "webchat.py").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 6. Zero Mock/Synthetic Fallback Verification on Network Failure
# ---------------------------------------------------------------------------


def test_zero_synthetic_fallbacks_on_network_failure(monkeypatch):
    def _fail(*args, **kwargs):
        raise requests.ConnectionError("Simulated network outage")

    monkeypatch.setattr(requests, "get", _fail)
    monkeypatch.setattr(requests, "post", _fail)

    elev = json.loads(terrain_tools.elevation_transect_profile([[48.5, 7.7], [48.6, 7.8]]))
    assert "error" in elev and "profile" not in elev

    route = json.loads(network_routing.calculate_route(48.52, 7.73, 48.58, 7.75))
    assert "error" in route and "features" not in route

    osm = json.loads(osm_harvesting.query_osm_features("hospital", lat=48.52, lon=7.73))
    assert "error" in osm and "features" not in osm

    climate = json.loads(osm_harvesting.query_climate_weather_grid(48.52, 7.73))
    assert "error" in climate and "summary" not in climate

    stac = json.loads(raster_tools.search_stac_imagery([7.65, 48.45, 7.85, 48.65]))
    assert "error" in stac and "results" not in stac

    quakes = json.loads(hazard_tools.query_earthquakes(min_magnitude=5.0, days=7))
    assert "error" in quakes and "features" not in quakes

    events = json.loads(hazard_tools.query_natural_events(category="wildfires"))
    assert "error" in events and "features" not in events

    dem_grid = json.loads(terrain_tools.fetch_elevation_grid([7.39, 48.43, 7.42, 48.45], rows=5, cols=5))
    assert "error" in dem_grid and "elevation_grid" not in dem_grid

    los_net = json.loads(terrain_tools.calculate_line_of_sight(48.52, 7.73, 48.58, 7.75))
    assert "error" in los_net and "features" not in los_net

    od_mat = json.loads(network_routing.calculate_route_matrix([[48.52, 7.73], [48.58, 7.75]]))
    assert "error" in od_mat and "durations_minutes" not in od_mat

    aq = json.loads(osm_harvesting.query_air_quality(48.58, 7.75))
    assert "error" in aq and "current" not in aq

    flood = json.loads(osm_harvesting.query_watershed_flood_discharge(48.58, 7.75))
    assert "error" in flood and "daily_records" not in flood


def test_osm_tag_injection_rejected():
    res = json.loads(osm_harvesting.query_osm_features('hospital"];node["x"="y', lat=48.5, lon=7.7))
    assert "error" in res


# ---------------------------------------------------------------------------
# 7. Tool Registry & CLI Integration
# ---------------------------------------------------------------------------


def test_registry_has_all_126_tools_and_modern_schemas():
    reg = tool_registry.create_registry()
    names = reg.list_tool_names()
    assert len(names) == 150
    tools_schema = reg.openai_tools()
    assert len(tools_schema) == 150
    assert all(t["type"] == "function" and "name" in t["function"] for t in tools_schema)


def test_layer_store_chaining_persistence_and_export(tmp_path):
    store = layer_store.LayerStore(workspace_dir=str(tmp_path))
    layer_store.set_default_store(store)
    reg = tool_registry.create_registry()

    pt = json.dumps({"type": "Point", "coordinates": [7.7381, 48.5234]})
    buf_summary = json.loads(
        reg.invoke(
            "buffer_geometry",
            {"geojson": pt, "distance_meters": 1000.0},
            compact_layers=True,
            save_as="isu_buf",
        )
    )
    assert buf_summary["status"] == "stored_in_layer_store"
    assert buf_summary["layer_handle"] == "@isu_buf"
    assert buf_summary["feature_count"] == 1
    assert buf_summary["geometry_types"] == ["Polygon"]

    # Chain @isu_buf and @last directly into downstream geodesy tool
    area_res = json.loads(reg.invoke("calculate_geodesic_geometry", {"geojson": "@isu_buf"}))
    area_km2 = area_res["results"][0]["area_sq_km"]
    assert 3.0 < area_km2 < 3.3  # pi * 1 km^2 ~= 3.14 km^2

    area_last = json.loads(reg.invoke("calculate_geodesic_geometry", {"geojson": "@last"}))
    assert math.isclose(area_last["results"][0]["area_sq_km"], area_km2, rel_tol=1e-6)

    # Export @isu_buf to standalone HTML map and KML
    html_file = tmp_path / "map.html"
    export_res = json.loads(
        reg.invoke("export_layer", {"layer": "@isu_buf", "output_path": str(html_file)})
    )
    assert export_res["format"] == "html"
    assert html_file.is_file() and "L.geoJSON" in html_file.read_text(encoding="utf-8")

    # Verify disk persistence reloads into a fresh LayerStore
    reloaded = layer_store.LayerStore(workspace_dir=str(tmp_path))
    assert reloaded.has_layer("@isu_buf")

    # List, inspect, and clear
    listed = json.loads(reg.invoke("list_layers", {}))
    assert listed["layer_count"] == 1
    inspected = json.loads(reg.invoke("inspect_layer", {"layer": "@isu_buf"}))
    assert inspected["feature_count"] == 1
    cleared = json.loads(reg.invoke("clear_layers", {}))
    assert cleared["cleared_count"] == 1


def test_mcp_stdio_server_protocol_and_layer_chaining(tmp_path):
    layer_store.set_default_store(layer_store.LayerStore(workspace_dir=str(tmp_path)))
    server = mcp_server.HumboldtMCPServer(compact_layers=True)

    requests_jsonl = "\n".join(
        [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}}),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "buffer_geometry",
                        "arguments": {
                            "geojson": '{"type":"Point","coordinates":[7.7381,48.5234]}',
                            "distance_meters": 500,
                            "save_as": "mcp_buf",
                        },
                    },
                }
            ),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {
                        "name": "calculate_geodesic_geometry",
                        "arguments": {"geojson": "@mcp_buf"},
                    },
                }
            ),
            json.dumps({"jsonrpc": "2.0", "id": 6, "method": "unknown/method"}),
        ]
    ) + "\n"

    out_buf = io.StringIO()
    assert server.serve_streams(io.StringIO(requests_jsonl), out_buf) == 0
    responses = [json.loads(line) for line in out_buf.getvalue().strip().splitlines()]

    # Notification produced no response -> 6 responses for IDs 1..6
    assert [r["id"] for r in responses] == [1, 2, 3, 4, 5, 6]
    assert responses[0]["result"]["serverInfo"]["name"] == "humboldt-geoai"
    assert len(responses[2]["result"]["tools"]) == len(mcp_profiles.CORE_TOOLS) + 2

    buf_payload = json.loads(responses[3]["result"]["content"][0]["text"])
    assert buf_payload["layer_handle"] == "@mcp_buf"
    assert responses[3]["result"]["isError"] is False

    area_payload = json.loads(responses[4]["result"]["content"][0]["text"])
    assert 0.7 < area_payload["results"][0]["area_sq_km"] < 0.85
    assert responses[5]["error"]["code"] == -32601


def test_llm_config_dotenv_and_provider_detection(tmp_path, monkeypatch):
    for var in (
        "GEOAI_PROVIDER",
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "HUMBOLDT_MODEL",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENROUTER_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    # Default auto fallback when no keys are set -> Ollama
    cfg_default = llm_config.resolve_llm_config(load_env_file=False)
    assert cfg_default.provider == "ollama"
    assert "11434" in cfg_default.base_url

    # Gemini auto-detection from .env
    env_file = tmp_path / ".env"
    env_file.write_text('GEMINI_API_KEY="test-gemini-key"\n', encoding="utf-8")
    assert llm_config.load_dotenv(str(env_file)) == 1
    cfg_gemini = llm_config.resolve_llm_config(load_env_file=False)
    assert cfg_gemini.provider == "gemini"
    assert cfg_gemini.api_key == "test-gemini-key"

    # Explicit preset overrides auto-detection
    cfg_openrouter = llm_config.resolve_llm_config(provider="openrouter", load_env_file=False)
    assert cfg_openrouter.provider == "openrouter"
    assert "openrouter.ai" in cfg_openrouter.base_url


def test_pyproject_metadata_and_modules_valid():
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["name"] == "humboldt-geoai"
    scripts = data["project"]["scripts"]
    assert {"geoai", "humboldt", "geoai-web", "geoai-mcp"}.issubset(scripts.keys())
    for target in scripts.values():
        module, _, attr = target.partition(":")
        assert module.startswith("humboldt_geoai."), target
        assert (REPO_ROOT / "src" / Path(*module.split(".")).with_suffix(".py")).is_file(), target
        assert attr == "main"


def test_cli_list_describe_and_run_tool(tmp_path):
    r_list = subprocess.run(
        [sys.executable, "-m", "humboldt_geoai.geoai_cli", "list-tools"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "buffer_geometry" in r_list.stdout
    assert "export_layer" in r_list.stdout

    r_desc = subprocess.run(
        [sys.executable, "-m", "humboldt_geoai.geoai_cli", "describe-tool", "detect_optimal_utm"],
        capture_output=True,
        text=True,
        check=True,
    )
    schema = json.loads(r_desc.stdout)
    assert schema["name"] == "detect_optimal_utm"

    r_run = subprocess.run(
        [
            sys.executable,
            "-m", "humboldt_geoai.geoai_cli",
            "--workspace",
            str(tmp_path),
            "run-tool",
            "detect_optimal_utm",
            "--args-json",
            '{"latitude": 48.5234, "longitude": 7.7381}',
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(r_run.stdout)
    assert out["epsg"] == "EPSG:32632"

    # --arg KEY=VALUE (numbers and raw strings)
    r_kv = subprocess.run(
        [
            sys.executable,
            "-m", "humboldt_geoai.geoai_cli",
            "run-tool",
            "detect_optimal_utm",
            "--arg",
            "latitude=48.5734",
            "--arg",
            "longitude=7.7521",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(r_kv.stdout)["epsg"] == "EPSG:32632"

    r_str = subprocess.run(
        [
            sys.executable,
            "-m", "humboldt_geoai.geoai_cli",
            "run-tool",
            "geohash_convert",
            "--arg",
            "geohash=u4pruydqqvj",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    gh_out = json.loads(r_str.stdout)
    assert gh_out["mode"] == "decode"
    assert abs(gh_out["center"]["latitude"] - 57.64911) < 1e-4

    # --args-file with JSON file and --arg override
    args_file = tmp_path / "utm_args.json"
    args_file.write_text(json.dumps({"latitude": 0.0, "longitude": 0.0}), encoding="utf-8")
    r_file = subprocess.run(
        [
            sys.executable,
            "-m", "humboldt_geoai.geoai_cli",
            "run-tool",
            "detect_optimal_utm",
            "--args-file",
            str(args_file),
            "--arg",
            "latitude=48.5734",
            "--arg",
            "longitude=7.7521",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(r_file.stdout)["epsg"] == "EPSG:32632"

    # Missing '=' in --arg returns exit 2
    r_bad = subprocess.run(
        [
            sys.executable,
            "-m", "humboldt_geoai.geoai_cli",
            "run-tool",
            "detect_optimal_utm",
            "--arg",
            "latitude_without_equals",
        ],
        capture_output=True,
        text=True,
    )
    assert r_bad.returncode == 2

    # Test real CLI MCP subprocess round-trip
    mcp_in = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}) + "\n"
    r_mcp = subprocess.run(
        [sys.executable, "-m", "humboldt_geoai.geoai_cli", "mcp"],
        input=mcp_in,
        capture_output=True,
        text=True,
        check=True,
    )
    mcp_resp = json.loads(r_mcp.stdout.strip())
    assert mcp_resp == {"jsonrpc": "2.0", "id": 1, "result": {}}


# ---------------------------------------------------------------------------
# 8. Hazard feeds (input validation) & Offline Spatial Analysis
# ---------------------------------------------------------------------------


def test_hazard_tools_validate_inputs_without_network():
    bad_cat = json.loads(hazard_tools.query_natural_events(category="meteors"))
    assert "error" in bad_cat
    bad_bbox = json.loads(hazard_tools.query_earthquakes(bbox=[10, 50, 5, 40]))
    assert "error" in bad_bbox
    bad_pt = json.loads(hazard_tools.query_earthquakes(lat=95, lon=0))
    assert "error" in bad_pt


def test_solar_position_noaa_reference_values():
    # Strasbourg summer solstice: max elevation ~ 90 - 48.58 + 23.44 = 64.86 deg near solar noon
    res = json.loads(spatial_analysis_tools.calculate_solar_position(48.5734, 7.7521, "2026-06-21T11:30:00Z"))
    assert 64.0 < res["solar_elevation_degrees"] < 65.5
    assert 150 < res["solar_azimuth_degrees"] < 210  # roughly due south
    assert res["day_condition"] == "normal"
    assert 15.5 < res["day_length_hours"] < 16.5  # ~16h daylight at 48.6N on solstice
    noon_hh = int(res["solar_noon_utc"][11:13])
    assert noon_hh == 11  # Solar noon ~11:31 UTC at lon 7.75E

    polar = json.loads(spatial_analysis_tools.calculate_solar_position(78.22, 15.65, "2026-12-21T12:00:00Z"))
    assert polar["day_condition"] == "polar_night"
    assert polar["sunrise_utc"] is None


def test_geohash_known_reference_and_roundtrip():
    # Wikipedia reference: 57.64911, 10.40744 -> u4pruydqqvj
    enc = json.loads(spatial_analysis_tools.geohash_convert(lat=57.64911, lon=10.40744, precision=11))
    assert enc["geohash"] == "u4pruydqqvj"
    dec = json.loads(spatial_analysis_tools.geohash_convert(geohash="u4pruydqqvj"))
    assert abs(dec["center"]["latitude"] - 57.64911) < 1e-4
    assert abs(dec["center"]["longitude"] - 10.40744) < 1e-4
    assert "error" in json.loads(spatial_analysis_tools.geohash_convert(geohash="abc!"))


def _grid_points(n_side, spacing_deg, lon0=7.0, lat0=48.0):
    feats = []
    for i in range(n_side):
        for j in range(n_side):
            feats.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [lon0 + i * spacing_deg, lat0 + j * spacing_deg]},
                    "properties": {"id": f"{i}-{j}"},
                }
            )
    return {"type": "FeatureCollection", "features": feats}


def test_nearest_neighbor_index_dispersed_vs_clustered():
    grid = _grid_points(6, 0.05)  # regular lattice -> dispersed (R > 1)
    res_grid = json.loads(spatial_analysis_tools.nearest_neighbor_index(grid))
    assert res_grid["nearest_neighbor_ratio"] > 1.2
    assert res_grid["pattern_verdict"] == "Dispersed"

    # Two tight clusters far apart inside a large study area -> clustered (R < 1)
    clustered = _grid_points(4, 0.001, 7.0, 48.0)
    clustered["features"] += _grid_points(4, 0.001, 7.5, 48.4)["features"]
    res_cl = json.loads(spatial_analysis_tools.nearest_neighbor_index(clustered, study_area_sq_km=2500))
    assert res_cl["nearest_neighbor_ratio"] < 0.5
    assert res_cl["pattern_verdict"] == "Clustered"


def test_voronoi_simplify_and_line_sampling_chain(tmp_path):
    layer_store.set_default_store(layer_store.LayerStore(workspace_dir=str(tmp_path)))
    reg = tool_registry.create_registry()

    pts = _grid_points(3, 0.05)
    vor = json.loads(reg.invoke("generate_voronoi_polygons", {"geojson": json.dumps(pts)}, compact_layers=True, save_as="vor"))
    assert vor["layer_handle"] == "@vor"
    assert vor["feature_count"] == 9
    vor_full = layer_store.get_default_store().get_layer("@vor")
    assert all(f["geometry"]["type"] == "Polygon" for f in vor_full["features"])
    assert all("id" in f["properties"] for f in vor_full["features"])

    # Wiggly line: simplify reduces vertices, then sample points every 500 m
    coords = [[7.0 + k * 0.001, 48.0 + (0.00005 if k % 2 else 0.0)] for k in range(200)]
    line = json.dumps({"type": "LineString", "coordinates": coords})
    simp = json.loads(reg.invoke("simplify_geometry", {"geojson": line, "tolerance_meters": 20}))
    assert simp["properties"]["vertices_after"] < simp["properties"]["vertices_before"]

    samp = json.loads(reg.invoke("interpolate_points_along_line", {"geojson": line, "interval_meters": 500}))
    length = samp["properties"]["line_length_m"]
    assert 14000 < length < 15500  # ~0.199 deg lon at 48N ~ 14.8 km
    assert samp["features"][0]["properties"]["distance_m"] == 0.0
    assert abs(samp["features"][-1]["properties"]["distance_m"] - length) < 0.01


# ---------------------------------------------------------------------------
# 9. Expanded GIS Tools (v0.5.0: +17 tools & spectral indices)
# ---------------------------------------------------------------------------


def test_vector_filter_repair_aggregate_distance_and_hull():
    # filter_features: numeric gte, contains, geometry_type, and bbox
    pts = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [7.74, 48.58]}, "properties": {"id": "A", "val": 10}},
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [7.75, 48.59]}, "properties": {"id": "B", "val": 25}},
            {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[[7.70, 48.55], [7.72, 48.55], [7.72, 48.57], [7.70, 48.57], [7.70, 48.55]]]}, "properties": {"id": "C", "val": 40}},
        ],
    }
    flt = json.loads(vector_tools.filter_features(pts, field="val", operator="gte", value=20, geometry_type="Point"))
    assert flt["properties"]["matched_count"] == 1
    assert flt["features"][0]["properties"]["id"] == "B"
    assert "error" in json.loads(vector_tools.filter_features(pts, field="val", operator="bad_op", value=1))

    # validate_and_repair_geometries on self-intersecting bowtie polygon
    bowtie = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[0.0, 0.0], [2.0, 2.0], [2.0, 0.0], [0.0, 2.0], [0.0, 0.0]]],
                },
                "properties": {"name": "bowtie"},
            }
        ],
    }
    rep = json.loads(vector_tools.validate_and_repair_geometries(bowtie, repair=True, explode_collections=True))
    assert rep["properties"]["invalid_count"] == 1
    assert rep["properties"]["repaired_count"] == 1
    assert rep["features"][0]["properties"]["_was_valid"] is False
    assert rep["features"][0]["properties"]["_repaired"] is True

    # aggregate_points_in_polygons
    polys = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[[7.73, 48.57], [7.76, 48.57], [7.76, 48.60], [7.73, 48.60], [7.73, 48.57]]]}, "properties": {"zone": "Z1"}},
            {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[[8.00, 48.57], [8.03, 48.57], [8.03, 48.60], [8.00, 48.60], [8.00, 48.57]]]}, "properties": {"zone": "Z2"}},
        ],
    }
    agg = json.loads(vector_tools.aggregate_points_in_polygons(polys, pts, value_field="val", keep_empty=False))
    assert len(agg["features"]) == 1
    assert agg["features"][0]["properties"]["zone"] == "Z1"
    assert agg["features"][0]["properties"]["point_count"] == 2
    assert agg["features"][0]["properties"]["val_sum"] == 35.0
    assert agg["features"][0]["properties"]["point_density_per_sq_km"] > 0

    # compute_distance_matrix (k-nearest spider LineStrings)
    only_pts = json.loads(vector_tools.filter_features(pts, geometry_type="Point"))
    dmat = json.loads(vector_tools.compute_distance_matrix(only_pts, k_nearest=1, origin_id_field="id", destination_id_field="id"))
    assert dmat["properties"]["link_count"] == 2
    assert dmat["features"][0]["geometry"]["type"] == "LineString"
    assert dmat["features"][0]["properties"]["distance_km"] > 0.5

    # generate_concave_hull_and_tin: all 3 modes (L-shape polygon for pole_of_inaccessibility)
    grid = _grid_points(4, 0.02, 7.70, 48.55)
    tin = json.loads(vector_tools.generate_concave_hull_and_tin(grid, mode="delaunay_tin"))
    assert tin["properties"]["triangle_count"] >= 18
    ch = json.loads(vector_tools.generate_concave_hull_and_tin(grid, mode="concave_hull", ratio=0.2))
    assert ch["features"][0]["geometry"]["type"] in ("Polygon", "MultiPolygon")

    l_poly = {
        "type": "Feature",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[7.70, 48.55], [7.74, 48.55], [7.74, 48.56], [7.71, 48.56], [7.71, 48.59], [7.70, 48.59], [7.70, 48.55]]],
        },
        "properties": {"shape": "L"},
    }
    pole = json.loads(vector_tools.generate_concave_hull_and_tin(l_poly, mode="pole_of_inaccessibility", tolerance_meters=5.0))
    assert pole["features"][0]["geometry"]["type"] == "Point"
    assert pole["features"][0]["properties"]["inscribed_radius_m"] > 200.0


def test_geodesic_destination_and_slippy_tiles():
    # Direct problem + inverse round-trip check
    dest = json.loads(geodesy_tools.calculate_geodesic_destination(48.5818885, 7.7510521, 90.0, 5000.0, num_arc_points=10))
    d_lat = dest["properties"]["destination"]["latitude"]
    d_lon = dest["properties"]["destination"]["longitude"]
    inv = json.loads(geodesy_tools.calculate_azimuth_bearing(48.5818885, 7.7510521, d_lat, d_lon))
    assert math.isclose(inv["distance_meters"], 5000.0, abs_tol=0.5)
    assert math.isclose(inv["compass_bearing_degrees"], 90.0, abs_tol=0.1)

    # Slippy tile <-> Quadkey round trip + bbox tile grid
    enc = json.loads(geodesy_tools.slippy_tile_convert(lat=48.5818885, lon=7.7510521, zoom=14))
    dec_qk = json.loads(geodesy_tools.slippy_tile_convert(quadkey=enc["quadkey"]))
    assert dec_qk["x"] == enc["x"] and dec_qk["y"] == enc["y"] and dec_qk["z"] == 14
    tile_grid = json.loads(geodesy_tools.slippy_tile_convert(bbox=[7.72, 48.56, 7.78, 48.60], zoom=13))
    assert tile_grid["properties"]["tile_count"] >= 4
    assert tile_grid["features"][0]["geometry"]["type"] == "Polygon"


def test_geostatistics_gi_star_idw_and_ols_and_layer_chain(tmp_path):
    # Hot cluster around (7.74, 48.58) vs cold cluster around (7.84, 48.58)
    feats = []
    for idx, (dx, dy, val) in enumerate(
        [
            (0.00, 0.00, 100.0), (0.01, 0.00, 98.0), (0.00, 0.01, 96.0), (0.01, 0.01, 95.0),
            (0.10, 0.00, 2.0), (0.11, 0.00, 3.0), (0.10, 0.01, 1.0), (0.11, 0.01, 4.0),
        ]
    ):
        feats.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [7.74 + dx, 48.58 + dy]},
                "properties": {"idx": idx, "score": val, "x1": float(idx), "x2": float((idx * idx) % 5)},
            }
        )
    fc = {"type": "FeatureCollection", "features": feats}

    gi = json.loads(spatial_stats.hot_spot_analysis_getis_ord(fc, "score", distance_threshold_km=2.0))
    assert gi["properties"]["hot_spots"] >= 4
    assert gi["properties"]["cold_spots"] >= 4
    assert gi["features"][0]["properties"]["gi_bin"] >= 2
    assert gi["features"][4]["properties"]["gi_bin"] <= -2

    # IDW interpolation surface + LOOCV
    idw = json.loads(spatial_stats.idw_spatial_interpolation(fc, "score", power=2.0, grid_size=6))
    assert idw["properties"]["cell_count"] == 36
    assert 0.0 <= idw["properties"]["loocv"]["r_squared"] <= 1.0

    # OLS exact recovery: y = 2 + 3*x1 - 1.5*x2
    ols_feats = []
    for i in range(12):
        x1 = float(i + 1)
        x2 = float((i * 3) % 7)
        y = 2.0 + 3.0 * x1 - 1.5 * x2
        ols_feats.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [7.7 + i * 0.01, 48.5 + (i % 3) * 0.01]},
                "properties": {"y": y, "x1": x1, "x2": x2},
            }
        )
    ols = json.loads(spatial_stats.spatial_regression_ols({"type": "FeatureCollection", "features": ols_feats}, "y", ["x1", "x2"]))
    assert math.isclose(ols["properties"]["r_squared"], 1.0, abs_tol=1e-9)
    coeffs = {c["variable"]: c["coefficient"] for c in ols["properties"]["coefficients"]}
    assert math.isclose(coeffs["Intercept"], 2.0, abs_tol=1e-6)
    assert math.isclose(coeffs["x1"], 3.0, abs_tol=1e-6)
    assert math.isclose(coeffs["x2"], -1.5, abs_tol=1e-6)

    # @layer chaining across tessellation -> aggregate -> Getis-Ord Gi*
    layer_store.set_default_store(layer_store.LayerStore(workspace_dir=str(tmp_path)))
    reg = tool_registry.create_registry()
    reg.invoke("generate_tessellation", {"bbox": [7.73, 48.57, 7.86, 48.60], "shape_type": "square", "cell_size_km": 2.0}, compact_layers=True, save_as="grid")
    reg.invoke("aggregate_points_in_polygons", {"polygons_geojson": "@grid", "points_geojson": json.dumps(fc), "value_field": "score"}, compact_layers=True, save_as="agg_grid")
    agg_layer = layer_store.get_default_store().get_layer("@agg_grid")
    assert sum(f["properties"]["point_count"] for f in agg_layer["features"]) == 8


def test_hydrology_line_of_sight_and_raster_change():
    # Funnel bowl draining to center-bottom pit (row=3, col=2)
    bowl = [
        [100, 90, 80, 90, 100],
        [90, 70, 50, 70, 90],
        [80, 50, 20, 50, 80],
        [75, 40, 5, 40, 75],
        [85, 60, 30, 60, 85],
    ]
    hydro = json.loads(terrain_tools.analyze_terrain_hydrology(bowl, cell_size_meters=30.0))
    assert hydro["hydrology"]["max_flow_accumulation_cells"] == 25
    assert hydro["hydrology"]["outlet_cell"] == {"row": 3, "col": 2}
    assert hydro["hydrology"]["sink_count"] == 1
    assert hydro["morphometry"]["landform_counts"]["valley"] >= 1

    # Line of Sight: obstructed by mid peak, becomes visible when observer tower raised
    blocked = json.loads(
        terrain_tools.calculate_line_of_sight(
            48.44286, 7.39638, 48.43206, 7.4126,
            observer_height_m=2.0, target_height_m=2.0,
            elevations_m=[680.0, 568.0, 765.0, 560.0, 586.0],
        )
    )
    assert blocked["properties"]["is_visible"] is False
    req_h = blocked["properties"]["required_observer_height_m"]
    assert req_h > 250.0
    cleared = json.loads(
        terrain_tools.calculate_line_of_sight(
            48.44286, 7.39638, 48.43206, 7.4126,
            observer_height_m=req_h + 5.0, target_height_m=2.0,
            elevations_m=[680.0, 568.0, 765.0, 560.0, 586.0],
        )
    )
    assert cleared["properties"]["is_visible"] is True

    # New spectral indices + dNBR change detection
    savi = json.loads(raster_tools.calculate_spectral_indices([[0.1, 0.2]], [[0.7, 0.6]], index_type="savi"))
    assert savi["index"] == "SAVI" and savi["statistics"]["mean"] > 0.4
    mndwi = json.loads(raster_tools.calculate_spectral_indices(green_band=[[0.5, 0.1]], swir_band=[[0.1, 0.5]], index_type="mndwi"))
    assert mndwi["index"] == "MNDWI" and mndwi["vegetation_classification"]["open_water_pct"] == 50.0
    ndsi = json.loads(raster_tools.calculate_spectral_indices(green_band=[[0.8, 0.2]], swir_band=[[0.1, 0.6]], index_type="ndsi"))
    assert ndsi["index"] == "NDSI" and ndsi["vegetation_classification"]["snow_or_ice_pct"] == 50.0
    ndbi = json.loads(raster_tools.calculate_spectral_indices(nir_band=[[0.2, 0.6]], swir_band=[[0.6, 0.2]], index_type="ndbi"))
    assert ndbi["index"] == "NDBI"

    chg = json.loads(
        raster_tools.calculate_change_detection(
            [[0.6, 0.5], [0.4, 0.1]],
            [[-0.2, 0.1], [0.4, 0.3]],
            mode="dnbr",
        )
    )
    assert chg["mode"] == "dnbr"
    assert chg["classification"]["high_severity_pct"] == 25.0
    assert chg["classification"]["moderate_low_severity_pct"] == 25.0
    assert chg["classification"]["unburned_pct"] == 25.0
    assert chg["classification"]["enhanced_regrowth_low_pct"] == 25.0


# ---------------------------------------------------------------------------
# 10. Open-Source GIS Library Expansion (v0.6.0: +18 tools -> 80 total)
# ---------------------------------------------------------------------------


def test_pysal_lisa_breaks_ripley_weights_and_kmeans():
    # Spatially separated bimodal cluster (west high=100 vs east low=1) -> clear HH/LL LISA clusters
    pts = [
        (7.70 + i * 0.005, 48.58 + j * 0.005, 100.0 + i)
        for i in range(3)
        for j in range(2)
    ] + [
        (7.80 + i * 0.005, 48.58 + j * 0.005, 1.0 + i)
        for i in range(3)
        for j in range(2)
    ]
    fc = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]}, "properties": {"val": val}}
            for lon, lat, val in pts
        ],
    }

    lisa = json.loads(
        pysal_stats_tools.local_morans_i_lisa(fc, "val", k_neighbors=3, permutations=199, random_seed=7)
    )
    assert lisa["lisa_summary"]["feature_count"] == 12
    assert lisa["lisa_summary"]["cluster_counts"]["HH"] >= 1
    assert lisa["lisa_summary"]["cluster_counts"]["LL"] >= 1

    # Also run on real Strasbourg hex dataset
    hex_path = str(REPO_ROOT / "examples" / "strasbourg_hex_grid_1km.geojson")
    hex_lisa = json.loads(pysal_stats_tools.local_morans_i_lisa(hex_path, "point_count", k_neighbors=6, permutations=99))
    assert hex_lisa["lisa_summary"]["feature_count"] == 77

    # Fisher-Jenks natural breaks gives near-1.0 GVF on bimodal values, plus other break methods
    fj = json.loads(pysal_stats_tools.classify_choropleth_breaks(fc, "val", method="fisher_jenks", num_classes=2))
    assert fj["classification_summary"]["goodness_of_variance_fit_gvf"] > 0.95
    for m in ("quantile", "equal_interval", "std_mean", "head_tail"):
        cls_res = json.loads(pysal_stats_tools.classify_choropleth_breaks(fc, "val", method=m, num_classes=3))
        assert "bins" in cls_res["classification_summary"]

    # Ripley's K on real Strasbourg tram stops
    tram_path = str(REPO_ROOT / "examples" / "strasbourg_tram_stops.geojson")
    rip = json.loads(pysal_stats_tools.ripleys_k_function(tram_path, num_steps=5, permutations=19, random_seed=11))
    assert rip["point_count"] > 10
    assert len(rip["curve"]) == 5
    assert all(row["k_sq_km"] >= 0 for row in rip["curve"])

    # Contiguity weights (Queen vs Rook on two edge-sharing and one corner-sharing square + hex grid)
    sq_fc = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[[7.70, 48.50], [7.71, 48.50], [7.71, 48.51], [7.70, 48.51], [7.70, 48.50]]]}, "properties": {"id": 0}},
            {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[[7.71, 48.50], [7.72, 48.50], [7.72, 48.51], [7.71, 48.51], [7.71, 48.50]]]}, "properties": {"id": 1}},
            {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[[7.71, 48.51], [7.72, 48.51], [7.72, 48.52], [7.71, 48.52], [7.71, 48.51]]]}, "properties": {"id": 2}},
        ],
    }
    queen = json.loads(pysal_stats_tools.build_spatial_weights_contiguity(sq_fc, criterion="queen", tolerance_km=0.0))
    rook = json.loads(pysal_stats_tools.build_spatial_weights_contiguity(sq_fc, criterion="rook", tolerance_km=0.0))
    assert 2 in queen["neighbors"]["0"]  # shares vertex at (7.71, 48.51)
    assert 2 not in rook["neighbors"]["0"]  # shares only a corner, not an edge
    knn_w = json.loads(pysal_stats_tools.build_spatial_weights_contiguity(fc, criterion="knn", k_neighbors=3))
    assert knn_w["min_neighbors"] == 3 and knn_w["max_neighbors"] == 3

    # Spatial K-Means clustering
    km = json.loads(pysal_stats_tools.spatial_clustering_kmeans(fc, n_clusters=3, value_fields=["val"], random_seed=5))
    assert km["clustering_summary"]["n_clusters"] == 3
    assert all(c["member_count"] >= 1 for c in km["clustering_summary"]["clusters"])


def test_turf_geometry_trajectory_graph_and_mcda(tmp_path):
    pt = {"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [7.7510521, 48.5818885]}, "properties": {"name": "Cathedral"}}]}
    rings = json.loads(turf_geometry_tools.generate_multi_ring_buffer(pt, [0.5, 1.0, 2.0], dissolve=True))
    assert len(rings["features"]) == 3
    areas = [f["properties"]["area_sq_km"] for f in rings["features"]]
    # Ring areas pi*(0.5^2), pi*(1^2-0.5^2), pi*(2^2-1^2) -> strictly increasing donuts
    assert 0.7 < areas[0] < 0.85 and 2.2 < areas[1] < 2.5 and 9.0 < areas[2] < 9.8

    # Smooth & densify
    route_path = str(REPO_ROOT / "examples" / "strasbourg_station_to_cathedral_route.geojson")
    orig_route = json.loads((REPO_ROOT / "examples" / "strasbourg_station_to_cathedral_route.geojson").read_text(encoding="utf-8"))
    orig_v = len(orig_route["features"][0]["geometry"]["coordinates"])
    smoothed = json.loads(turf_geometry_tools.smooth_and_densify_geometry(route_path, operation="both", iterations=2, max_segment_km=0.1))
    assert len(smoothed["features"][0]["geometry"]["coordinates"]) > orig_v

    # Slice and chunk line along WGS84 (sum must match OSRM route distance_km = 3.241 km)
    chunked = json.loads(turf_geometry_tools.slice_and_chunk_line(route_path, chunk_length_km=0.4))
    chunk_sum = sum(f["properties"]["length_km"] for f in chunked["features"])
    expected_len = orig_route["features"][0]["properties"]["distance_km"]
    assert len(chunked["features"]) == 9 and abs(chunk_sum - expected_len) < 0.01

    # Topology ops: kinks, polygonize, explode
    bowtie = {"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[7.70, 48.50], [7.72, 48.52], [7.72, 48.50], [7.70, 48.52]]}, "properties": {}}]}
    kinks = json.loads(turf_geometry_tools.topology_ops_explode_and_polygonize(bowtie, operation="kinks"))
    assert len(kinks["features"]) == 1

    box_edges = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[7.70, 48.50], [7.71, 48.50]]}, "properties": {}},
            {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[7.71, 48.50], [7.71, 48.51]]}, "properties": {}},
            {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[7.71, 48.51], [7.70, 48.51]]}, "properties": {}},
            {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[7.70, 48.51], [7.70, 48.50]]}, "properties": {}},
        ],
    }
    polys = json.loads(turf_geometry_tools.topology_ops_explode_and_polygonize(box_edges, operation="polygonize"))
    assert len(polys["features"]) == 1 and polys["features"][0]["properties"]["area_sq_km"] > 0.5
    exploded = json.loads(turf_geometry_tools.topology_ops_explode_and_polygonize(bowtie, operation="explode"))
    assert len(exploded["features"]) == 4

    # MovingPandas trajectory (3 stationary stop points for 180s, then move east)
    traj = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [7.7500, 48.5800]}, "properties": {"timestamp": "2026-12-04T08:00:00Z"}},
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [7.7501, 48.5800]}, "properties": {"timestamp": "2026-12-04T08:01:30Z"}},
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [7.7501, 48.5801]}, "properties": {"timestamp": "2026-12-04T08:03:00Z"}},
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [7.7650, 48.5800]}, "properties": {"timestamp": "2026-12-04T08:04:00Z"}},
        ],
    }
    traj_res = json.loads(turf_geometry_tools.analyze_gps_trajectory(traj, stop_radius_m=50.0, min_stop_duration_sec=120.0))
    assert traj_res["trajectory_summary"]["stop_count"] == 1
    assert 85.0 <= traj_res["features"][2]["properties"]["bearing_deg"] <= 95.0

    # OSMnx network graph topology + Brandes centrality + Dijkstra path on connected cross graph
    graph_fc = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[7.70, 48.58], [7.71, 48.58]]}, "properties": {}},
            {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[7.71, 48.58], [7.72, 48.58]]}, "properties": {}},
            {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[7.71, 48.57], [7.71, 48.58]]}, "properties": {}},
            {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[7.71, 48.58], [7.71, 48.59]]}, "properties": {}},
        ],
    }
    net = json.loads(
        turf_geometry_tools.analyze_spatial_network_graph(
            graph_fc, origin=[7.70, 48.58], destination=[7.72, 48.58]
        )
    )
    assert net["network_summary"]["node_count"] == 5
    assert net["network_summary"]["edge_count"] == 4
    assert net["network_summary"]["connected_components"] == 1
    assert net["network_summary"]["dead_end_nodes"] == 4
    assert net["network_summary"]["intersection_nodes"] == 1
    assert net["network_summary"]["shortest_path"]["reachable"] is True

    # Spatial Suitability MCDA
    mcda_fc = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [7.70, 48.58]}, "properties": {"name": "ideal", "solar": 100, "cost": 10}},
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [7.71, 48.58]}, "properties": {"name": "worst", "solar": 20, "cost": 90}},
        ],
    }
    mcda = json.loads(
        turf_geometry_tools.spatial_suitability_mcda(
            mcda_fc, criteria=["solar", "cost"], weights=[0.6, 0.4], benefit_flags=[True, False]
        )
    )
    assert mcda["features"][0]["properties"]["name"] == "ideal"
    assert mcda["features"][0]["properties"]["suitability_score"] == 1.0
    assert mcda["features"][1]["properties"]["suitability_score"] == 0.0

    # @layer chain via ToolRegistry(compact_layers=True)
    layer_store.set_default_store(layer_store.LayerStore(workspace_dir=str(tmp_path)))
    reg = tool_registry.create_registry()
    reg.invoke("generate_multi_ring_buffer", {"geojson": pt, "distances_km": [0.5, 1.0]}, compact_layers=True, save_as="rings")
    chained = json.loads(reg.invoke("classify_choropleth_breaks", {"geojson": "@last", "value_field": "area_sq_km", "method": "equal_interval", "num_classes": 2}))
    assert len(chained["features"]) == 2 and "class_index" in chained["features"][0]["properties"]


def test_raster_hydro_viewshed_pluscode_and_ecef_enu():
    # Priority-Flood fills an interior depression pit (5.0 -> ~20.0) cleanly
    pit_dem = [
        [30.0, 30.0, 20.0, 30.0, 30.0],
        [30.0, 25.0, 22.0, 25.0, 30.0],
        [30.0, 22.0, 5.0, 22.0, 30.0],
        [30.0, 25.0, 22.0, 25.0, 30.0],
        [30.0, 30.0, 25.0, 30.0, 30.0],
    ]
    hydro = json.loads(
        raster_hydro_grid_tools.fill_depressions_and_delineate_watersheds(
            pit_dem, cell_size_meters=30.0, stream_threshold=4
        )
    )
    assert hydro["filled_cell_count"] >= 1
    assert hydro["max_fill_depth_m"] > 14.0
    assert hydro["filled_dem_grid"][2][2] >= 20.0
    assert hydro["max_strahler_order"] >= 1

    # Contours on tilted planar ramp
    ramp = [[100.0 - 10.0 * r for _ in range(4)] for r in range(4)]
    contours = json.loads(
        raster_hydro_grid_tools.generate_contour_isolines(
            ramp, origin_lon=7.70, origin_lat=48.60, cell_size_deg=0.01, interval=10.0, base_level=0.0
        )
    )
    assert len(contours["features"]) >= 2

    # Zonal stats over inner top-left 2x2 pixels (100, 100, 90, 90 -> mean=95, min=90, max=100)
    zone = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[[7.70, 48.58], [7.72, 48.58], [7.72, 48.60], [7.70, 48.60], [7.70, 48.58]]]}, "properties": {"id": 1}}
        ],
    }
    zonal = json.loads(
        raster_hydro_grid_tools.calculate_raster_zonal_stats(
            zone, ramp, origin_lon=7.70, origin_lat=48.60, cell_size_deg=0.01
        )
    )
    zprops = zonal["features"][0]["properties"]
    assert zprops["zonal_count"] == 4
    assert zprops["zonal_min"] == 90.0 and zprops["zonal_max"] == 100.0 and zprops["zonal_mean"] == 95.0

    # Viewshed: high wall at col 2 blocks cols 3 & 4 from observer at (2, 0)
    wall_dem = [
        [10.0, 10.0, 100.0, 10.0, 10.0],
        [10.0, 10.0, 100.0, 10.0, 10.0],
        [10.0, 10.0, 100.0, 10.0, 10.0],
    ]
    vs = json.loads(
        raster_hydro_grid_tools.calculate_viewshed_grid(
            wall_dem, cell_size_meters=50.0, observer_row=1, observer_col=0, observer_height_m=2.0
        )
    )
    assert vs["viewshed_mask"][1][1] == 1
    assert vs["viewshed_mask"][1][2] == 1
    assert vs["viewshed_mask"][1][4] == 0

    # Google Open Location Code official reference vectors
    p1 = json.loads(raster_hydro_grid_tools.plus_code_convert("encode", 47.365590, 8.524997, code_length=10))
    assert p1["plus_code"] == "8FVC9G8F+6X"
    p2 = json.loads(raster_hydro_grid_tools.plus_code_convert("encode", 47.0000625, 8.0000625, code_length=10))
    assert p2["plus_code"] == "8FVC2222+22"
    dec = json.loads(raster_hydro_grid_tools.plus_code_convert("decode", code="8FVC9G8F+6X"))
    assert abs(dec["center_latitude"] - 47.3655625) < 1e-6

    # Space Geodesy: WGS84 (0, 0, 0) -> (6378137, 0, 0) + roundtrip + ENU East target
    ecef = json.loads(raster_hydro_grid_tools.convert_ecef_and_enu("geodetic_to_ecef", points=[[0.0, 0.0, 0.0], [7.7510521, 48.5818885, 144.0]]))
    assert math.isclose(ecef["results"][0]["ecef_m"][0], 6378137.0, abs_tol=0.01)
    assert abs(ecef["results"][0]["ecef_m"][1]) < 0.01 and abs(ecef["results"][0]["ecef_m"][2]) < 0.01

    back = json.loads(raster_hydro_grid_tools.convert_ecef_and_enu("ecef_to_geodetic", points=[ecef["results"][1]["ecef_m"]]))
    assert math.isclose(back["results"][0]["geodetic_deg_m"][0], 7.7510521, abs_tol=1e-6)
    assert math.isclose(back["results"][0]["geodetic_deg_m"][1], 48.5818885, abs_tol=1e-6)

    enu = json.loads(
        raster_hydro_grid_tools.convert_ecef_and_enu(
            "geodetic_to_enu", points=[[7.7610521, 48.5818885, 144.0]], ref_lat=48.5818885, ref_lon=7.7510521, ref_alt_m=144.0
        )
    )
    assert enu["results"][0]["enu_m"][0] > 700.0
    assert 89.0 < enu["results"][0]["azimuth_deg"] < 91.0
