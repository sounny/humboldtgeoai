"""Tests for the 6 open-data and trajectory/spatiotemporal tools in open_data_tools.py."""

from __future__ import annotations

import json
from pathlib import Path

from humboldt_geoai import open_data_tools
from humboldt_geoai.layer_store import LayerStore, set_default_store
from humboldt_geoai.open_data_tools import (
    calculate_line_sinuosity_metrics,
    query_country_profile,
    query_fema_disaster_declarations,
    query_inaturalist_observations,
    query_usgs_point_elevation,
    spatiotemporal_dbscan,
)
from humboldt_geoai.tool_registry import create_registry

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_six_tools_registered_with_clean_schemas():
    reg = create_registry()
    names = set(reg.list_tool_names())
    expected = {
        "query_inaturalist_observations",
        "query_country_profile",
        "query_fema_disaster_declarations",
        "query_usgs_point_elevation",
        "calculate_line_sinuosity_metrics",
        "spatiotemporal_dbscan",
    }
    assert expected.issubset(names)
    assert len(names) == 150


def test_offline_sinuosity_and_spatiotemporal_dbscan_on_real_fixtures(tmp_path):
    store = LayerStore(workspace_dir=str(tmp_path))
    set_default_store(store)

    route_path = str(REPO_ROOT / "examples" / "strasbourg_station_to_cathedral_route.geojson")
    sin_res = json.loads(calculate_line_sinuosity_metrics(route_path))
    assert sin_res["type"] == "FeatureCollection"
    assert sin_res["properties"]["feature_count"] == 1
    feat_props = sin_res["features"][0]["properties"]
    assert feat_props["geodesic_length_km"] > 2.5
    assert feat_props["straight_line_distance_km"] > 1.0
    assert feat_props["sinuosity_ratio"] >= 1.0
    assert feat_props["vertex_count"] > 10

    quakes_path = str(REPO_ROOT / "examples" / "usgs_earthquakes_m45_30d.geojson")
    quakes_raw = json.loads(Path(quakes_path).read_text(encoding="utf-8"))
    store.save_layer(quakes_raw, name="quakes_real", source_tool="fixture")

    st_res = json.loads(
        spatiotemporal_dbscan(
            "@quakes_real",
            time_field="time_utc",
            eps_km=250.0,
            eps_hours=168.0,
            min_samples=3,
        )
    )
    assert st_res["type"] == "FeatureCollection"
    assert st_res["properties"]["feature_count"] == len(quakes_raw["features"])
    assert st_res["properties"]["cluster_count"] >= 1
    assert any(f["properties"]["cluster_id"] >= 0 for f in st_res["features"])
    assert any(f["properties"]["cluster_id"] == -1 for f in st_res["features"])

    bad_sin = json.loads(calculate_line_sinuosity_metrics(quakes_path))
    assert "error" in bad_sin


def test_query_inaturalist_observations_shape(monkeypatch):
    sample_payload = {
        "total_results": 25314,
        "results": [
            {
                "id": 419455085,
                "quality_grade": "research",
                "observed_on": "2026-12-09",
                "place_guess": "Chemin de la Faisanderie, Illkirch-Graffenstaden, Grand Est, FR",
                "uri": "https://www.inaturalist.org/observations/419455085",
                "geojson": {"type": "Point", "coordinates": [7.75002, 48.527555]},
                "taxon": {
                    "name": "Salamandra salamandra terrestris",
                    "preferred_common_name": "Barred Fire Salamander",
                    "iconic_taxon_name": "Amphibia",
                },
            }
        ],
    }
    monkeypatch.setattr(open_data_tools, "_fetch_json", lambda url, params, timeout: sample_payload)
    out = json.loads(query_inaturalist_observations(48.5819, 7.7511, radius_km=10.0, limit=5))
    assert out["type"] == "FeatureCollection"
    assert out["properties"]["returned_count"] == 1
    props = out["features"][0]["properties"]
    assert props["species"] == "Salamandra salamandra terrestris"
    assert props["quality_grade"] == "research"

    bad = json.loads(query_inaturalist_observations(95.0, 7.75))
    assert "error" in bad


def test_query_country_profile_world_bank_iso_and_name(monkeypatch):
    wb_single = [
        {"page": 1, "pages": 1, "per_page": "50", "total": 1},
        [
            {
                "id": "MAR",
                "iso2Code": "MA",
                "name": "Morocco",
                "region": {"id": "MEA", "value": "Middle East, North Africa, Afghanistan & Pakistan"},
                "adminregion": {"id": "MNA", "value": "Middle East, North Africa, Afghanistan & Pakistan"},
                "incomeLevel": {"id": "LMC", "value": "Lower middle income"},
                "lendingType": {"id": "IBD", "value": "IBRD"},
                "capitalCity": "Rabat",
                "longitude": "-6.8704",
                "latitude": "33.9905",
            }
        ],
    ]
    monkeypatch.setattr(open_data_tools, "_fetch_json", lambda url, params, timeout: wb_single)
    out_iso = json.loads(query_country_profile("MAR"))
    assert out_iso["profile"]["iso3"] == "MAR"
    assert out_iso["profile"]["capital_city"] == "Rabat"
    assert out_iso["capital"]["features"][0]["geometry"]["type"] == "Point"

    wb_list = [
        {"page": 1, "pages": 1, "per_page": "400", "total": 2},
        [
            wb_single[1][0],
            {
                "id": "WLD",
                "iso2Code": "1W",
                "name": "World",
                "region": {"id": "NA", "value": "Aggregates"},
                "incomeLevel": {"id": "NA", "value": "Aggregates"},
                "lendingType": {"id": "", "value": "Not classified"},
                "capitalCity": "",
                "longitude": "",
                "latitude": "",
            },
        ],
    ]
    monkeypatch.setattr(open_data_tools, "_fetch_json", lambda url, params, timeout: wb_list)
    out_name = json.loads(query_country_profile("Morocco"))
    assert out_name["profile"]["iso2"] == "MA"
    out_missing = json.loads(query_country_profile("Atlantis"))
    assert "error" in out_missing


def test_query_fema_disaster_declarations_and_usgs_epqs(monkeypatch):
    fema_payload = {
        "DisasterDeclarationsSummaries": [
            {
                "femaDeclarationString": "FM-5677-TX",
                "disasterNumber": 5677,
                "state": "TX",
                "declarationType": "FM",
                "declarationDate": "2026-09-15T00:00:00.000Z",
                "fyDeclared": 2026,
                "incidentType": "Fire",
                "declarationTitle": "HYDRA FIRE",
                "designatedArea": "Bosque (County)",
                "incidentBeginDate": "2026-09-15T00:00:00.000Z",
                "incidentEndDate": "2026-09-25T00:00:00.000Z",
                "region": 6,
            }
        ]
    }
    monkeypatch.setattr(open_data_tools, "_fetch_json", lambda url, params, timeout: fema_payload)
    fema_out = json.loads(query_fema_disaster_declarations("tx", limit=5, incident_type="Fire"))
    assert fema_out["record_count"] == 1
    assert fema_out["records"][0]["fema_declaration_string"] == "FM-5677-TX"
    assert "error" in json.loads(query_fema_disaster_declarations("TEXAS"))

    epqs_ok = {"location": {"x": -97.7431, "y": 30.2672}, "value": "148.467010498", "rasterId": 81588, "resolution": 1}
    monkeypatch.setattr(open_data_tools, "_fetch_json", lambda url, params, timeout: epqs_ok)
    el_out = json.loads(query_usgs_point_elevation(30.2672, -97.7431, units="meters"))
    assert abs(el_out["elevation"] - 148.46701) < 1e-4
    assert el_out["units"] == "Meters"

    monkeypatch.setattr(open_data_tools, "_fetch_json", lambda url, params, timeout: {"value": -1000000})
    el_oob = json.loads(query_usgs_point_elevation(48.5819, 7.7511))
    assert "error" in el_oob
