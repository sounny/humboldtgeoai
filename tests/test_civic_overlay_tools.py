"""Offline unit tests for civic_overlay_tools (mocked HTTP, hand-computed equal-area overlays)."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

from humboldt_geoai.civic_overlay_tools import (
    compute_per_capita_overlay,
    query_arcgis_featureserver,
    query_census_tiger_boundaries,
)
from humboldt_geoai.spatial_auditor import audit_tool_output


def _mock_resp(payload: dict, status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


def test_query_arcgis_featureserver_rejects_non_https():
    err = query_arcgis_featureserver("http://example.com/arcgis/rest/services/Parks/MapServer/0")
    assert "https://" in err["error"]


def test_query_arcgis_featureserver_decodes_domains_and_paginates():
    pjson_meta = {
        "fields": [
            {
                "name": "park_access",
                "domain": {
                    "type": "codedValue",
                    "codedValues": [
                        {"code": 3, "name": "Open Access"},
                        {"code": 4, "name": "Restricted Access"},
                    ],
                },
            }
        ]
    }
    page_1 = {
        "type": "FeatureCollection",
        "exceededTransferLimit": True,
        "features": [
            {"type": "Feature", "properties": {"park_name": "Zilker", "park_access": 3}, "geometry": {"type": "Point", "coordinates": [-97.77, 30.26]}},
        ],
    }
    page_2 = {
        "type": "FeatureCollection",
        "exceededTransferLimit": False,
        "features": [
            {"type": "Feature", "properties": {"park_name": "Camp", "park_access": 4}, "geometry": {"type": "Point", "coordinates": [-97.78, 30.27]}},
        ],
    }
    with patch("humboldt_geoai.civic_overlay_tools.requests.get", side_effect=[_mock_resp(pjson_meta), _mock_resp(page_1), _mock_resp(page_2)]):
        res = query_arcgis_featureserver(
            "https://server7.tplgis.org/arcgis7/rest/services/ParkServe/ParkServe_ProdNew/MapServer/2",
            max_records=10,
        )
    assert res["type"] == "FeatureCollection"
    assert len(res["features"]) == 2
    assert res["features"][0]["properties"]["park_access_label"] == "Open Access"
    assert res["features"][1]["properties"]["park_access_label"] == "Restricted Access"
    assert res["properties"]["coded_domains"]["park_access"]["3"] == "Open Access"


def test_query_census_tiger_boundaries_validates_layer_and_resolves_cbsa():
    bad = query_census_tiger_boundaries(layer="invalid_layer")
    assert "Unsupported layer" in bad["error"]

    cbsa_resp = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"CBSA": "12420", "NAME": "Austin-Round Rock-San Marcos, TX"},
                "geometry": {"type": "Polygon", "coordinates": [[[-98.3, 29.6], [-97.0, 29.6], [-97.0, 30.9], [-98.3, 30.9], [-98.3, 29.6]]]},
            }
        ],
    }
    zcta_resp = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"ZCTA5": "78704", "POP100": 49197}, "geometry": {"type": "Polygon", "coordinates": [[[-97.8, 30.2], [-97.7, 30.2], [-97.7, 30.3], [-97.8, 30.3], [-97.8, 30.2]]]}},
        ],
    }
    with patch("humboldt_geoai.civic_overlay_tools.requests.get", side_effect=[_mock_resp(cbsa_resp), _mock_resp(zcta_resp)]):
        res = query_census_tiger_boundaries(layer="zcta5", cbsa_code="12420", max_records=100)
    assert res["properties"]["feature_count"] == 1
    assert res["features"][0]["properties"]["ZCTA5"] == "78704"


def test_compute_per_capita_overlay_dissolves_overlaps_and_excludes_low_pop():
    # Two Austin-area zones: residential (pop=1000) and airport/tiny (pop=100 < min_pop 500)
    zones = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"ZCTA5": "78704", "POP100": 1000, "AREALAND": 20_000_000},
                "geometry": {"type": "Polygon", "coordinates": [[[-97.80, 30.20], [-97.70, 30.20], [-97.70, 30.30], [-97.80, 30.30], [-97.80, 30.20]]]},
            },
            {
                "type": "Feature",
                "properties": {"ZCTA5": "78719", "POP100": 100, "AREALAND": 20_000_000},
                "geometry": {"type": "Polygon", "coordinates": [[[-97.70, 30.20], [-97.60, 30.20], [-97.60, 30.30], [-97.70, 30.30], [-97.70, 30.20]]]},
            },
        ],
    }
    # Two identical overlapping Open Access parks + one Restricted Access park inside 78704
    park_open = {"type": "Polygon", "coordinates": [[[-97.76, 30.24], [-97.74, 30.24], [-97.74, 30.26], [-97.76, 30.26], [-97.76, 30.24]]]}
    park_rest = {"type": "Polygon", "coordinates": [[[-97.79, 30.21], [-97.77, 30.21], [-97.77, 30.23], [-97.79, 30.23], [-97.79, 30.21]]]}
    overlays = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"park_name": "Park A", "park_access_label": "Open Access"}, "geometry": park_open},
            {"type": "Feature", "properties": {"park_name": "Park A Duplicate", "park_access_label": "Open Access"}, "geometry": park_open},
            {"type": "Feature", "properties": {"park_name": "Restricted Camp", "park_access_label": "Restricted Access"}, "geometry": park_rest},
        ],
    }

    res_dissolved = compute_per_capita_overlay(
        zones, overlays, filter_field="park_access_label", filter_values=["Open Access"], dissolve_overlay=True, min_pop=500
    )
    res_undissolved = compute_per_capita_overlay(
        zones, overlays, filter_field="park_access_label", filter_values=["Open Access"], dissolve_overlay=False, min_pop=500
    )

    z78704 = next(f["properties"] for f in res_dissolved["features"] if f["properties"]["zone_id"] == "78704")
    z78719 = next(f["properties"] for f in res_dissolved["features"] if f["properties"]["zone_id"] == "78719")
    z78704_raw = next(f["properties"] for f in res_undissolved["features"] if f["properties"]["zone_id"] == "78704")

    # Dissolved area MUST be half of duplicated undissolved area (zero double-counting)
    assert z78704["overlay_acres"] > 0
    assert abs(z78704_raw["overlay_acres"] - 2.0 * z78704["overlay_acres"]) < 0.2
    assert z78704["rank_per_capita"] == 1
    assert z78719["acres_per_1000"] is None
    assert z78719["rank_per_capita"] is None

    # Auditor should emit ZERO overlap or small-denominator warnings on the clean dissolved output
    warn_codes = {w["code"] for w in audit_tool_output("compute_per_capita_overlay", {}, json.dumps(res_dissolved), layer_geojson=res_dissolved)}
    assert "undissolved_polygon_overlap" not in warn_codes
    assert "small_denominator_per_capita" not in warn_codes
