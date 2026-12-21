"""Unit tests for the post-tool spatial sanity and methodology auditor."""

from __future__ import annotations

import json

from humboldt_geoai.agent_harness import HumboldtAgent
from humboldt_geoai.layer_store import LayerStore
from humboldt_geoai.spatial_auditor import attach_audit_warnings_to_output, audit_tool_output
from humboldt_geoai.tool_registry import create_registry


def test_auditor_flags_geographic_crs_area_and_buffer():
    warnings = audit_tool_output(
        "buffer_geometry",
        {"distance_meters": 500, "crs": "EPSG:4326"},
        json.dumps({"units": "degrees", "area_deg2": 0.01}),
    )
    codes = {w["code"] for w in warnings}
    assert "geographic_crs_area_or_buffer" in codes


def test_auditor_flags_undissolved_overlap_and_respects_dissolved_flag():
    sq_a = {"type": "Polygon", "coordinates": [[[-97.76, 30.25], [-97.74, 30.25], [-97.74, 30.27], [-97.76, 30.27], [-97.76, 30.25]]]}
    sq_b = {"type": "Polygon", "coordinates": [[[-97.75, 30.255], [-97.73, 30.255], [-97.73, 30.275], [-97.75, 30.275], [-97.75, 30.255]]]}
    fc = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {}, "geometry": sq_a}, {"type": "Feature", "properties": {}, "geometry": sq_b}]}
    raw_warnings = audit_tool_output("query_arcgis_featureserver", {}, json.dumps(fc), layer_geojson=fc)
    assert "undissolved_polygon_overlap" in {w["code"] for w in raw_warnings}

    fc_dissolved = {"type": "FeatureCollection", "properties": {"dissolved": True}, "features": fc["features"]}
    clean_warnings = audit_tool_output("compute_per_capita_overlay", {}, json.dumps(fc_dissolved), layer_geojson=fc_dissolved)
    assert "undissolved_polygon_overlap" not in {w["code"] for w in clean_warnings}


def test_auditor_flags_coded_integer_domains_and_respects_labels():
    fc_raw = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"park_access": 3}, "geometry": {"type": "Point", "coordinates": [-97.74, 30.27]}},
            {"type": "Feature", "properties": {"park_access": 4}, "geometry": {"type": "Point", "coordinates": [-97.75, 30.28]}},
        ],
    }
    w_raw = audit_tool_output("query_arcgis_featureserver", {}, json.dumps(fc_raw), layer_geojson=fc_raw)
    assert "coded_integer_domain" in {w["code"] for w in w_raw}

    fc_decoded = {
        "type": "FeatureCollection",
        "properties": {"coded_domains": {"park_access": {"3": "Open Access", "4": "Restricted Access"}}},
        "features": [
            {"type": "Feature", "properties": {"park_access": 3, "park_access_label": "Open Access"}, "geometry": {"type": "Point", "coordinates": [-97.74, 30.27]}},
            {"type": "Feature", "properties": {"park_access": 4, "park_access_label": "Restricted Access"}, "geometry": {"type": "Point", "coordinates": [-97.75, 30.28]}},
        ],
    }
    w_decoded = audit_tool_output("query_arcgis_featureserver", {}, json.dumps(fc_decoded), layer_geojson=fc_decoded)
    assert "coded_integer_domain" not in {w["code"] for w in w_decoded}


def test_auditor_flags_small_denominator_per_capita():
    fc = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"pop_2020": 42, "park_acres_per_1000": 950.0}, "geometry": {"type": "Point", "coordinates": [-97.74, 30.27]}},
        ],
    }
    w = audit_tool_output("compute_per_capita_overlay", {}, json.dumps(fc), layer_geojson=fc)
    assert "small_denominator_per_capita" in {item["code"] for item in w}

    fc_excluded = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"pop_2020": 42, "park_acres_per_1000": None}, "geometry": {"type": "Point", "coordinates": [-97.74, 30.27]}},
        ],
    }
    w2 = audit_tool_output("compute_per_capita_overlay", {}, json.dumps(fc_excluded), layer_geojson=fc_excluded)
    assert "small_denominator_per_capita" not in {item["code"] for item in w2}


def test_auditor_flags_invalid_bounds_and_uniform_zero_fields():
    features = [
        {"type": "Feature", "properties": {"park_acres": 0}, "geometry": {"type": "Point", "coordinates": [620000.0, 3350000.0]}}
        for _ in range(5)
    ]
    features.append({"type": "Feature", "properties": {"park_acres": 0}, "geometry": None})
    fc = {"type": "FeatureCollection", "features": features}
    codes = {w["code"] for w in audit_tool_output("load_geojson", {}, json.dumps(fc), layer_geojson=fc)}
    assert "invalid_geometry_or_bounds" in codes
    assert "uniform_null_or_zero_field" in codes


def test_attach_audit_warnings_and_agent_mission_integration(tmp_path):
    warnings = [{"code": "coded_integer_domain", "severity": "warning", "message": "check domain", "remediation": "use ?f=pjson"}]
    out_json = attach_audit_warnings_to_output(json.dumps({"ok": True}), warnings, 4000)
    assert json.loads(out_json)["_spatial_audit_warnings"][0]["code"] == "coded_integer_domain"

    out_txt = attach_audit_warnings_to_output("Plain output text", warnings, 4000)
    assert "[SPATIAL AUDIT WARNING:coded_integer_domain]" in out_txt

    class _FakeClient:
        def __init__(self):
            self.step = 0

        def create_completion(self, *, model, messages, tools):
            self.step += 1
            if self.step == 1:
                zones_fc = {
                    "type": "FeatureCollection",
                    "features": [
                        {
                            "type": "Feature",
                            "properties": {"ZCTA5": "78799", "POP100": 42, "AREALAND": 2_000_000},
                            "geometry": {"type": "Polygon", "coordinates": [[[-97.76, 30.25], [-97.74, 30.25], [-97.74, 30.27], [-97.76, 30.27], [-97.76, 30.25]]]},
                        }
                    ],
                }
                parks_fc = {
                    "type": "FeatureCollection",
                    "features": [
                        {
                            "type": "Feature",
                            "properties": {"park_name": "Pocket Park", "park_access": 3},
                            "geometry": {"type": "Polygon", "coordinates": [[[-97.755, 30.255], [-97.745, 30.255], [-97.745, 30.265], [-97.755, 30.265], [-97.755, 30.255]]]},
                        }
                    ],
                }
                args = {
                    "zones_geojson": json.dumps(zones_fc),
                    "overlay_geojson": json.dumps(parks_fc),
                    "min_pop": 10,
                }
                return {
                    "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "compute_per_capita_overlay", "arguments": json.dumps(args)}}]}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
                }
            return {
                "choices": [{"message": {"role": "assistant", "content": "Audited layer loaded."}}],
                "usage": {"prompt_tokens": 180, "completion_tokens": 20, "total_tokens": 200},
            }

    reg = create_registry()
    store = LayerStore(workspace_dir=str(tmp_path))
    agent = HumboldtAgent(registry=reg, client=_FakeClient(), model="gpt-4o-mini", layer_store=store)
    res = agent.run_mission("Load park GeoJSON and inspect access codes")
    assert res.telemetry["audit_warnings_count"] >= 1
    assert res.telemetry["total_tokens"] == 350
    assert res.telemetry["estimated_cost_usd"] is not None
    assert "## Spatial Audit Warnings" in res.report_markdown
