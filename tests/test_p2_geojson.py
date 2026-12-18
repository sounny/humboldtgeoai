"""GeoJSON robustness: GeometryCollection, MultiPoint and null geometry handling."""

from __future__ import annotations

import json
import re

import pytest

from humboldt_geoai.file_loaders import load_geojson
from humboldt_geoai.vector_tools import buffer_geometry, filter_features

POINT_A = {"type": "Point", "coordinates": [1.0, 2.0]}
POINT_B = {"type": "Point", "coordinates": [3.0, 4.0]}


def _rows(table: str) -> list[tuple[float, float]]:
    out = []
    for line in table.splitlines():
        match = re.match(r"^\|\s*(-?\d+(?:\.\d+)?)\s*\|\s*(-?\d+(?:\.\d+)?)\s*\|$", line)
        if match:
            out.append((float(match.group(1)), float(match.group(2))))
    return out


def _nested_collection(depth: int) -> dict:
    geom: dict = POINT_A
    for _ in range(depth):
        geom = {"type": "GeometryCollection", "geometries": [geom, POINT_B]}
    return geom


@pytest.mark.parametrize(
    "geojson, expected",
    [
        (
            {"type": "GeometryCollection", "geometries": [POINT_A, POINT_B]},
            [(2.0, 1.0), (4.0, 3.0)],
        ),
        (
            {
                "type": "GeometryCollection",
                "geometries": [
                    POINT_A,
                    {"type": "GeometryCollection", "geometries": [POINT_B]},
                ],
            },
            [(2.0, 1.0), (4.0, 3.0)],
        ),
        (
            {"type": "Feature", "properties": {}, "geometry": {"type": "GeometryCollection", "geometries": [POINT_A]}},
            [(2.0, 1.0)],
        ),
        (
            {"type": "MultiPoint", "coordinates": [[1, 2], [3, 4], [5, 6]]},
            [(2.0, 1.0), (4.0, 3.0), (6.0, 5.0)],
        ),
        (
            {
                "type": "FeatureCollection",
                "features": [
                    {"type": "Feature", "properties": {}, "geometry": {"type": "MultiPoint", "coordinates": [[1, 2], [3, 4]]}}
                ],
            },
            [(2.0, 1.0), (4.0, 3.0)],
        ),
    ],
)
def test_load_geojson_extracts_collection_and_multipoint_rows(geojson, expected):
    assert _rows(load_geojson(json.dumps(geojson))) == expected


def test_load_geojson_reports_null_geometry_count_and_keeps_valid_rows():
    fc = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"id": 1}, "geometry": None},
            {"type": "Feature", "properties": {"id": 2}, "geometry": POINT_A},
            {"type": "Feature", "properties": {"id": 3}},
        ],
    }
    result = load_geojson(json.dumps(fc))
    assert _rows(result) == [(2.0, 1.0)]
    assert "2 feature(s) with null geometry" in result


def test_load_geojson_counts_out_of_range_and_boolean_positions():
    fc = {
        "type": "GeometryCollection",
        "geometries": [
            POINT_A,
            {"type": "Point", "coordinates": [500, 2]},
            {"type": "Point", "coordinates": [True, False]},
        ],
    }
    result = load_geojson(json.dumps(fc))
    assert _rows(result) == [(2.0, 1.0)]
    assert "2 invalid position(s)" in result


def test_load_geojson_valid_input_has_no_skip_note():
    result = load_geojson(json.dumps(POINT_A))
    assert "Skipped" not in result


def test_load_geojson_deeply_nested_collection_does_not_crash():
    result = load_geojson(json.dumps(_nested_collection(300)))
    assert isinstance(result, str)
    assert result.startswith("Error parsing GeoJSON") or "| Latitude | Longitude |" in result


def test_buffer_geometry_accepts_geometry_collection():
    gc = {"type": "GeometryCollection", "geometries": [POINT_A, POINT_B]}
    out = json.loads(buffer_geometry(json.dumps(gc), 1000.0))
    assert "error" not in out
    assert len(out["features"]) == 1
    assert out["features"][0]["geometry"]["type"] == "MultiPolygon"


def test_buffer_geometry_skips_null_geometry_features():
    fc = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"id": 1}, "geometry": None},
            {"type": "Feature", "properties": {"id": 2}, "geometry": POINT_A},
        ],
    }
    out = json.loads(buffer_geometry(json.dumps(fc), 1000.0))
    assert "error" not in out
    assert [f["properties"]["id"] for f in out["features"]] == [2]


def test_filter_features_keeps_null_geometry_for_attribute_only_filters():
    fc = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"kind": "a"}, "geometry": None},
            {"type": "Feature", "properties": {"kind": "a"}, "geometry": POINT_A},
            {"type": "Feature", "properties": {"kind": "b"}, "geometry": POINT_B},
        ],
    }
    out = json.loads(filter_features(json.dumps(fc), field="kind", operator="eq", value="a"))
    assert len(out["features"]) == 2
    assert [f["geometry"] for f in out["features"]] == [None, POINT_A]
    assert out["properties"]["null_geometry_count"] == 1


def test_filter_features_spatial_filters_drop_null_geometry_and_report_it():
    fc = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {}, "geometry": None},
            {"type": "Feature", "properties": {}, "geometry": POINT_A},
        ],
    }
    out = json.loads(filter_features(json.dumps(fc), geometry_type="Point"))
    assert len(out["features"]) == 1
    assert out["features"][0]["geometry"] is not None
    assert out["properties"]["null_geometry_count"] == 1


def test_filter_features_attribute_filter_works_on_null_only_collection():
    fc = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"kind": "a"}, "geometry": None},
            {"type": "Feature", "properties": {"kind": "b"}, "geometry": None},
        ],
    }
    out = json.loads(filter_features(json.dumps(fc), field="kind", operator="eq", value="a"))
    assert "error" not in out
    assert [f["properties"]["kind"] for f in out["features"]] == ["a"]
    assert out["properties"]["null_geometry_count"] == 2


def test_filter_features_spatial_filter_on_null_only_collection_is_an_error():
    fc = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {}, "geometry": None}]}
    out = json.loads(filter_features(json.dumps(fc), geometry_type="Point"))
    assert "No valid geometries" in out["error"]
