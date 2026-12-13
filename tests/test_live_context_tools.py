"""Tests for live_context_tools using real payloads captured live from each service.

Pure parse/build functions run on the captured fixtures in tests/fixtures/live_context_tools/.
Public tools are exercised only on validation paths that return before any network call.
"""

from __future__ import annotations

import json
import inspect
from pathlib import Path
from typing import Any, Dict, List

import pytest

from humboldt_geoai import live_context_tools as lct
from humboldt_geoai.validation import haversine_km

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "live_context_tools"
CLAMP_PROBE = 10**6
PUMA_BBOX = [-120.0, 30.0, -100.0, 45.0]
SAMPLE_LIMIT = 3
JSON_TYPES = {"string", "integer", "number", "boolean", "array", "object"}
EXPECTED_TOOLS = {
    "query_gbif_occurrences",
    "query_wikipedia_nearby",
    "query_live_aircraft",
    "query_world_bank_indicator",
    "query_us_census_geography",
}


def load(name: str) -> Any:
    with open(FIXTURES / name, encoding="utf-8") as handle:
        return json.load(handle)


def is_error(result: str, fragment: str = "") -> bool:
    payload = json.loads(result)
    return set(payload) == {"error"} and fragment.lower() in payload["error"].lower()


# --- GBIF ---


def test_gbif_polygon_is_closed_counter_clockwise():
    wkt = lct._gbif_polygon_wkt(PUMA_BBOX)
    assert wkt.startswith("POLYGON((") and wkt.endswith("))")
    ring = [tuple(float(v) for v in pair.split()) for pair in wkt[len("POLYGON((") : -2].split(", ")]
    assert ring[0] == ring[-1]
    area2 = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(ring, ring[1:]))
    assert area2 > 0  # positive shoelace sum means counter-clockwise


def test_parse_gbif_match_real_payload():
    payload = load("gbif_match_puma.json")
    match = lct._parse_gbif_match(payload)
    assert match["taxon_key"] == payload["usageKey"]
    assert match["canonical_name"] == payload["canonicalName"]
    assert match["match_type"] in lct.GBIF_ACCEPTED_MATCH_TYPES


def test_parse_gbif_match_rejects_unmatched_name():
    with pytest.raises(lct.LiveContextError, match="could not match"):
        lct._parse_gbif_match(load("gbif_match_none.json"))


def test_build_gbif_params_contains_required_filters():
    params = lct._build_gbif_params(2435099, PUMA_BBOX, "2020,2022", SAMPLE_LIMIT)
    assert params["hasCoordinate"] == "true"
    assert params["hasGeospatialIssue"] == "false"
    assert params["taxonKey"] == 2435099
    assert params["year"] == "2020,2022"
    assert params["limit"] == SAMPLE_LIMIT
    assert params["geometry"].startswith("POLYGON((")


def test_build_gbif_collection_from_real_occurrences():
    payload = load("gbif_occurrences_puma.json")
    match = lct._parse_gbif_match(load("gbif_match_puma.json"))
    params = lct._build_gbif_params(match["taxon_key"], PUMA_BBOX, "2020,2022", len(payload["results"]))
    collection = lct._build_gbif_collection(payload, match, params)
    props = collection["properties"]
    assert collection["type"] == "FeatureCollection"
    assert props["operation"] == "query_gbif_occurrences"
    assert props["total_matching_records"] == payload["count"]
    assert props["returned_count"] == len(collection["features"]) == len(payload["results"])
    assert props["truncated"] is (payload["count"] > len(payload["results"]))
    first, raw = collection["features"][0], payload["results"][0]
    assert first["geometry"]["coordinates"] == [raw["decimalLongitude"], raw["decimalLatitude"]]
    assert first["properties"]["gbif_id"] == raw["gbifID"]
    assert first["properties"]["species"] == raw["species"]
    assert first["properties"]["basis_of_record"] == raw["basisOfRecord"]
    assert first["properties"]["occurrence_url"].endswith(raw["gbifID"])
    min_lon, min_lat, max_lon, max_lat = PUMA_BBOX
    for feature in collection["features"]:
        lon, lat = feature["geometry"]["coordinates"]
        assert min_lon <= lon <= max_lon and min_lat <= lat <= max_lat


def test_build_gbif_collection_rejects_bad_payload():
    with pytest.raises(lct.LiveContextError):
        lct._build_gbif_collection({"count": 0}, None, {})


def test_gbif_page_limit_is_clamped():
    assert lct._clamp_int(CLAMP_PROBE, 1, lct.GBIF_MAX_PAGE, lct.GBIF_DEFAULT_LIMIT) == lct.GBIF_MAX_PAGE
    assert lct._clamp_int("not a number", 1, lct.GBIF_MAX_PAGE, lct.GBIF_DEFAULT_LIMIT) == lct.GBIF_DEFAULT_LIMIT


@pytest.mark.parametrize(
    "kwargs, fragment",
    [
        ({}, "at least one"),
        ({"scientific_name": "Puma concolor", "year": "20x0"}, "year"),
        ({"scientific_name": "Puma concolor", "bbox": [1, 2, 3]}, "bbox"),
        ({"bbox": [10, 10, 5, 20]}, "min_lon"),
        ({"taxon_key": -5}, "taxon_key"),
        ({"taxon_key": "abc"}, "taxon_key"),
    ],
)
def test_gbif_validation_errors_make_no_network_call(kwargs, fragment):
    assert is_error(lct.query_gbif_occurrences(**kwargs), fragment)


# --- Wikipedia ---


def test_parse_geosearch_real_payload():
    payload = load("wiki_geosearch_strasbourg.json")
    features = lct._parse_geosearch(payload, "en")
    hits = payload["query"]["geosearch"]
    assert len(features) == len(hits)
    for feature, hit in zip(features, hits):
        assert feature["geometry"]["coordinates"] == [hit["lon"], hit["lat"]]
        assert feature["properties"]["pageid"] == hit["pageid"]
        assert feature["properties"]["distance_m"] == hit["dist"]
        assert feature["properties"]["url"] == f"https://en.wikipedia.org/?curid={hit['pageid']}"
    distances = [f["properties"]["distance_m"] for f in features]
    assert distances == sorted(distances)


def test_parse_extracts_covers_geosearch_pages():
    hits = load("wiki_geosearch_strasbourg.json")["query"]["geosearch"]
    extracts = lct._parse_extracts(load("wiki_extracts_strasbourg.json"))
    assert {h["pageid"] for h in hits} <= set(extracts)
    texts = [t for t in extracts.values() if t]
    assert texts


def test_mediawiki_error_payload_raises():
    with pytest.raises(lct.LiveContextError, match="gsradius"):
        lct._parse_geosearch(load("wiki_error_radius.json"), "en")


def test_geosearch_and_extract_params():
    params = lct._build_geosearch_params(48.5846, 7.7507, lct.WIKI_MAX_RADIUS_M, lct.WIKI_MAX_LIMIT)
    assert params["gscoord"] == "48.5846|7.7507"
    assert params["gsradius"] == lct.WIKI_MAX_RADIUS_M and params["gslimit"] == lct.WIKI_MAX_LIMIT
    batch = list(range(lct.WIKI_EXTRACT_BATCH))
    extract_params = lct._build_extract_params(batch)
    assert extract_params["pageids"].count("|") == lct.WIKI_EXTRACT_BATCH - 1
    assert extract_params["exlimit"] == lct.WIKI_EXTRACT_BATCH


def test_wikipedia_radius_and_limit_clamping():
    radius = lct._clamp_int(CLAMP_PROBE, lct.WIKI_MIN_RADIUS_M, lct.WIKI_MAX_RADIUS_M, lct.WIKI_DEFAULT_RADIUS_M)
    assert radius == lct.WIKI_MAX_RADIUS_M
    assert lct._clamp_int(0, lct.WIKI_MIN_RADIUS_M, lct.WIKI_MAX_RADIUS_M, lct.WIKI_DEFAULT_RADIUS_M) == (
        lct.WIKI_MIN_RADIUS_M
    )
    assert lct._clamp_int(CLAMP_PROBE, 1, lct.WIKI_MAX_LIMIT, lct.WIKI_DEFAULT_LIMIT) == lct.WIKI_MAX_LIMIT


@pytest.mark.parametrize("code", ["en", "fr", "zh-yue", "ast"])
def test_wikipedia_language_pattern_accepts(code):
    assert lct.WIKI_LANGUAGE_PATTERN.match(code)


@pytest.mark.parametrize("code", ["", "e", "en/evil", "en.evil.com", "EN1", "en_us", "english-", "a b"])
def test_wikipedia_language_pattern_rejects(code):
    assert not lct.WIKI_LANGUAGE_PATTERN.match(code)


def test_wikipedia_validation_errors_make_no_network_call():
    assert is_error(lct.query_wikipedia_nearby(95.0, 7.0), "lat/lon")
    assert is_error(lct.query_wikipedia_nearby("x", 7.0), "lat/lon")
    assert is_error(lct.query_wikipedia_nearby(48.0, float("nan")), "lat/lon")
    assert is_error(lct.query_wikipedia_nearby(48.0, 7.0, language="en/evil"), "language")


# --- Aircraft ---


def test_parse_opensky_real_states():
    payload = load("opensky_states.json")
    response_time, features = lct._parse_opensky(payload)
    assert response_time == float(payload["time"])
    positioned = [s for s in payload["states"] if s[5] is not None and s[6] is not None]
    assert len(features) == len(positioned)
    first, raw = features[0], positioned[0]
    assert first["geometry"]["coordinates"] == [raw[5], raw[6]]
    assert first["properties"]["icao24"] == raw[0]
    assert first["properties"]["callsign"] == (raw[1].strip() or None)
    assert first["properties"]["origin_country"] == raw[2]
    assert first["properties"]["altitude_baro_m"] == raw[7]
    assert first["properties"]["heading_deg"] == raw[10]
    assert first["properties"]["on_ground"] is bool(raw[8])
    assert sum(1 for f in features if f["properties"]["on_ground"]) == sum(1 for s in positioned if s[8])


def test_parse_opensky_rejects_unexpected_payload():
    with pytest.raises(lct.LiveContextError):
        lct._parse_opensky({"message": "rate limited"})


def test_parse_adsb_real_records_convert_units():
    payload = load("adsb_lol_point.json")
    now_s, features = lct._parse_adsb(payload)
    assert now_s == payload["now"] / 1000.0
    positioned = [a for a in payload["ac"] if "lat" in a and "lon" in a]
    assert len(features) == len(positioned)
    for feature, raw in zip(features, positioned):
        props = feature["properties"]
        assert props["icao24"] == raw["hex"]
        assert props["callsign"] == (raw.get("flight", "").strip() or None)
        assert props["registration"] == raw.get("r")
        assert props["on_ground"] is (raw.get("alt_baro") == "ground")
        if isinstance(raw.get("alt_baro"), (int, float)):
            assert props["altitude_baro_m"] == round(raw["alt_baro"] * lct.FEET_TO_METERS, 1)
        else:
            assert props["altitude_baro_m"] is None
        if "gs" in raw:
            assert props["ground_speed_knots"] == raw["gs"]
            assert props["ground_speed_ms"] == round(raw["gs"] * lct.KNOTS_TO_MS, 1)
    assert any(f["properties"]["on_ground"] for f in features)


def test_parse_adsb_rejects_unexpected_payload():
    with pytest.raises(lct.LiveContextError):
        lct._parse_adsb({"msg": "error"})


def test_adsb_epoch_milliseconds_and_seconds_both_handled():
    payload = load("adsb_lol_point.json")
    as_seconds = dict(payload, now=payload["now"] / 1000.0)
    assert lct._parse_adsb(as_seconds)[0] == lct._parse_adsb(payload)[0]


def test_bbox_to_circle_covers_all_corners():
    bbox = [7.0, 47.0, 9.0, 49.0]
    lat, lon, radius_nm = lct._bbox_to_circle(bbox)
    assert (lat, lon) == (48.0, 8.0)
    assert isinstance(radius_nm, int) and radius_nm >= 1
    for corner_lat, corner_lon in [(47.0, 7.0), (47.0, 9.0), (49.0, 7.0), (49.0, 9.0)]:
        assert haversine_km(lat, lon, corner_lat, corner_lon) <= radius_nm * lct.KM_PER_NAUTICAL_MILE


def _opensky_result() -> Dict[str, Any]:
    response_time, features = lct._parse_opensky(load("opensky_states.json"))
    return {"name": "OpenSky", "license": "test", "time": response_time, "features": features, "coverage_complete": True}


def test_build_aircraft_collection_filters_to_bbox_and_limits():
    result = _opensky_result()
    everything = [-180.0, -90.0, 180.0, 90.0]
    full = lct._build_aircraft_collection(result, everything, len(result["features"]))
    assert full["properties"]["returned_count"] == len(result["features"])
    assert full["properties"]["truncated"] is False
    assert full["properties"]["response_time_utc"] == lct._utc_iso(result["time"])
    capped = lct._build_aircraft_collection(result, everything, SAMPLE_LIMIT)
    assert capped["properties"]["returned_count"] == SAMPLE_LIMIT
    assert capped["properties"]["aircraft_in_bbox"] == len(result["features"])
    assert capped["properties"]["truncated"] is True
    lon, lat = result["features"][0]["geometry"]["coordinates"]
    tight = [lon - 1e-6, lat - 1e-6, lon + 1e-6, lat + 1e-6]
    narrow = lct._build_aircraft_collection(result, tight, len(result["features"]))
    assert narrow["features"] and narrow["features"][0] == result["features"][0]
    assert narrow["properties"]["aircraft_in_bbox"] < len(result["features"])
    empty = lct._build_aircraft_collection(result, [-10.0, -10.0, -9.0, -9.0], SAMPLE_LIMIT)
    assert empty["features"] == [] and empty["properties"]["returned_count"] == 0


def test_utc_iso_handles_age_and_bad_values():
    assert lct._utc_iso(0) == "1970-01-01T00:00:00+00:00"
    assert lct._utc_iso(SAMPLE_LIMIT, 1) == "1970-01-01T00:00:02+00:00"
    assert lct._utc_iso(None) is None
    assert lct._utc_iso(SAMPLE_LIMIT, None) is None


@pytest.mark.parametrize(
    "kwargs, fragment",
    [
        ({"bbox": [1, 2, 3]}, "bbox"),
        ({"bbox": "7,47,9,49"}, "bbox"),
        ({"bbox": [9, 47, 7, 49]}, "min_lon"),
        ({"bbox": [7, 47, 9, 95]}, "out of WGS84"),
        ({"bbox": [7, 47, 9, 49], "source": "flightradar"}, "source"),
    ],
)
def test_aircraft_validation_errors_make_no_network_call(kwargs, fragment):
    assert is_error(lct.query_live_aircraft(**kwargs), fragment)


# --- World Bank ---


def test_world_bank_error_payload_raises():
    with pytest.raises(lct.LiveContextError, match="not valid"):
        lct._wb_unwrap(load("wb_error_indicator.json"))


def test_parse_wb_countries_flags_aggregates():
    table = lct._parse_wb_countries(load("wb_countries.json"))
    assert table["USA"]["is_aggregate"] is False and table["FRA"]["is_aggregate"] is False
    for code in ("WLD", "ARB", "AFE"):
        assert table[code]["is_aggregate"] is True
    assert table["USA"]["region"] and table["USA"]["income_level"]


def test_build_wb_rows_from_real_data_flags_aggregates_and_keeps_nulls():
    payload = load("wb_indicator_data.json")
    countries = lct._parse_wb_countries(load("wb_countries.json"))
    _meta, records = lct._wb_unwrap(payload)
    rows = [lct._build_wb_row(r, countries) for r in records]
    assert len(rows) == len(records)
    by_code = {row["iso3"] for row in rows if not row["is_aggregate"]}
    assert by_code == {"USA", "FRA"}
    assert {row["iso3"] for row in rows if row["is_aggregate"]} == {"WLD", "ARB", "AFE"}
    assert [r["value"] for r in rows] == [r["value"] for r in records]
    assert any(row["value"] is None for row in rows) == any(r["value"] is None for r in records)
    assert all(row["date"] and row["country"] for row in rows)


def test_wb_row_with_empty_iso3_is_flagged_aggregate():
    # Variant of a real record with the ISO3 code blanked, exercising the documented empty-code rule.
    _meta, records = lct._wb_unwrap(load("wb_indicator_data.json"))
    blank = dict(records[0], countryiso3code="")
    row = lct._build_wb_row(blank, {})
    assert row["iso3"] == "" and row["is_aggregate"] is True


def test_parse_wb_indicator_meta_real_payload():
    meta = lct._parse_wb_indicator_meta(load("wb_indicator_meta.json"))
    assert meta["id"] == "SP.POP.TOTL"
    assert meta["name"] and meta["source_note"] and meta["source"]


def test_build_wb_table_summarises_rows():
    payload = load("wb_indicator_data.json")
    countries = lct._parse_wb_countries(load("wb_countries.json"))
    paging, records = lct._wb_unwrap(payload)
    rows = [lct._build_wb_row(r, countries) for r in records]
    meta = lct._parse_wb_indicator_meta(load("wb_indicator_meta.json"))
    table = lct._build_wb_table("SP.POP.TOTL", meta, rows, paging, {"indicator": "SP.POP.TOTL"})
    assert table["operation"] == "query_world_bank_indicator"
    assert table["row_count"] == len(rows) == len(table["rows"])
    assert table["total_rows_available"] == paging["total"]
    assert table["aggregate_row_count"] == sum(1 for r in rows if r["is_aggregate"])
    assert table["null_value_count"] == sum(1 for r in rows if r["value"] is None)
    assert "attribute_join" in table["join_hint"] and "shapeGroup" in table["join_hint"]
    assert table["truncated"] is False


@pytest.mark.parametrize("indicator", ["SP.POP.TOTL", "NY.GDP.PCAP.CD", "SE_PRM_ENRR"])
def test_wb_indicator_pattern_accepts(indicator):
    assert lct._validate_wb_inputs(indicator, "all", None, None) is None


@pytest.mark.parametrize(
    "args, fragment",
    [
        (("SP.POP;DROP", "all", None, None), "indicator"),
        (("", "all", None, None), "indicator"),
        (("SP.POP.TOTL", "USA,CAN", None, None), "countries"),
        (("SP.POP.TOTL", "../all", None, None), "countries"),
        (("SP.POP.TOTL", "all", "22", None), "year"),
        (("SP.POP.TOTL", "all", None, 0), "mrv"),
        (("SP.POP.TOTL", "all", "2020", 1), "either"),
    ],
)
def test_wb_validation_rejects_bad_inputs(args, fragment):
    assert fragment in lct._validate_wb_inputs(*args).lower()


def test_wb_validation_accepts_code_lists_and_ranges():
    assert lct._validate_wb_inputs("SP.POP.TOTL", "usa;CAN;mx", "2015:2020", None) is None
    assert lct._validate_wb_inputs("SP.POP.TOTL", "ALL", None, 1) is None


def test_wb_public_validation_error_makes_no_network_call():
    assert is_error(lct.query_world_bank_indicator("bad indicator!"), "indicator")


# --- US Census ---


def _census_layer(geographies: Dict[str, List[Dict[str, Any]]], suffix: str) -> Dict[str, Any]:
    return next(items[0] for name, items in geographies.items() if name.endswith(suffix))


def test_parse_census_real_payload_levels_nest():
    payload = load("census_austin.json")
    geographies = payload["result"]["geographies"]
    collection = lct._parse_census_geographies(payload, 30.2672, -97.7431)
    feature = collection["features"][0]
    props = feature["properties"]
    assert feature["geometry"] == {"type": "Point", "coordinates": [-97.7431, 30.2672]}
    state, county = _census_layer(geographies, "States"), _census_layer(geographies, "Counties")
    tract, block = _census_layer(geographies, "Census Tracts"), _census_layer(geographies, "Census Blocks")
    assert props["state_fips"] == state["STATE"] and props["state_name"] == state["NAME"]
    assert props["county_geoid"] == county["GEOID"] and props["county_geoid"].startswith(props["state_fips"])
    assert props["tract_geoid"] == tract["GEOID"] and props["tract_geoid"].startswith(props["county_geoid"])
    assert props["block_group_geoid"] == tract["GEOID"] + block["BLKGRP"]
    assert props["block_geoid"] == block["GEOID"] and props["block_geoid"].startswith(props["block_group_geoid"])
    assert props["levels"]["county"]["area_land_sqm"] == county["AREALAND"]
    assert props["levels"]["county"]["area_water_sqm"] == county["AREAWATER"]
    assert collection["properties"]["benchmark"] == payload["result"]["input"]["benchmark"]["benchmarkName"]


def test_parse_census_outside_us_raises_clear_error():
    with pytest.raises(lct.LiveContextError, match="outside US coverage"):
        lct._parse_census_geographies(load("census_strasbourg.json"), 48.5846, 7.7507)


def test_parse_census_rejects_unexpected_payload():
    with pytest.raises(lct.LiveContextError):
        lct._parse_census_geographies({"errors": ["bad"]}, 30.0, -97.0)


def test_census_validation_errors_make_no_network_call():
    assert is_error(lct.query_us_census_geography(95.0, -97.0), "lat/lon")
    assert is_error(lct.query_us_census_geography(30.0, "west"), "lat/lon")
    assert is_error(lct.query_us_census_geography(30.0, -97.0, benchmark="x&y=1"), "benchmark")
    assert is_error(lct.query_us_census_geography(30.0, -97.0, vintage="../"), "vintage")


# --- Registry / schemas ---


class RecordingRegistry:
    """Minimal stand-in with the same keyword-only register_tool signature as tool_registry.ToolRegistry."""

    def __init__(self) -> None:
        self.tools: Dict[str, Dict[str, Any]] = {}

    def register_tool(self, *, name: str, description: str, parameters: Dict[str, Any], handler: Any) -> None:
        self.tools[name] = {"description": description, "parameters": parameters, "handler": handler}


def test_register_tools_registers_every_tool_with_valid_schema():
    registry = RecordingRegistry()
    lct.register_tools(registry)
    assert set(registry.tools) == EXPECTED_TOOLS
    assert set(lct.__all__) >= EXPECTED_TOOLS | {"register_tools"}
    for name, tool in registry.tools.items():
        schema = tool["parameters"]
        assert schema["type"] == "object" and tool["description"] and callable(tool["handler"])
        assert isinstance(schema["required"], list)
        assert set(schema["required"]) <= set(schema["properties"]), name
        for prop_name, prop in schema["properties"].items():
            assert prop["type"] in JSON_TYPES, (name, prop_name)
            assert prop["description"], (name, prop_name)
        json.dumps(schema)


def test_schema_properties_match_function_signatures():
    registry = RecordingRegistry()
    lct.register_tools(registry)
    for name, tool in registry.tools.items():
        accepted = set(inspect.signature(getattr(lct, name)).parameters)
        assert set(tool["parameters"]["properties"]) <= accepted, name


def test_handlers_report_missing_and_invalid_arguments():
    registry = RecordingRegistry()
    lct.register_tools(registry)
    handlers = {name: tool["handler"] for name, tool in registry.tools.items()}
    assert is_error(handlers["query_us_census_geography"]({"lat": 30.0}), "lon")
    assert is_error(handlers["query_wikipedia_nearby"]({"lat": "north", "lon": 7.0}), "invalid argument")
    assert is_error(handlers["query_live_aircraft"]({}), "bbox")
    assert is_error(handlers["query_world_bank_indicator"]({"indicator": "bad indicator!"}), "indicator")
    assert is_error(handlers["query_gbif_occurrences"]({"taxon_key": "abc"}), "invalid argument")
    assert is_error(handlers["query_gbif_occurrences"]({"year": "2020"}), "at least one")
    assert is_error(handlers["query_us_census_geography"]({"lat": 95, "lon": 0}), "lat/lon")
