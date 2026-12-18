"""Tests for live_environment_tools and live_environment_us_tools using real captured payloads.

Pure parse/build functions run against the real fixtures in tests/fixtures/live_environment_tools/.
Public tools are exercised only on validation paths that return before any network call.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from humboldt_geoai import live_environment_tools as let
from humboldt_geoai import live_environment_us_tools as leus

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "live_environment_tools"
JSON_TYPES = {"string", "integer", "number", "boolean", "array", "object"}
EXPECTED_TOOLS = {
    "query_historical_weather",
    "query_nasa_power_climatology",
    "query_nws_alerts",
    "query_usgs_streamgauges",
    "query_tide_predictions",
    "query_marine_conditions",
    "query_space_weather_aurora",
}


def load(name: str) -> Any:
    with open(FIXTURES / name, encoding="utf-8") as handle:
        return json.load(handle)


def is_error(result: str, fragment: str = "") -> bool:
    payload = json.loads(result)
    return "error" in payload and fragment.lower() in payload["error"].lower()


# --- 1. Historical weather ---


def test_parse_historical_real_payload():
    payload = load("historical_weather_austin.json")
    info, err = let._validate_historical(
        30.2672,
        -97.7431,
        "2024-07-01",
        "2024-07-31",
        list(let.HISTORICAL_DEFAULT_VARIABLES),
    )
    assert err is None and info is not None
    parsed = let._parse_historical(payload, info)
    assert parsed["operation"] == "query_historical_weather"
    assert parsed["period"]["days"] == len(payload["daily"]["time"]) == 31
    assert "temperature_2m_max" in parsed["summary"]
    assert parsed["summary"]["temperature_2m_max"]["max"] is not None
    assert "sum" in parsed["summary"]["precipitation_sum"]


def test_historical_validation_no_network():
    assert is_error(let.query_historical_weather(95.0, -97.0, "2024-07-01", "2024-07-10"), "lat")
    assert is_error(let.query_historical_weather(30.0, -97.0, "2024-07-10", "2024-07-01"), "before")
    assert is_error(let.query_historical_weather(30.0, -97.0, "2000-01-01", "2024-07-01"), "maximum")
    assert is_error(let.query_historical_weather(30.0, -97.0, "2099-01-01", "2099-01-05"), "future")


# --- 2. NASA POWER climatology ---


def test_parse_nasa_power_real_payload_and_fill_value():
    payload = load("nasa_power_austin.json")
    info, err = let._validate_power(30.2672, -97.7431, list(let.POWER_DEFAULT_PARAMETERS), "RE")
    assert err is None and info is not None
    parsed = let._parse_power(payload, info)
    assert parsed["operation"] == "query_nasa_power_climatology"
    assert parsed["monthly"]["T2M"]["JAN"] is not None
    assert parsed["annual"]["ALLSKY_SFC_SW_DWN"] is not None

    # Exercise fill-value -999 -> None conversion on a real-payload copy
    copy_payload = json.loads(json.dumps(payload))
    copy_payload["properties"]["parameter"]["T2M"]["JAN"] = copy_payload["header"]["fill_value"]
    cleaned = let._parse_power(copy_payload, info)
    assert cleaned["monthly"]["T2M"]["JAN"] is None
    assert cleaned["null_value_count"] >= 1


def test_nasa_power_validation_no_network():
    assert is_error(let.query_nasa_power_climatology(-91.0, 0.0), "lat")
    assert is_error(let.query_nasa_power_climatology(30.0, -97.0, community="BAD"), "community")


# --- 3. NWS alerts ---


def test_build_alert_collection_real_payload_with_zones():
    alerts = load("nws_alerts_sample.json")
    raw_zones = load("nws_zones.json")
    zones = {
        url: (z["geometry"] if "geometry" in z else z)
        for url, z in raw_zones.items()
        if (z.get("geometry") or z)
    }
    selected = leus._select_alerts(alerts, 50)
    assert len(selected) > 0
    coll = leus._build_alert_collection(selected, zones, [], {"query": {"state": "US"}})
    assert coll["type"] == "FeatureCollection"
    props = coll["properties"]
    assert props["operation"] == "query_nws_alerts"
    assert props["alert_count"] == len(selected)
    assert props["feature_count"] + len(props["alerts_without_geometry"]) == len(selected)


def test_nws_alerts_validation_no_network():
    assert is_error(leus.query_nws_alerts(lat=30.0), "together")
    assert is_error(leus.query_nws_alerts(state="ZZ"), "state")
    assert is_error(leus.query_nws_alerts(severity="Critical"), "severity")


# --- 4. USGS streamgauges ---


def test_build_usgs_collection_real_payload_and_sentinel():
    payload = load("usgs_iv_austin.json")
    info, err = leus._validate_usgs([-98.0, 30.0, -97.0, 31.0], "00060")
    assert err is None and info is not None
    coll = leus._build_usgs_collection(payload, info, 50)
    assert coll["type"] == "FeatureCollection"
    assert coll["properties"]["operation"] == "query_usgs_streamgauges"
    assert len(coll["features"]) > 0
    first = coll["features"][0]
    assert first["geometry"]["type"] == "Point"
    assert "site_number" in first["properties"]
    assert leus._clean_usgs_value("-999999", -999999) is None


def test_usgs_streamgauges_validation_no_network():
    assert is_error(leus.query_usgs_streamgauges([-110.0, 25.0, -95.0, 35.0]), "25")
    assert is_error(leus.query_usgs_streamgauges([-98.0, 30.0, -97.0, 31.0], parameter_code="abc"), "5-digit")


# --- 5. NOAA CO-OPS tides ---


def test_tide_nearest_station_and_predictions_real_payload():
    stations = load("tide_stations_trimmed.json")["stations"]
    station, dist_km = leus._nearest_tide_station(stations, 37.806, -122.465)
    assert station is not None and dist_km is not None
    assert dist_km < 50.0

    preds = load("tide_predictions_9414290.json")
    parsed = leus._parse_tide_predictions(preds, station, dist_km, "20261208")
    assert parsed["operation"] == "query_tide_predictions"
    assert parsed["event_count"] == len(preds["predictions"])
    assert parsed["events"][0]["type"] in ("high", "low")


def test_tide_validation_no_network():
    assert is_error(leus.query_tide_predictions(99.0, 0.0), "lat")
    assert is_error(leus.query_tide_predictions(37.8, -122.4, days="bad"), "integer")


# --- 6. Open-Meteo marine ---


def test_parse_marine_pacific_and_land_error():
    pacific = load("marine_pacific.json")
    parsed = let._parse_marine(pacific, 37.5, -123.0)
    assert parsed["operation"] == "query_marine_conditions"
    assert parsed["hours_covered"] == len(pacific["hourly"]["time"])
    assert len(parsed["daily"]) >= 1
    assert parsed["current"]["values"]["wave_height"] is not None

    land = load("marine_land.json")
    with pytest.raises(let.LiveServiceError, match="land"):
        let._parse_marine(land, 39.0, -98.0)


def test_marine_validation_no_network():
    assert is_error(let.query_marine_conditions(91.0, 0.0), "lat")


# --- 7. NOAA SWPC space weather & aurora ---


def test_build_space_weather_real_payloads():
    kp = load("swpc_kp.json")
    forecast = load("swpc_kp_forecast.json")
    ovation = load("swpc_ovation_window.json")
    parsed = let._build_space_weather(kp, forecast, ovation, (64.0, 5.0))
    assert parsed["operation"] == "query_space_weather_aurora"
    assert parsed["kp"]["latest_observed"]["kp"] is not None
    assert parsed["aurora"]["global"]["cell_count"] == len(ovation["coordinates"])
    assert parsed["aurora"]["point"]["nearest_cell"]["distance_km"] < 500.0


def test_space_weather_validation_no_network():
    assert is_error(let.query_space_weather_aurora(lat=64.0), "together")


# --- Registry / schemas ---


class RecordingRegistry:
    def __init__(self) -> None:
        self.tools: Dict[str, Dict[str, Any]] = {}

    def register_tool(self, *, name: str, description: str, parameters: Dict[str, Any], handler: Any) -> None:
        self.tools[name] = {"description": description, "parameters": parameters, "handler": handler}


def test_register_tools_registers_all_seven_with_valid_schema():
    registry = RecordingRegistry()
    let.register_tools(registry)
    assert set(registry.tools) == EXPECTED_TOOLS
    for name, tool in registry.tools.items():
        schema = tool["parameters"]
        assert schema["type"] == "object" and tool["description"] and callable(tool["handler"])
        assert set(schema.get("required", [])) <= set(schema["properties"]), name
        for prop_name, prop in schema["properties"].items():
            assert prop["type"] in JSON_TYPES, (name, prop_name)
            assert prop["description"], (name, prop_name)
        json.dumps(schema)
