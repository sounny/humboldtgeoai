import sys
import types

import pytest
from humboldt_geoai import geocode
from humboldt_geoai.geocode import get_coordinates, reverse_geocode_coordinates, parse_locations


@pytest.fixture(autouse=True)
def no_throttle(mocker):
    """Skip the real 1 request/second sleep so tests stay fast and offline."""
    mocker.patch("humboldt_geoai.geocode._throttle_nominatim")
    yield


def _install_fake_geopy(mocker, nominatim_cls):
    fake_module = types.ModuleType("geopy.geocoders")
    fake_module.Nominatim = nominatim_cls
    mocker.patch.dict(sys.modules, {"geopy": types.ModuleType("geopy"), "geopy.geocoders": fake_module})


def _hide_geopy(mocker):
    mocker.patch.dict(sys.modules, {"geopy": None, "geopy.geocoders": None})


class _FakeNominatim:
    def __init__(self, **kwargs):
        pass


class _FailingNominatim(_FakeNominatim):
    def geocode(self, *args, **kwargs):
        raise TimeoutError("Mocked timeout")

    def reverse(self, *args, **kwargs):
        raise TimeoutError("Mocked timeout")


class _Location:
    def __init__(self, address, lat, lon):
        self.address, self.latitude, self.longitude = address, lat, lon


class _FirstHitNominatim(_FakeNominatim):
    def geocode(self, query, **kwargs):
        return _Location("First Place", 40.0, -70.0)


def _forbid_network(mocker):
    _install_fake_geopy(mocker, _FailingNominatim)
    mocker.patch("humboldt_geoai.geocode.requests.get", side_effect=AssertionError("No network calls allowed"))


def test_get_coordinates_timeout_or_error(mocker):
    _install_fake_geopy(mocker, _FailingNominatim)
    assert get_coordinates("Some location") == (None, None, None)


def test_get_coordinates_rest_fallback_error(mocker):
    _hide_geopy(mocker)
    mocker.patch("humboldt_geoai.geocode.requests.get", side_effect=TimeoutError("Mocked timeout"))
    assert get_coordinates("Some location") == (None, None, None)


def test_reverse_geocode_timeout_or_error(mocker):
    _install_fake_geopy(mocker, _FailingNominatim)
    result = reverse_geocode_coordinates("40.0, -70.0")
    assert "| 40.0 | -70.0 | Not found |" in result

def test_reverse_geocode_invalid_inputs():
    result = reverse_geocode_coordinates("abc, def; 100, 200")
    assert "_Skipped invalid inputs:_" in result
    assert "abc, def" in result
    assert "100, 200" in result

def test_parse_locations_mixed_delimiters_and_tabs_not_newline_only(mocker):
    _forbid_network(mocker)
    assert parse_locations('Paris; London\nBerlin') == ['Paris', 'London', 'Berlin']
    assert parse_locations('  Tokyo  ;  ') == ['Tokyo']
    assert parse_locations('Lyon\tMarseille') == ['Lyon\tMarseille']
    assert parse_locations('   ') == []

def test_reverse_geocode_out_of_range_skipped_notes(mocker):
    _forbid_network(mocker)
    result = reverse_geocode_coordinates("91,0")
    assert "| Latitude | Longitude | Address |" in result
    assert "91,0" in result
    assert "_Skipped" in result or "Skipped" in result

def test_get_coordinates_first_result_on_multiple_candidates_geopy(mocker):
    _install_fake_geopy(mocker, _FirstHitNominatim)
    addr, lat, lon = geocode.get_coordinates("Mockville")
    assert (addr, lat, lon) == ("First Place", 40.0, -70.0)


def test_get_coordinates_first_result_on_multiple_candidates_rest(mocker):
    _hide_geopy(mocker)
    response = mocker.Mock()
    response.json.return_value = [
        {"place_id": 1, "lat": "40.0", "lon": "-70.0", "display_name": "First Place"},
        {"place_id": 2, "lat": "41.0", "lon": "-71.0", "display_name": "Second Place"},
    ]
    mocker.patch("humboldt_geoai.geocode.requests.get", return_value=response)
    addr, lat, lon = geocode.get_coordinates("Mockville")
    assert (addr, lat, lon) == ("First Place", 40.0, -70.0)


def test_parse_locations_bad_kwarg(mocker):
    from humboldt_geoai import geocode
    with pytest.raises(TypeError):
        geocode.parse_locations("Test", bad_kwarg=True)


def test_main_bad_kwarg(mocker):
    from humboldt_geoai import geocode
    mocker.patch("builtins.input", side_effect=["exit"])
    with pytest.raises(TypeError):
        geocode.main(bad_kwarg=True)


def test_get_coordinates_frozenset(mocker):
    from humboldt_geoai import geocode
    # Mock network calls to geocode API to avoid actual HTTP requests
    mock_resp = mocker.Mock()
    mock_resp.status = 200
    mock_resp.data = b'[]'
    mock_resp.getheaders.return_value = {}
    mocker.patch('urllib3.connectionpool.HTTPConnectionPool.urlopen', return_value=mock_resp)

    res = geocode.get_coordinates("Mockville", bounding_box=frozenset({"1", "2", "3", "4"}))
    assert res == (None, None, None)
