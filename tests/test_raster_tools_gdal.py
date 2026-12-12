"""Tests for the GDAL-backed raster reader in raster_tools (optional 'raster' extra)."""

from __future__ import annotations

import json

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio", reason="rasterio (geoaiagents[raster]) is not installed")

from rasterio.transform import from_origin  # noqa: E402

from raster_tools import describe_raster, read_raster  # noqa: E402

VALUES = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]], dtype=np.uint16)
TRANSFORM = from_origin(500000.0, 4649776.0, 10.0, 10.0)


def _write_tiny_geotiff(path) -> str:
    """Write a tiny known GeoTIFF (EPSG:32633, nodata 0) and return its path as a string."""
    profile = {
        "driver": "GTiff",
        "width": VALUES.shape[1],
        "height": VALUES.shape[0],
        "count": 1,
        "dtype": "uint16",
        "crs": "EPSG:32633",
        "transform": TRANSFORM,
        "nodata": 0,
    }
    with rasterio.open(path, "w", **profile) as dataset:
        dataset.write(VALUES, 1)
    return str(path)


def test_read_raster_round_trips_values_and_profile(tmp_path):
    source = _write_tiny_geotiff(tmp_path / "tiny.tif")

    result = read_raster(source)

    assert np.array_equal(result["array"], VALUES)
    profile = result["profile"]
    assert profile["driver"] == "GTiff"
    assert profile["width"] == 4
    assert profile["height"] == 3
    assert profile["shape"] == [3, 4]
    assert profile["count"] == 1
    assert profile["dtype"] == "uint16"
    assert profile["crs"] == "EPSG:32633"
    assert profile["transform"] == [10.0, 0.0, 500000.0, 0.0, -10.0, 4649776.0]
    assert profile["nodata"] == 0.0
    assert profile["bounds"] == [500000.0, 4649746.0, 500040.0, 4649776.0]


def test_read_raster_rejects_out_of_range_band(tmp_path):
    source = _write_tiny_geotiff(tmp_path / "tiny.tif")

    with pytest.raises(ValueError, match="out of range"):
        read_raster(source, band=2)


def test_describe_raster_returns_profile_and_statistics(tmp_path):
    source = _write_tiny_geotiff(tmp_path / "tiny.tif")

    payload = json.loads(describe_raster(source))

    assert payload["operation"] == "describe_raster"
    assert payload["profile"]["crs"] == "EPSG:32633"
    assert payload["profile"]["dtype"] == "uint16"
    assert payload["statistics"]["min"] == 1.0
    assert payload["statistics"]["max"] == 12.0


def test_describe_raster_reports_missing_file(tmp_path):
    payload = json.loads(describe_raster(str(tmp_path / "does-not-exist.tif")))

    assert "error" in payload


def _write_float_geotiff(path, values, nodata) -> str:
    profile = {
        "driver": "GTiff",
        "width": values.shape[1],
        "height": values.shape[0],
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:32633",
        "transform": TRANSFORM,
        "nodata": nodata,
    }
    with rasterio.open(path, "w", **profile) as dataset:
        dataset.write(values.astype("float32"), 1)
    return str(path)


def test_describe_raster_excludes_nodata_pixels_from_statistics(tmp_path):
    values = np.array([[-9999.0, 2.0], [4.0, -9999.0]])
    source = _write_float_geotiff(tmp_path / "masked.tif", values, nodata=-9999.0)

    payload = json.loads(describe_raster(source))

    assert payload["statistics"]["min"] == 2.0
    assert payload["statistics"]["max"] == 4.0
    assert payload["statistics"]["mean"] == 3.0
    assert payload["statistics"]["valid_pixels"] == 2
    assert payload["statistics"]["nodata_pixels"] == 2


def test_describe_raster_nan_nodata_is_json_safe(tmp_path):
    values = np.array([[np.nan, 1.0], [3.0, np.nan]])
    source = _write_float_geotiff(tmp_path / "nan.tif", values, nodata=float("nan"))

    output = describe_raster(source)
    payload = json.loads(output, parse_constant=lambda name: pytest.fail(f"non-JSON constant {name}"))

    assert payload["profile"]["nodata"] is None
    assert payload["profile"]["nodata_is_nan"] is True
    assert payload["statistics"]["mean"] == 2.0
    assert payload["statistics"]["valid_pixels"] == 2


def test_describe_raster_all_nodata_reports_null_statistics(tmp_path):
    values = np.full((2, 2), -9999.0)
    source = _write_float_geotiff(tmp_path / "empty.tif", values, nodata=-9999.0)

    payload = json.loads(describe_raster(source))

    assert payload["statistics"]["mean"] is None
    assert payload["statistics"]["valid_pixels"] == 0
