"""Conformance spike: terrio (pure-Rust geospatial I/O) vs GDAL/rasterio.

Evaluation only. terrio is pre-1.0 and an optional dependency
(``pip install humboldt-geoai[terrio]``); nothing in the package imports it at
runtime and default behaviour is unchanged. Both tests skip cleanly when
terrio is not installed.
"""

from __future__ import annotations

import numpy as np
import pytest

terrio = pytest.importorskip("terrio", reason="terrio (humboldt-geoai[terrio]) is not installed")

VALUES = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]], dtype=np.uint16)
# GDAL-order geotransform: (origin_x, pixel_width, rotation_x, origin_y, rotation_y, pixel_height).
GDAL_TRANSFORM = (500000.0, 10.0, 0.0, 4649776.0, 0.0, -10.0)
CRS = "EPSG:32633"
NODATA = 0


def _transform_semantics(gdal_transform):
    """Unpack a GDAL-order transform tuple into (origin_x, origin_y, px_w, px_h, rot_x, rot_y)."""
    origin_x, px_w, rot_x, origin_y, rot_y, px_h = (float(value) for value in gdal_transform)
    return origin_x, origin_y, px_w, px_h, rot_x, rot_y


def test_terrio_round_trip_matches_source_array(tmp_path):
    path = str(tmp_path / "tiny_terrio.tif")
    raster = terrio.Raster.from_array(VALUES, transform=GDAL_TRANSFORM, crs=CRS, nodata=NODATA)
    raster.write(path)

    dataset = terrio.open_raster(path)
    array = dataset.read()

    assert array.shape == (1, 3, 4)
    assert np.array_equal(array[0], VALUES)
    assert str(dataset.dtype) == "uint16"
    assert str(dataset.crs) == CRS
    assert dataset.nodata == float(NODATA)
    origin_x, origin_y, px_w, px_h, rot_x, rot_y = _transform_semantics(dataset.transform)
    assert (origin_x, origin_y) == (500000.0, 4649776.0)
    assert (px_w, px_h) == (10.0, -10.0)
    assert px_h < 0  # north-up raster: pixel height must be negative
    assert (rot_x, rot_y) == (0.0, 0.0)


def test_terrio_reads_rasterio_written_geotiff(tmp_path):
    rasterio = pytest.importorskip("rasterio", reason="rasterio is not installed")
    from rasterio.transform import from_origin

    path = str(tmp_path / "tiny_rasterio.tif")
    profile = {
        "driver": "GTiff",
        "width": VALUES.shape[1],
        "height": VALUES.shape[0],
        "count": 1,
        "dtype": "uint16",
        "crs": CRS,
        "transform": from_origin(500000.0, 4649776.0, 10.0, 10.0),
        "nodata": NODATA,
    }
    with rasterio.open(path, "w", **profile) as handle:
        handle.write(VALUES, 1)

    with rasterio.open(path) as handle:
        expected = handle.read(1)
        expected_transform = _transform_semantics(handle.transform.to_gdal())
        expected_crs = handle.crs.to_string()

    dataset = terrio.open_raster(path)
    array = dataset.read()

    assert np.array_equal(array[0], expected)
    assert str(dataset.dtype) == "uint16"
    assert str(dataset.crs) == expected_crs
    assert _transform_semantics(dataset.transform) == pytest.approx(expected_transform)
    assert dataset.nodata == float(NODATA)
