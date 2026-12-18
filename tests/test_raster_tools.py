import pytest
from humboldt_geoai.gslr_raster_tools import (
    apply_convolution,
    lidar_metrics,
    terrain_parameters,
    zonal_statistics,
)

GRID_3X3 = "1,2,3\n4,5,6\n7,8,9"


def test_apply_convolution_mean_center():
    result = apply_convolution(GRID_3X3, "mean")
    assert "| 5.0000 |" in result


def test_apply_convolution_sobel_x_flat():
    result = apply_convolution("1,1,1\n1,1,1\n1,1,1", "sobel_x")
    assert "| 0.0000 |" in result


def test_apply_convolution_unknown_kernel():
    assert "Unknown kernel" in apply_convolution(GRID_3X3, "bogus")


def test_apply_convolution_too_small():
    assert "at least 3x3" in apply_convolution("1,2\n3,4", "mean")


def test_terrain_parameters_east_slope():
    grid = "3,2,1\n3,2,1\n3,2,1"
    result = terrain_parameters(grid, cellsize=1.0)
    assert "| Slope mean (degrees) | 45.00 |" in result
    assert "| E | 1 |" in result


def test_terrain_parameters_flat():
    result = terrain_parameters("5,5,5\n5,5,5\n5,5,5", cellsize=10.0)
    assert "| Flat cells | 1 |" in result
    assert "| Slope max (degrees) | 0.00 |" in result


def test_zonal_statistics_groups():
    result = zonal_statistics("1,2\n3,4", "1,1\n2,2")
    assert "| 1 | 2 | 1.5000 |" in result
    assert "| 2 | 2 | 3.5000 |" in result


def test_zonal_statistics_shape_mismatch():
    result = zonal_statistics("1,2\n3,4", "1,1")
    assert "identical shapes" in result


def test_lidar_metrics_cells():
    points = "x,y,z\n0,0,1\n1,1,3\n2,2,2\n15,15,9"
    result = lidar_metrics(points, cellsize=10.0)
    assert "| 0 | 0 | 3 | 3.000 | 2.000 | 3.000 |" in result
    assert "| 1 | 1 | 1 | 9.000 | 9.000 | 9.000 |" in result


def test_lidar_metrics_headerless():
    result = lidar_metrics("0,0,5\n1,1,7", cellsize=10.0)
    assert "| 0 | 0 | 2 | 7.000 | 6.000 | 7.000 |" in result


def test_lidar_metrics_empty():
    assert "No valid lidar points" in lidar_metrics("")
