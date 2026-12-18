import pytest
from humboldt_geoai.spectral_tools import principal_components, spectral_indices

BANDS = "blue,green,red,nir,swir1,swir2\n0.05,0.06,0.04,0.40,0.20,0.08"


def test_spectral_indices_ndvi():
    result = spectral_indices(BANDS)
    assert "| 1 | 0.8182 |" in result


def test_spectral_indices_tasseled_cap():
    result = spectral_indices(BANDS)
    assert "0.3914" in result
    assert "0.2414" in result


def test_spectral_indices_missing_bands_blank():
    result = spectral_indices("red,nir\n0.04,0.40")
    assert "0.8182" in result
    lines = result.splitlines()
    assert lines[2].endswith("|  |")


def test_spectral_indices_invalid_row_noted():
    result = spectral_indices("red,nir\nabc,0.40\n0.04,0.40")
    assert "0.8182" in result
    assert "Skipped" in result or "invalid" in result.lower()


def test_spectral_indices_empty():
    assert "No valid band samples" in spectral_indices("")


def test_principal_components_variance_order():
    result = principal_components("a,b\n1,2\n2,1\n3,3\n4,2\n5,4")
    assert "86.49" in result
    assert "100.00" in result


def test_principal_components_perfect_correlation():
    result = principal_components("a,b\n1,2\n2,4\n3,6\n4,8")
    assert "| PC1 |" in result
    assert "100.00" in result.splitlines()[2]


def test_principal_components_too_small():
    assert "at least two" in principal_components("a,b\n1,2")
