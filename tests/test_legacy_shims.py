"""The deprecated flat import names (``import geocode``) alias the ``humboldt_geoai`` package for one minor release."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
PACKAGE_DIR = SRC / "humboldt_geoai"


def _shim_names() -> list[str]:
    return sorted(path.stem for path in SRC.glob("*.py"))


def _package_module_names() -> list[str]:
    return sorted(path.stem for path in PACKAGE_DIR.glob("*.py") if path.stem != "__init__")


NO_SHIM = {
    "civic_overlay_tools",
    "doctor",
    "geoprocessing_pro_tools",
    "gslr_raster_tools",
    "llm_clients",
    "ml_tools",
    "remote_sensing_pro_tools",
    "session_store",
    "spatial_auditor",
    "spectral_tools",
}  # added after the package move, so there is no legacy flat import to keep


def test_every_package_module_has_a_shim_and_vice_versa():
    assert _shim_names() == sorted(set(_package_module_names()) - NO_SHIM)
    assert len(_shim_names()) > 50


@pytest.mark.parametrize("name", ["geocode", "dd2dms", "tool_registry", "layer_store", "humboldt"])
def test_flat_import_is_the_same_module_object_and_warns(name):
    sys.modules.pop(name, None)
    with pytest.warns(DeprecationWarning, match="removed in 0.10"):
        legacy = importlib.import_module(name)
    assert legacy is importlib.import_module(f"humboldt_geoai.{name}")


def test_legacy_plugins_package_is_an_alias():
    sys.modules.pop("plugins", None)
    with pytest.warns(DeprecationWarning, match="removed in 0.10"):
        legacy = importlib.import_module("plugins")
    assert legacy is importlib.import_module("humboldt_geoai.plugins")
    sys.modules.pop("plugins", None)


def test_monkeypatching_through_a_legacy_name_reaches_the_real_module(monkeypatch):
    sys.modules.pop("geocode", None)
    with pytest.warns(DeprecationWarning):
        legacy = importlib.import_module("geocode")
    real = importlib.import_module("humboldt_geoai.geocode")
    monkeypatch.setattr(legacy, "_legacy_probe", 1, raising=False)
    assert real._legacy_probe == 1
