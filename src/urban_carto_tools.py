"""Deprecated flat import name for ``humboldt_geoai.urban_carto_tools``; removed in 0.10."""

import sys
import warnings
from importlib import import_module

warnings.warn(
    "Flat module import 'urban_carto_tools' is deprecated and will be removed in 0.10; "
    "use 'import humboldt_geoai.urban_carto_tools' instead.",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = import_module("humboldt_geoai.urban_carto_tools")
