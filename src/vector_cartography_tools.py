"""Deprecated flat import name for ``humboldt_geoai.vector_cartography_tools``; removed in 0.10."""

import sys
import warnings
from importlib import import_module

warnings.warn(
    "Flat module import 'vector_cartography_tools' is deprecated and will be removed in 0.10; "
    "use 'import humboldt_geoai.vector_cartography_tools' instead.",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = import_module("humboldt_geoai.vector_cartography_tools")
