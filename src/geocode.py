"""Deprecated flat import name for ``humboldt_geoai.geocode``; removed in 0.10."""

import sys
import warnings
from importlib import import_module

warnings.warn(
    "Flat module import 'geocode' is deprecated and will be removed in 0.10; "
    "use 'import humboldt_geoai.geocode' instead.",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = import_module("humboldt_geoai.geocode")
