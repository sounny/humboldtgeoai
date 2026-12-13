"""Deprecated flat import name for ``humboldt_geoai.layer_store``; removed in 0.10."""

import sys
import warnings
from importlib import import_module

warnings.warn(
    "Flat module import 'layer_store' is deprecated and will be removed in 0.10; "
    "use 'import humboldt_geoai.layer_store' instead.",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = import_module("humboldt_geoai.layer_store")
