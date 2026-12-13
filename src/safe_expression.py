"""Deprecated flat import name for ``humboldt_geoai.safe_expression``; removed in 0.10."""

import sys
import warnings
from importlib import import_module

warnings.warn(
    "Flat module import 'safe_expression' is deprecated and will be removed in 0.10; "
    "use 'import humboldt_geoai.safe_expression' instead.",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = import_module("humboldt_geoai.safe_expression")
