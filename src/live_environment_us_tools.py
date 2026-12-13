"""Deprecated flat import name for ``humboldt_geoai.live_environment_us_tools``; removed in 0.10."""

import sys
import warnings
from importlib import import_module

warnings.warn(
    "Flat module import 'live_environment_us_tools' is deprecated and will be removed in 0.10; "
    "use 'import humboldt_geoai.live_environment_us_tools' instead.",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = import_module("humboldt_geoai.live_environment_us_tools")
