"""Centralized tool registry and plugin loader for GeoAI agents."""

from __future__ import annotations

import importlib
import json
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from dd2dms import convert_dd_to_dms
from distance import calculate_distance
from file_loaders import fetch_geo_boundaries, load_csv, load_geojson, load_kml
from geocode import geocode_locations, reverse_geocode_coordinates
from ml_tools import (
    assess_classification,
    cross_validate,
    fit_linear_regression,
    spatial_cross_validate,
    train_random_forest,
)
from raster_tools import (
    apply_convolution,
    lidar_metrics,
    terrain_parameters,
    zonal_statistics,
)
from spectral_tools import principal_components, spectral_indices

ToolHandler = Callable[[dict[str, Any]], str]


@dataclass
class ToolDefinition:
    """Definition for an OpenAI callable tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler


class ToolRegistry:
    """Registry for built-in and plugin tools."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register_tool(
        self,
        *,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: ToolHandler,
    ) -> None:
        if not isinstance(name, str):
            raise ValueError(f"Tool name must be a string, got {type(name)}")
        if not name:
            raise ValueError("Tool name must be a non-empty string")
        if name in self._tools:
            raise ValueError(f"Tool '{name}' is already registered")

        self._tools[name] = ToolDefinition(
            name=name,
            description=description,
            parameters=parameters,
            handler=handler,
        )

    def openai_functions(self) -> list[dict[str, Any]]:
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            }
            for tool in self._tools.values()
        ]

    def invoke(self, tool_name: str, raw_args: Any) -> str | None:
        tool = self._tools.get(tool_name)
        if not tool:
            return None

        if isinstance(raw_args, str) and raw_args:
            stripped = raw_args.strip()
            if not (stripped.startswith("{") or stripped.startswith("[")):
                reqs = tool.parameters.get("required", [])
                if len(reqs) == 1:
                    raw_args = {reqs[0]: raw_args}

        try:
            parsed = parse_tool_args(raw_args)
        except ValueError as exc:
            return f"Error running {tool_name}: {exc}"

        try:
            return tool.handler(parsed)
        except Exception as exc:
            logging.exception("Tool '%s' failed", tool_name)
            return f"Error running {tool_name}: {exc}"
    def has_tool(self, tool_name: str) -> bool:
        return tool_name in self._tools


DEFAULT_TOOL_COORD_PARSERS = {
    "geocode_locations": (2, 3),
    "convert_dd_to_dms": (0, 1),
    "reverse_geocode_coordinates": (0, 1),
    "load_geojson": (0, 1),
    "load_kml": (0, 1),
    "load_csv": (0, 1),
    "fetch_geo_boundaries": (0, 1),
    "calculate_distance": "distance",
}


def parse_tool_args(raw_args: Any) -> dict[str, Any]:
    """Parse tool call args from JSON string or dict."""
    if isinstance(raw_args, dict):
        return raw_args
    if not raw_args:
        return {}
    if isinstance(raw_args, list):
        return {}
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON: {exc}") from exc
    return {}


def create_registry() -> ToolRegistry:
    """Create registry with built-in tools and optional plugin tools."""
    registry = ToolRegistry()
    _register_builtin_tools(registry)
    _load_plugins(registry)
    return registry


def _register_geocoding_tools(registry: ToolRegistry) -> None:
    registry.register_tool(
        name="geocode_locations",
        description="Geocode a list of locations and return a markdown table",
        parameters={
            "type": "object",
            "properties": {
                "locations": {
                    "type": "string",
                    "description": "Newline- or semicolon-delimited list of locations to geocode",
                }
            },
            "required": ["locations"],
        },
        handler=lambda arguments: geocode_locations(arguments.get("locations", "")),
    )
    registry.register_tool(
        name="reverse_geocode_coordinates",
        description="Reverse geocode lat/lon pairs to addresses",
        parameters={
            "type": "object",
            "properties": {
                "coordinates": {
                    "type": "string",
                    "description": "Newline- or semicolon-delimited DD lat,lon pairs",
                }
            },
            "required": ["coordinates"],
        },
        handler=lambda arguments: reverse_geocode_coordinates(arguments.get("coordinates", "")),
    )


def _register_coordinate_tools(registry: ToolRegistry) -> None:
    registry.register_tool(
        name="convert_dd_to_dms",
        description="Convert decimal-degree coordinates to DMS table",
        parameters={
            "type": "object",
            "properties": {
                "coordinates": {
                    "type": "string",
                    "description": "Newline- or semicolon-delimited DD lat,lon pairs",
                }
            },
            "required": ["coordinates"],
        },
        handler=lambda arguments: convert_dd_to_dms(arguments.get("coordinates", "")),
    )
    registry.register_tool(
        name="calculate_distance",
        description="Calculate great-circle distance between coordinate pairs",
        parameters={
            "type": "object",
            "properties": {
                "coordinates": {
                    "type": "string",
                    "description": "Newline- or semicolon-delimited lat1,lon1,lat2,lon2 pairs",
                }
            },
            "required": ["coordinates"],
        },
        handler=lambda arguments: calculate_distance(arguments.get("coordinates", "")),
    )


def _register_file_tools(registry: ToolRegistry) -> None:
    registry.register_tool(
        name="load_geojson",
        description="Load GeoJSON text and return a coordinate table",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {
                    "type": "string",
                    "description": "Contents of a GeoJSON file",
                }
            },
            "required": ["geojson"],
        },
        handler=lambda arguments: load_geojson(arguments.get("geojson", "")),
    )
    registry.register_tool(
        name="load_kml",
        description="Load KML text and return a coordinate table",
        parameters={
            "type": "object",
            "properties": {
                "kml": {"type": "string", "description": "Contents of a KML file"}
            },
            "required": ["kml"],
        },
        handler=lambda arguments: load_kml(arguments.get("kml", "")),
    )
    registry.register_tool(
        name="load_csv",
        description="Load CSV text with latitude/longitude columns",
        parameters={
            "type": "object",
            "properties": {
                "csv": {"type": "string", "description": "Contents of a CSV file"}
            },
            "required": ["csv"],
        },
        handler=lambda arguments: load_csv(arguments.get("csv", "")),
    )
    registry.register_tool(
        name="fetch_geo_boundaries",
        description="Download simplified political boundaries from geoBoundaries",
        parameters={
            "type": "object",
            "properties": {
                "iso": {"type": "string", "description": "ISO 3166-1 alpha-3 code"},
                "adm": {
                    "type": "string",
                    "description": "Administrative level",
                    "default": "ADM0",
                },
            },
            "required": ["iso"],
        },
        handler=lambda arguments: fetch_geo_boundaries(
            arguments.get("iso", ""),
            arguments.get("adm", "ADM0"),
        ),
    )


def _register_builtin_tools(registry: ToolRegistry) -> None:
    _register_geocoding_tools(registry)
    _register_coordinate_tools(registry)
    _register_file_tools(registry)
    _register_supervised_tools(registry)


def _int_arg(arguments: dict[str, Any], key: str, default: int) -> int:
    try:
        return int(arguments.get(key, default))
    except (TypeError, ValueError):
        return default


def _float_arg(arguments: dict[str, Any], key: str, default: float) -> float:
    try:
        return float(arguments.get(key, default))
    except (TypeError, ValueError):
        return default


def _register_supervised_tools(registry: ToolRegistry) -> None:
    """Register supervised-learning tools based on Maxwell et al.

    The methods follow *Geospatial Supervised Learning using R*
    (https://www.wvview.org/gslr/index.html): spectral feature
    engineering, accuracy assessment, regression, random forests,
    cross-validation, spatial resampling, and raster grid analysis.
    """
    registry.register_tool(
        name="spectral_indices",
        description=(
            "Compute NDVI, NDBI, NDSI, NDWI, NDMI and tasseled cap "
            "brightness/greenness/wetness from CSV band samples (columns: "
            "blue, green, red, nir, swir1, swir2)"
        ),
        parameters={
            "type": "object",
            "properties": {
                "data": {
                    "type": "string",
                    "description": "CSV text with a band header row and one row per sample",
                }
            },
            "required": ["data"],
        },
        handler=lambda arguments: spectral_indices(arguments.get("data", "")),
    )
    registry.register_tool(
        name="principal_components",
        description=(
            "Principal component analysis of a numeric CSV table: "
            "eigenvalues, variance explained, and loadings"
        ),
        parameters={
            "type": "object",
            "properties": {
                "data": {
                    "type": "string",
                    "description": "CSV text with a feature header row and one row per sample",
                }
            },
            "required": ["data"],
        },
        handler=lambda arguments: principal_components(arguments.get("data", "")),
    )
    registry.register_tool(
        name="assess_classification",
        description=(
            "Confusion matrix and accuracy metrics (overall accuracy, "
            "kappa, producer's/user's accuracy, F1) from reference and "
            "predicted label pairs"
        ),
        parameters={
            "type": "object",
            "properties": {
                "data": {
                    "type": "string",
                    "description": "CSV text with reference,predicted label pairs, one per row",
                }
            },
            "required": ["data"],
        },
        handler=lambda arguments: assess_classification(arguments.get("data", "")),
    )
    registry.register_tool(
        name="fit_linear_regression",
        description=(
            "Fit an OLS linear regression to a CSV table and report "
            "coefficients, R-squared, RMSE, and MAE"
        ),
        parameters={
            "type": "object",
            "properties": {
                "data": {
                    "type": "string",
                    "description": "CSV text with a header row of numeric predictors and a response",
                },
                "target": {
                    "type": "string",
                    "description": "Response column name (default: last column)",
                    "default": "",
                },
            },
            "required": ["data"],
        },
        handler=lambda arguments: fit_linear_regression(
            arguments.get("data", ""), arguments.get("target", "")
        ),
    )
    registry.register_tool(
        name="train_random_forest",
        description=(
            "Train a random forest classifier on a CSV table; report "
            "out-of-bag accuracy and permutation importance per predictor"
        ),
        parameters={
            "type": "object",
            "properties": {
                "data": {
                    "type": "string",
                    "description": "CSV text with numeric predictors and a class-label column",
                },
                "target": {
                    "type": "string",
                    "description": "Class column name (default: last column)",
                    "default": "",
                },
                "n_trees": {
                    "type": "integer",
                    "description": "Number of trees (default 50)",
                    "default": 50,
                },
                "max_depth": {
                    "type": "integer",
                    "description": "Maximum tree depth (default 10)",
                    "default": 10,
                },
                "seed": {
                    "type": "integer",
                    "description": "Random seed (default 42)",
                    "default": 42,
                },
            },
            "required": ["data"],
        },
        handler=lambda arguments: train_random_forest(
            arguments.get("data", ""),
            arguments.get("target", ""),
            _int_arg(arguments, "n_trees", 50),
            _int_arg(arguments, "max_depth", 10),
            _int_arg(arguments, "seed", 42),
        ),
    )
    registry.register_tool(
        name="cross_validate",
        description=(
            "Random k-fold cross-validation accuracy for a knn or "
            "random_forest classifier on a CSV table"
        ),
        parameters={
            "type": "object",
            "properties": {
                "data": {
                    "type": "string",
                    "description": "CSV text with numeric predictors and a class-label column",
                },
                "target": {
                    "type": "string",
                    "description": "Class column name (default: last column)",
                    "default": "",
                },
                "method": {
                    "type": "string",
                    "description": "Classifier: knn or random_forest (default knn)",
                    "default": "knn",
                },
                "folds": {
                    "type": "integer",
                    "description": "Number of folds (default 5)",
                    "default": 5,
                },
                "seed": {
                    "type": "integer",
                    "description": "Random seed (default 42)",
                    "default": 42,
                },
            },
            "required": ["data"],
        },
        handler=lambda arguments: cross_validate(
            arguments.get("data", ""),
            arguments.get("target", ""),
            arguments.get("method", "knn"),
            _int_arg(arguments, "folds", 5),
            _int_arg(arguments, "seed", 42),
        ),
    )
    registry.register_tool(
        name="spatial_cross_validate",
        description=(
            "Spatial cross-validation (spatial blocks or leave-location-out) "
            "accuracy for a knn or random_forest classifier on a CSV table "
            "with x/lon and y/lat columns"
        ),
        parameters={
            "type": "object",
            "properties": {
                "data": {
                    "type": "string",
                    "description": "CSV text with predictors, a class column, and coordinate columns",
                },
                "target": {
                    "type": "string",
                    "description": "Class column name (default: last column)",
                    "default": "",
                },
                "method": {
                    "type": "string",
                    "description": "Classifier: knn or random_forest (default knn)",
                    "default": "knn",
                },
                "folds": {
                    "type": "integer",
                    "description": "Number of folds (default 5)",
                    "default": 5,
                },
                "seed": {
                    "type": "integer",
                    "description": "Random seed (default 42)",
                    "default": 42,
                },
                "strategy": {
                    "type": "string",
                    "description": (
                        "block_snake, block_continuous, block_random, or "
                        "leave_location_out (default block_snake)"
                    ),
                    "default": "block_snake",
                },
                "group_column": {
                    "type": "string",
                    "description": "Location column for leave_location_out",
                    "default": "",
                },
            },
            "required": ["data"],
        },
        handler=lambda arguments: spatial_cross_validate(
            arguments.get("data", ""),
            arguments.get("target", ""),
            arguments.get("method", "knn"),
            _int_arg(arguments, "folds", 5),
            _int_arg(arguments, "seed", 42),
            arguments.get("strategy", "block_snake"),
            arguments.get("group_column", ""),
        ),
    )
    registry.register_tool(
        name="apply_convolution",
        description=(
            "Apply a 3x3 convolution filter (mean, sharpen, laplacian, "
            "sobel_x, sobel_y) to a numeric grid given as text"
        ),
        parameters={
            "type": "object",
            "properties": {
                "grid": {
                    "type": "string",
                    "description": "Grid text, one row of comma/space separated cells per line",
                },
                "kernel": {
                    "type": "string",
                    "description": "Kernel name (default mean)",
                    "default": "mean",
                },
            },
            "required": ["grid"],
        },
        handler=lambda arguments: apply_convolution(
            arguments.get("grid", ""), arguments.get("kernel", "mean")
        ),
    )
    registry.register_tool(
        name="terrain_parameters",
        description=(
            "Slope and aspect summary statistics from an elevation grid "
            "(Horn's method), with the ground cell size"
        ),
        parameters={
            "type": "object",
            "properties": {
                "grid": {
                    "type": "string",
                    "description": "Elevation grid text, first row is the northern edge",
                },
                "cellsize": {
                    "type": "number",
                    "description": "Ground size of one cell (default 30)",
                    "default": 30,
                },
            },
            "required": ["grid"],
        },
        handler=lambda arguments: terrain_parameters(
            arguments.get("grid", ""), _float_arg(arguments, "cellsize", 30.0)
        ),
    )
    registry.register_tool(
        name="zonal_statistics",
        description=(
            "Per-zone count, mean, standard deviation, min, and max of a "
            "value grid grouped by a matching zone/segment grid"
        ),
        parameters={
            "type": "object",
            "properties": {
                "values": {
                    "type": "string",
                    "description": "Numeric value grid text",
                },
                "zones": {
                    "type": "string",
                    "description": "Zone identifier grid text of identical shape",
                },
            },
            "required": ["values", "zones"],
        },
        handler=lambda arguments: zonal_statistics(
            arguments.get("values", ""), arguments.get("zones", "")
        ),
    )
    registry.register_tool(
        name="lidar_metrics",
        description=(
            "Per-cell lidar height metrics (point count, max, mean, and "
            "95th-percentile height) from CSV x,y,z points"
        ),
        parameters={
            "type": "object",
            "properties": {
                "points": {
                    "type": "string",
                    "description": "CSV text of x,y,z points, with or without a header row",
                },
                "cellsize": {
                    "type": "number",
                    "description": "Grid cell size in point coordinate units (default 10)",
                    "default": 10,
                },
            },
            "required": ["points"],
        },
        handler=lambda arguments: lidar_metrics(
            arguments.get("points", ""), _float_arg(arguments, "cellsize", 10.0)
        ),
    )


def _load_plugins(registry: ToolRegistry) -> None:
    """Load plugin modules from GEOAI_PLUGIN_MODULES env var.

    Plugin modules should expose `register_tools(registry)`.
    """
    plugin_modules = os.getenv("GEOAI_PLUGIN_MODULES", "").strip()
    if not plugin_modules:
        return

    for module_name in [m.strip() for m in plugin_modules.split(",") if m.strip()]:
        try:
            module = importlib.import_module(module_name)
            register_fn = getattr(module, "register_tools", None)
            if callable(register_fn):
                register_fn(registry)
                logging.info("Loaded plugin module: %s", module_name)
            else:
                logging.warning(
                    "Plugin module '%s' has no callable register_tools(registry)",
                    module_name,
                )
        except Exception:
            logging.exception("Failed to load plugin module '%s'", module_name)
