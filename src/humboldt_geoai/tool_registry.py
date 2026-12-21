"""Centralized tool registry and plugin loader for GeoAI agents."""

from __future__ import annotations

import importlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from humboldt_geoai.attribute_tools import register_tools as register_attribute_tools
from humboldt_geoai.civic_overlay_tools import register_tools as register_civic_overlay_tools
from humboldt_geoai.conversion_tools import (
    convert_spatial_format,
    generate_leaflet_html,
)
from humboldt_geoai.dd2dms import convert_dd_to_dms
from humboldt_geoai.distance import calculate_distance
from humboldt_geoai.file_loaders import fetch_geo_boundaries, load_csv, load_geojson, load_kml
from humboldt_geoai.geocode import geocode_locations, reverse_geocode_coordinates
from humboldt_geoai.geodesy_tools import (
    calculate_azimuth_bearing,
    calculate_geodesic_destination,
    calculate_geodesic_geometry,
    detect_optimal_utm,
    reproject_geometry,
    slippy_tile_convert,
)
from humboldt_geoai.geometry_design_tools import register_tools as register_geometry_design_tools
from humboldt_geoai.geoprocessing_pro_tools import register_geoprocessing_pro_tools
from humboldt_geoai.geostatistics_tools import register_tools as register_geostatistics_tools
from humboldt_geoai.gslr_raster_tools import register_tools as register_gslr_raster_tools
from humboldt_geoai.hazard_tools import query_earthquakes, query_natural_events
from humboldt_geoai.landscape_metrics_tools import register_tools as register_landscape_metrics_tools
from humboldt_geoai.layer_store import LayerStore, get_default_store, is_geojson_layer_payload
from humboldt_geoai.ml_tools import register_tools as register_ml_tools
from humboldt_geoai.spectral_tools import register_tools as register_spectral_tools
from humboldt_geoai.agent_harness import normalize_parameters_schema
from humboldt_geoai.analysis_extras_tools import register_tools as register_analysis_extras_tools
from humboldt_geoai.live_context_tools import register_tools as register_live_context_tools
from humboldt_geoai.live_environment_tools import register_tools as register_live_environment_tools
from humboldt_geoai.live_space_geo_tools import register_tools as register_live_space_geo_tools
from humboldt_geoai.open_data_tools import register_tools as register_open_data_tools
from humboldt_geoai.planetary_grid_tools import register_tools as register_planetary_grid_tools
from humboldt_geoai.raster_analysis_tools import register_tools as register_raster_analysis_tools
from humboldt_geoai.remote_sensing_pro_tools import register_remote_sensing_pro_tools
from humboldt_geoai.rs_timeseries_tools import register_tools as register_rs_timeseries_tools
from humboldt_geoai.spatial_relationships_tools import register_tools as register_spatial_relationships_tools
from humboldt_geoai.urban_carto_tools import register_tools as register_urban_carto_tools
from humboldt_geoai.vector_cartography_tools import (
    register_tools as register_vector_cartography_tools,
)
from humboldt_geoai.workflow_tools import register_tools as register_workflow_tools
from humboldt_geoai.spatial_analysis_tools import (
    calculate_solar_position,
    generate_voronoi_polygons,
    geohash_convert,
    interpolate_points_along_line,
    nearest_neighbor_index,
    simplify_geometry,
)
from humboldt_geoai.network_routing import (
    calculate_route,
    calculate_route_matrix,
    generate_isochrone,
)
from humboldt_geoai.osm_harvesting import (
    query_air_quality,
    query_climate_weather_grid,
    query_osm_features,
    query_watershed_flood_discharge,
)
from humboldt_geoai.pysal_stats_tools import (
    build_spatial_weights_contiguity,
    classify_choropleth_breaks,
    local_morans_i_lisa,
    ripleys_k_function,
    spatial_clustering_kmeans,
)
from humboldt_geoai.raster_hydro_grid_tools import (
    calculate_raster_zonal_stats,
    calculate_viewshed_grid,
    convert_ecef_and_enu,
    fill_depressions_and_delineate_watersheds,
    generate_contour_isolines,
    plus_code_convert,
)
from humboldt_geoai.raster_tools import (
    calculate_change_detection,
    calculate_spectral_indices,
    search_stac_imagery,
)
from humboldt_geoai.turf_geometry_tools import (
    analyze_gps_trajectory,
    analyze_spatial_network_graph,
    generate_multi_ring_buffer,
    slice_and_chunk_line,
    smooth_and_densify_geometry,
    spatial_suitability_mcda,
    topology_ops_explode_and_polygonize,
)
from humboldt_geoai.spatial_stats import (
    directional_distribution_ellipse,
    hot_spot_analysis_getis_ord,
    idw_spatial_interpolation,
    kernel_density_estimation,
    spatial_autocorrelation_morans_i,
    spatial_clustering_dbscan,
    spatial_regression_ols,
)
from humboldt_geoai.terrain_tools import (
    analyze_terrain_hydrology,
    calculate_line_of_sight,
    calculate_slope_aspect_hillshade,
    elevation_transect_profile,
    fetch_elevation_grid,
)
from humboldt_geoai.tool_categories import CATEGORIES as TOOL_CATEGORIES
from humboldt_geoai.tool_categories import CATEGORY_ORDER, DEFAULT_CATEGORY
from humboldt_geoai.tool_common import PathConfinementError, safe_output_path
from humboldt_geoai.vector_tools import (
    aggregate_points_in_polygons,
    buffer_geometry,
    clip_features,
    compute_distance_matrix,
    convex_hull_and_bbox,
    dissolve_features,
    filter_features,
    generate_concave_hull_and_tin,
    generate_tessellation,
    spatial_join,
    spatial_overlay,
    validate_and_repair_geometries,
)

ToolHandler = Callable[[Dict[str, Any]], str]

_EXPORT_FORMATS = frozenset({"geojson", "kml", "csv", "wkt", "html"})
_EXPORT_SUFFIXES = frozenset({".geojson", ".json", ".kml", ".csv", ".wkt", ".html", ".htm"})


@dataclass
class ToolDefinition:
    """Definition for an OpenAI/MCP callable geospatial tool."""

    name: str
    description: str
    parameters: Dict[str, Any]
    handler: ToolHandler
    category: Optional[str] = None


class ToolRegistry:
    """Registry for built-in and plugin geospatial tools."""

    def __init__(self) -> None:
        self._tools: Dict[str, ToolDefinition] = {}

    def register_tool(
        self,
        *,
        name: str,
        description: str,
        parameters: Dict[str, Any],
        handler: ToolHandler,
        category: Optional[str] = None,
    ) -> None:
        if not isinstance(name, str):
            raise ValueError(f"Tool name must be a string, got {type(name)}")
        if not name or not name.strip():
            raise ValueError("Tool name must be a non-empty string")
        if name in self._tools:
            raise ValueError(f"Tool '{name}' is already registered")
        self._tools[name] = ToolDefinition(
            name=name,
            description=description,
            parameters=normalize_parameters_schema(name, parameters),
            handler=handler,
            category=category,
        )

    def list_tool_names(self) -> List[str]:
        return list(self._tools.keys())

    def get_tool(self, tool_name: str) -> Optional[ToolDefinition]:
        return self._tools.get(tool_name)

    def category_of(self, tool: ToolDefinition) -> str:
        """Return the tool's declared category, else the built-in assignment, else a default."""
        return tool.category or TOOL_CATEGORIES.get(tool.name, DEFAULT_CATEGORY)

    def list_categories(self) -> List[str]:
        """Return the categories in use, built-in ordering first."""
        used = {self.category_of(tool) for tool in self._tools.values()}
        ordered = [cat for cat in CATEGORY_ORDER if cat in used]
        return ordered + sorted(used - set(ordered))

    def list_tools(
        self, *, search: Optional[str] = None, category: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """List tools as ``{name, description, category, parameters}`` dicts in registration order.

        ``search`` keeps tools whose name or description contains every whitespace-separated term
        (case-insensitive). ``category`` keeps tools whose category equals the value
        (case-insensitive), or contains it when no category matches exactly.
        """
        terms = (search or "").lower().split()
        wanted = (category or "").strip().lower()
        entries = [
            {
                "name": tool.name,
                "description": tool.description,
                "category": self.category_of(tool),
                "parameters": tool.parameters,
            }
            for tool in self._tools.values()
        ]
        if wanted:
            exact = [e for e in entries if e["category"].lower() == wanted]
            entries = exact or [e for e in entries if wanted in e["category"].lower()]
        if terms:
            entries = [
                e for e in entries if all(t in f"{e['name']} {e['description']}".lower() for t in terms)
            ]
        return entries

    def openai_functions(self) -> List[Dict[str, Any]]:
        """Return legacy OpenAI `functions` schema list."""
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            }
            for tool in self._tools.values()
        ]

    def openai_tools(self) -> List[Dict[str, Any]]:
        """Return modern OpenAI `tools` schema list (`type: function`)."""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in self._tools.values()
        ]

    def invoke(
        self,
        tool_name: str,
        raw_args: Any,
        *,
        compact_layers: bool = False,
        layer_store: Optional[LayerStore] = None,
        save_as: Optional[str] = None,
    ) -> Optional[str]:
        tool = self._tools.get(tool_name)
        if not tool:
            return None
        if isinstance(raw_args, str) and raw_args:
            stripped_args = raw_args.strip()
            if not (stripped_args.startswith("{") or stripped_args.startswith("[")):
                reqs = tool.parameters.get("required", [])
                if len(reqs) == 1:
                    raw_args = {reqs[0]: raw_args}
        try:
            parsed = parse_tool_args(raw_args)
        except ValueError as exc:
            return f"Error running {tool_name}: {exc}"
        requested_save_as = save_as or parsed.get("save_as")
        try:
            output = tool.handler(parsed)
        except Exception as exc:
            logging.error("Tool '%s' failed: %s", tool_name, exc)
            return f"Error running {tool_name}: {exc}"

        if not output or not isinstance(output, str):
            return output

        stripped = output.strip()
        if stripped.startswith("{") and tool_name not in {
            "list_layers",
            "inspect_layer",
            "export_layer",
            "clear_layers",
        }:
            try:
                parsed_out = json.loads(stripped)
            except json.JSONDecodeError:
                parsed_out = None
            if is_geojson_layer_payload(parsed_out):
                store = layer_store or get_default_store()
                meta = store.save_layer(parsed_out, name=requested_save_as, source_tool=tool_name)
                if compact_layers:
                    return json.dumps(
                        {
                            "status": "stored_in_layer_store",
                            "layer_handle": meta["layer_handle"],
                            "feature_count": meta["feature_count"],
                            "geometry_types": meta["geometry_types"],
                            "bbox": meta["bbox"],
                            "property_keys": meta["property_keys"],
                            "sample_properties": meta["sample_properties"],
                            "collection_properties": meta["collection_properties"],
                            "file_path": meta["file_path"],
                            "usage_hint": (
                                f"Pass '{meta['layer_handle']}' (or '@last') as geojson/layer_a/layer_b "
                                "to downstream spatial tools, or call export_layer to write to disk."
                            ),
                        },
                        indent=2,
                    )
        return output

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


def parse_tool_args(raw_args: Any) -> Dict[str, Any]:
    """Parse tool call args from JSON string or dict."""
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args or "{}")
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


def _register_builtin_tools(registry: ToolRegistry) -> None:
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

    # --- OpenArcGIS Vector Geoprocessing (Analysis Tools) ---
    registry.register_tool(
        name="buffer_geometry",
        description="Buffer vector geometries by distance in meters with automatic UTM projection",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"type": "string", "description": "GeoJSON features or file path to buffer"},
                "distance_meters": {"type": "number", "description": "Buffer distance in meters"},
                "cap_style": {"type": "string", "enum": ["round", "flat", "square"], "default": "round"},
                "quad_segs": {"type": "integer", "default": 16, "description": "Number of segments per quarter circle"},
            },
            "required": ["geojson", "distance_meters"],
        },
        handler=lambda args: buffer_geometry(
            args.get("geojson", ""),
            float(args.get("distance_meters", 1000.0)),
            str(args.get("cap_style", "round")),
            int(args.get("quad_segs", 16)),
        ),
    )
    registry.register_tool(
        name="spatial_overlay",
        description="Perform spatial overlay boolean set operations (intersection, union, difference, sym_difference)",
        parameters={
            "type": "object",
            "properties": {
                "layer_a": {"type": "string", "description": "GeoJSON features or file path for Layer A"},
                "layer_b": {"type": "string", "description": "GeoJSON features or file path for Layer B"},
                "operation": {
                    "type": "string",
                    "enum": ["intersection", "union", "difference", "sym_difference"],
                    "default": "intersection",
                },
            },
            "required": ["layer_a", "layer_b"],
        },
        handler=lambda args: spatial_overlay(
            args.get("layer_a", ""),
            args.get("layer_b", ""),
            str(args.get("operation", "intersection")),
        ),
    )
    registry.register_tool(
        name="spatial_join",
        description="Spatial join features based on relationship (intersects, contains, within, nearest) via STRtree",
        parameters={
            "type": "object",
            "properties": {
                "target_geojson": {"type": "string", "description": "Target features GeoJSON or file path"},
                "join_geojson": {"type": "string", "description": "Join features GeoJSON or file path"},
                "predicate": {
                    "type": "string",
                    "enum": ["intersects", "contains", "within", "nearest"],
                    "default": "intersects",
                },
            },
            "required": ["target_geojson", "join_geojson"],
        },
        handler=lambda args: spatial_join(
            args.get("target_geojson", ""),
            args.get("join_geojson", ""),
            str(args.get("predicate", "intersects")),
        ),
    )
    registry.register_tool(
        name="clip_features",
        description="Clip vector features using a polygon mask boundary",
        parameters={
            "type": "object",
            "properties": {
                "input_geojson": {"type": "string", "description": "Input features to clip"},
                "clip_mask": {"type": "string", "description": "Polygon boundary clip mask"},
            },
            "required": ["input_geojson", "clip_mask"],
        },
        handler=lambda args: clip_features(args.get("input_geojson", ""), args.get("clip_mask", "")),
    )
    registry.register_tool(
        name="dissolve_features",
        description="Dissolve polygon or line features by attribute field or merge all",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"type": "string", "description": "Features to dissolve"},
                "attribute_field": {"type": "string", "description": "Optional attribute field to group by"},
            },
            "required": ["geojson"],
        },
        handler=lambda args: dissolve_features(args.get("geojson", ""), args.get("attribute_field")),
    )
    registry.register_tool(
        name="convex_hull_and_bbox",
        description="Compute minimum bounding box, oriented rectangle, and convex hull for features",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"type": "string", "description": "Input features GeoJSON"},
            },
            "required": ["geojson"],
        },
        handler=lambda args: convex_hull_and_bbox(args.get("geojson", "")),
    )
    registry.register_tool(
        name="generate_tessellation",
        description="Generate regular hexagonal binning or square fishnet polygons across a bounding box",
        parameters={
            "type": "object",
            "properties": {
                "bbox": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "[min_lon, min_lat, max_lon, max_lat]",
                },
                "shape_type": {"type": "string", "enum": ["hexagon", "square"], "default": "hexagon"},
                "cell_size_km": {"type": "number", "default": 5.0, "description": "Cell size in kilometers"},
            },
            "required": ["bbox"],
        },
        handler=lambda args: generate_tessellation(
            args.get("bbox", [-82.45, 29.60, -82.25, 29.75]),
            str(args.get("shape_type", "hexagon")),
            float(args.get("cell_size_km", 5.0)),
        ),
    )

    # --- OpenArcGIS Geodesy & Projections (Data Management) ---
    registry.register_tool(
        name="detect_optimal_utm",
        description="Calculate optimal WGS84 UTM Zone EPSG code for a latitude/longitude point",
        parameters={
            "type": "object",
            "properties": {
                "latitude": {"type": "number", "description": "Latitude in decimal degrees"},
                "longitude": {"type": "number", "description": "Longitude in decimal degrees"},
            },
            "required": ["latitude", "longitude"],
        },
        handler=lambda args: detect_optimal_utm(
            float(args.get("latitude", 0.0)), float(args.get("longitude", 0.0))
        ),
    )
    registry.register_tool(
        name="reproject_geometry",
        description="Transform vector coordinates across any EPSG CRS (e.g. EPSG:4326 to EPSG:3857 or UTM)",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"type": "string", "description": "Input GeoJSON features"},
                "src_epsg": {"type": "string", "default": "EPSG:4326"},
                "dst_epsg": {"type": "string", "default": "EPSG:3857"},
            },
            "required": ["geojson"],
        },
        handler=lambda args: reproject_geometry(
            args.get("geojson", ""),
            str(args.get("src_epsg", "EPSG:4326")),
            str(args.get("dst_epsg", "EPSG:3857")),
        ),
    )
    registry.register_tool(
        name="calculate_geodesic_geometry",
        description="Calculate true ellipsoidal polygon surface area (m², hectares, km², acres) and line lengths on WGS84",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"type": "string", "description": "Input GeoJSON polygon or line features"},
            },
            "required": ["geojson"],
        },
        handler=lambda args: calculate_geodesic_geometry(args.get("geojson", "")),
    )
    registry.register_tool(
        name="calculate_azimuth_bearing",
        description="Calculate forward/reverse azimuth and compass bearing between two coordinate points on WGS84",
        parameters={
            "type": "object",
            "properties": {
                "lat1": {"type": "number"},
                "lon1": {"type": "number"},
                "lat2": {"type": "number"},
                "lon2": {"type": "number"},
            },
            "required": ["lat1", "lon1", "lat2", "lon2"],
        },
        handler=lambda args: calculate_azimuth_bearing(
            float(args.get("lat1", 0.0)),
            float(args.get("lon1", 0.0)),
            float(args.get("lat2", 0.0)),
            float(args.get("lon2", 0.0)),
        ),
    )

    # --- OpenArcGIS Spatial Statistics (Pattern Mining) ---
    registry.register_tool(
        name="spatial_autocorrelation_morans_i",
        description="Calculate Global Moran's I spatial autocorrelation test (clustering vs dispersion with z-score and p-value)",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"type": "string", "description": "Point features with numerical values"},
                "value_field": {"type": "string", "description": "Attribute property field to evaluate"},
                "distance_threshold_km": {"type": "number", "description": "Optional distance threshold in km"},
            },
            "required": ["geojson", "value_field"],
        },
        handler=lambda args: spatial_autocorrelation_morans_i(
            args.get("geojson", ""),
            str(args.get("value_field", "")),
            float(args["distance_threshold_km"])
            if args.get("distance_threshold_km") is not None
            else None,
        ),
    )
    registry.register_tool(
        name="directional_distribution_ellipse",
        description="Calculate Mean Center, Median Center, and Standard Deviational Ellipse for points",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"type": "string", "description": "Point features GeoJSON"},
                "confidence_level": {"type": "number", "default": 0.68},
            },
            "required": ["geojson"],
        },
        handler=lambda args: directional_distribution_ellipse(
            args.get("geojson", ""),
            float(args.get("confidence_level", 0.68)),
        ),
    )
    registry.register_tool(
        name="kernel_density_estimation",
        description="Metric 2D Gaussian Kernel Density Estimation (KDE) surface and peak hotspot identification",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"type": "string", "description": "Point features GeoJSON"},
                "bandwidth_km": {"type": "number", "default": 10.0},
                "grid_size": {"type": "integer", "default": 40},
            },
            "required": ["geojson"],
        },
        handler=lambda args: kernel_density_estimation(
            args.get("geojson", ""),
            float(args.get("bandwidth_km", 10.0)),
            int(args.get("grid_size", 40)),
        ),
    )
    registry.register_tool(
        name="spatial_clustering_dbscan",
        description="Density-based clustering of point events with noise isolation (DBSCAN)",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"type": "string", "description": "Point features GeoJSON"},
                "eps_km": {"type": "number", "default": 25.0, "description": "Neighborhood distance in km"},
                "min_samples": {"type": "integer", "default": 3},
            },
            "required": ["geojson"],
        },
        handler=lambda args: spatial_clustering_dbscan(
            args.get("geojson", ""),
            float(args.get("eps_km", 25.0)),
            int(args.get("min_samples", 3)),
        ),
    )

    # --- OpenArcGIS Surface & Terrain (Spatial Analyst) ---
    registry.register_tool(
        name="calculate_slope_aspect_hillshade",
        description="Horn 1981 3x3 finite-difference algorithm for Slope (degrees/percent), Aspect (0-360°), and Hillshade (0-255)",
        parameters={
            "type": "object",
            "properties": {
                "elevation_grid": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "number"}},
                    "description": "2D matrix of elevation values (>=3x3)",
                },
                "cell_size_meters": {"type": "number", "default": 30.0},
                "sun_azimuth_deg": {"type": "number", "default": 315.0},
                "sun_altitude_deg": {"type": "number", "default": 45.0},
                "z_factor": {"type": "number", "default": 1.0},
            },
            "required": ["elevation_grid"],
        },
        handler=lambda args: calculate_slope_aspect_hillshade(
            args.get("elevation_grid", []),
            float(args.get("cell_size_meters", 30.0)),
            float(args.get("sun_azimuth_deg", 315.0)),
            float(args.get("sun_altitude_deg", 45.0)),
            float(args.get("z_factor", 1.0)),
        ),
    )
    registry.register_tool(
        name="elevation_transect_profile",
        description="Topographic elevation profile across coordinate waypoints via live DEM APIs",
        parameters={
            "type": "object",
            "properties": {
                "coordinates": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "number"}},
                    "description": "List of [lat, lon] waypoints",
                },
            },
            "required": ["coordinates"],
        },
        handler=lambda args: elevation_transect_profile(args.get("coordinates", [])),
    )

    # --- OpenArcGIS Network Analysis (Network Analyst) ---
    registry.register_tool(
        name="calculate_route",
        description="Shortest/fastest path routing (driving, walking, cycling) with turn-by-turn maneuvers via live OSRM",
        parameters={
            "type": "object",
            "properties": {
                "start_lat": {"type": "number"},
                "start_lon": {"type": "number"},
                "end_lat": {"type": "number"},
                "end_lon": {"type": "number"},
                "profile": {"type": "string", "enum": ["driving", "walking", "cycling"], "default": "driving"},
            },
            "required": ["start_lat", "start_lon", "end_lat", "end_lon"],
        },
        handler=lambda args: calculate_route(
            float(args.get("start_lat", 0.0)),
            float(args.get("start_lon", 0.0)),
            float(args.get("end_lat", 0.0)),
            float(args.get("end_lon", 0.0)),
            str(args.get("profile", "driving")),
        ),
    )
    registry.register_tool(
        name="generate_isochrone",
        description="Generate travel-time catchment polygons (5, 10, 15 min circular walkshed/driveshed estimates)",
        parameters={
            "type": "object",
            "properties": {
                "lat": {"type": "number"},
                "lon": {"type": "number"},
                "intervals_minutes": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "default": [5, 10, 15],
                },
                "profile": {"type": "string", "enum": ["walking", "driving", "cycling"], "default": "walking"},
            },
            "required": ["lat", "lon"],
        },
        handler=lambda args: generate_isochrone(
            float(args.get("lat", 0.0)),
            float(args.get("lon", 0.0)),
            args.get("intervals_minutes"),
            str(args.get("profile", "walking")),
        ),
    )

    # --- OpenArcGIS Open Data Harvesting ---
    registry.register_tool(
        name="query_osm_features",
        description="Harvest real-world OpenStreetMap features (hospitals, schools, parks, water, roads) via live Overpass API",
        parameters={
            "type": "object",
            "properties": {
                "amenity_or_tag": {"type": "string", "default": "hospital"},
                "lat": {"type": "number"},
                "lon": {"type": "number"},
                "radius_meters": {"type": "number", "default": 3000.0},
                "bbox": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "[min_lon, min_lat, max_lon, max_lat]",
                },
                "limit": {"type": "integer", "default": 50},
            },
            "required": ["amenity_or_tag"],
        },
        handler=lambda args: query_osm_features(
            str(args.get("amenity_or_tag", "hospital")),
            float(args["lat"]) if args.get("lat") is not None else None,
            float(args["lon"]) if args.get("lon") is not None else None,
            float(args.get("radius_meters", 3000.0)),
            args.get("bbox"),
            int(args.get("limit", 50)),
        ),
    )
    registry.register_tool(
        name="query_climate_weather_grid",
        description="Query live Open-Meteo spatial climate and weather grids (forecast or historical archive)",
        parameters={
            "type": "object",
            "properties": {
                "lat": {"type": "number"},
                "lon": {"type": "number"},
                "start_date": {"type": "string", "description": "Optional YYYY-MM-DD archive start date"},
                "end_date": {"type": "string", "description": "Optional YYYY-MM-DD archive end date"},
                "forecast_days": {"type": "integer", "default": 7},
            },
            "required": ["lat", "lon"],
        },
        handler=lambda args: query_climate_weather_grid(
            float(args.get("lat", 0.0)),
            float(args.get("lon", 0.0)),
            start_date=args.get("start_date"),
            end_date=args.get("end_date"),
            forecast_days=int(args.get("forecast_days", 7)),
        ),
    )

    # --- OpenArcGIS Image Analyst & Raster Tools ---
    registry.register_tool(
        name="calculate_spectral_indices",
        description="Calculate NDVI, NDWI, NBR, EVI, SAVI, NDBI, MNDWI, or NDSI spectral indices from band matrices",
        parameters={
            "type": "object",
            "properties": {
                "red_band": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                "nir_band": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                "green_band": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                "blue_band": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                "swir_band": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                "index_type": {
                    "type": "string",
                    "enum": ["ndvi", "ndwi", "nbr", "evi", "savi", "ndbi", "mndwi", "ndsi"],
                    "default": "ndvi",
                },
            },
            "required": [],
        },
        handler=lambda args: calculate_spectral_indices(
            args.get("red_band"),
            args.get("nir_band"),
            args.get("green_band"),
            args.get("blue_band"),
            args.get("swir_band"),
            str(args.get("index_type", "ndvi")),
        ),
    )
    registry.register_tool(
        name="calculate_change_detection",
        description="Bi-temporal 2D raster change detection (difference, percent_change, USGS dNBR burn severity, dNDVI)",
        parameters={
            "type": "object",
            "properties": {
                "pre_grid": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                "post_grid": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                "mode": {
                    "type": "string",
                    "enum": ["difference", "percent_change", "dnbr", "dndvi"],
                    "default": "difference",
                },
                "anomaly_z_threshold": {"type": "number", "default": 2.0},
            },
            "required": ["pre_grid", "post_grid"],
        },
        handler=lambda args: calculate_change_detection(
            args.get("pre_grid", []),
            args.get("post_grid", []),
            str(args.get("mode", "difference")),
            float(args.get("anomaly_z_threshold", 2.0)),
        ),
    )
    registry.register_tool(
        name="search_stac_imagery",
        description="Search open Cloud-Optimized GeoTIFF imagery (Sentinel-2, Landsat-8/9) via live Earth Search STAC API",
        parameters={
            "type": "object",
            "properties": {
                "bbox": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "[min_lon, min_lat, max_lon, max_lat]",
                },
                "collections": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": ["sentinel-2-l2a"],
                },
                "start_date": {"type": "string", "description": "Start date YYYY-MM-DD (default: 60 days ago)"},
                "end_date": {"type": "string", "description": "End date YYYY-MM-DD (default: today UTC)"},
                "max_cloud_cover": {"type": "number", "default": 20.0},
                "limit": {"type": "integer", "default": 5},
            },
            "required": ["bbox"],
        },
        handler=lambda args: search_stac_imagery(
            args.get("bbox", [-82.45, 29.60, -82.25, 29.75]),
            args.get("collections"),
            start_date=args.get("start_date"),
            end_date=args.get("end_date"),
            max_cloud_cover=float(args.get("max_cloud_cover", 20.0)),
            limit=int(args.get("limit", 5)),
        ),
    )

    # --- OpenArcGIS Conversion & Web Publishing ---
    registry.register_tool(
        name="convert_spatial_format",
        description="Convert GeoJSON to CSV (with WKT/coordinates), KML, or plain WKT",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"type": "string", "description": "GeoJSON features or file path"},
                "target_format": {"type": "string", "enum": ["csv", "kml", "wkt"], "default": "csv"},
            },
            "required": ["geojson"],
        },
        handler=lambda args: convert_spatial_format(
            args.get("geojson", ""),
            str(args.get("target_format", "csv")),
        ),
    )
    registry.register_tool(
        name="generate_leaflet_html",
        description="Produce a standalone, interactive HTML Leaflet map embedding the spatial features",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"type": "string", "description": "GeoJSON features or file path"},
                "title": {"type": "string", "default": "OpenArcGIS Spatial Map"},
                "basemap": {"type": "string", "enum": ["positron", "dark", "osm"], "default": "positron"},
            },
            "required": ["geojson"],
        },
        handler=lambda args: generate_leaflet_html(
            args.get("geojson", ""),
            str(args.get("title", "OpenArcGIS Spatial Map")),
            str(args.get("basemap", "positron")),
        ),
    )


    # --- Live Natural Hazard Feeds ---
    bbox_schema = {
        "type": "array",
        "items": {"type": "number"},
        "description": "[min_lon, min_lat, max_lon, max_lat]",
    }
    registry.register_tool(
        name="query_earthquakes",
        description="Query the live USGS earthquake catalog (ComCat) by magnitude, time window, radius, or bbox",
        parameters={
            "type": "object",
            "properties": {
                "min_magnitude": {"type": "number", "default": 4.5},
                "days": {"type": "integer", "default": 7, "description": "Trailing window in days (1-365)"},
                "lat": {"type": "number"},
                "lon": {"type": "number"},
                "radius_km": {"type": "number", "description": "Search radius around lat/lon (default 500)"},
                "bbox": bbox_schema,
                "limit": {"type": "integer", "default": 100},
            },
        },
        handler=lambda args: query_earthquakes(
            float(args.get("min_magnitude", 4.5)),
            int(args.get("days", 7)),
            float(args["lat"]) if args.get("lat") is not None else None,
            float(args["lon"]) if args.get("lon") is not None else None,
            float(args["radius_km"]) if args.get("radius_km") is not None else None,
            args.get("bbox"),
            int(args.get("limit", 100)),
        ),
    )
    registry.register_tool(
        name="query_natural_events",
        description="Query live NASA EONET natural events (wildfires, severeStorms, volcanoes, floods, seaLakeIce, etc.)",
        parameters={
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "enum": sorted(
                        [
                            "drought", "dustHaze", "earthquakes", "floods", "landslides", "manmade",
                            "seaLakeIce", "severeStorms", "snow", "tempExtremes", "volcanoes",
                            "waterColor", "wildfires",
                        ]
                    ),
                },
                "days": {"type": "integer", "default": 30},
                "status": {"type": "string", "enum": ["open", "closed", "all"], "default": "open"},
                "bbox": bbox_schema,
                "limit": {"type": "integer", "default": 100},
            },
        },
        handler=lambda args: query_natural_events(
            args.get("category"),
            int(args.get("days", 30)),
            str(args.get("status", "open")),
            args.get("bbox"),
            int(args.get("limit", 100)),
        ),
    )

    # --- Offline Spatial Analysis ---
    registry.register_tool(
        name="calculate_solar_position",
        description="NOAA solar geometry: sun elevation, azimuth, sunrise, solar noon, sunset, and day length (UTC)",
        parameters={
            "type": "object",
            "properties": {
                "lat": {"type": "number"},
                "lon": {"type": "number"},
                "datetime_utc": {"type": "string", "description": "ISO 8601 UTC time (default: now)"},
            },
            "required": ["lat", "lon"],
        },
        handler=lambda args: calculate_solar_position(
            float(args.get("lat", 0.0)), float(args.get("lon", 0.0)), args.get("datetime_utc")
        ),
    )
    registry.register_tool(
        name="generate_voronoi_polygons",
        description="Create Thiessen/Voronoi proximity polygons for point features (metric UTM, attributes preserved)",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"type": "string", "description": "Point features GeoJSON, file path, or @layer"},
                "clip_buffer_km": {"type": "number", "default": 5.0},
            },
            "required": ["geojson"],
        },
        handler=lambda args: generate_voronoi_polygons(
            args.get("geojson", ""), float(args.get("clip_buffer_km", 5.0))
        ),
    )
    registry.register_tool(
        name="nearest_neighbor_index",
        description="Clark-Evans Average Nearest Neighbor test (ratio, z-score, p-value) for clustering vs dispersion",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"type": "string", "description": "Point features GeoJSON, file path, or @layer"},
                "study_area_sq_km": {"type": "number", "description": "Optional study area (default: convex hull)"},
            },
            "required": ["geojson"],
        },
        handler=lambda args: nearest_neighbor_index(
            args.get("geojson", ""),
            float(args["study_area_sq_km"]) if args.get("study_area_sq_km") is not None else None,
        ),
    )
    registry.register_tool(
        name="simplify_geometry",
        description="Douglas-Peucker line/polygon generalization with a metric tolerance (reports vertex reduction)",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"type": "string", "description": "Line/polygon GeoJSON, file path, or @layer"},
                "tolerance_meters": {"type": "number", "default": 50.0},
                "preserve_topology": {"type": "boolean", "default": True},
            },
            "required": ["geojson"],
        },
        handler=lambda args: simplify_geometry(
            args.get("geojson", ""),
            float(args.get("tolerance_meters", 50.0)),
            bool(args.get("preserve_topology", True)),
        ),
    )
    registry.register_tool(
        name="interpolate_points_along_line",
        description="Generate regularly spaced points every N meters along a line (feeds elevation profiles)",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"type": "string", "description": "LineString GeoJSON, file path, or @layer"},
                "interval_meters": {"type": "number", "default": 100.0},
                "max_points": {"type": "integer", "default": 2000},
            },
            "required": ["geojson"],
        },
        handler=lambda args: interpolate_points_along_line(
            args.get("geojson", ""),
            float(args.get("interval_meters", 100.0)),
            int(args.get("max_points", 2000)),
        ),
    )
    registry.register_tool(
        name="geohash_convert",
        description="Encode lat/lon to a Geohash with cell bbox, or decode a Geohash to its center and bbox",
        parameters={
            "type": "object",
            "properties": {
                "lat": {"type": "number"},
                "lon": {"type": "number"},
                "geohash": {"type": "string"},
                "precision": {"type": "integer", "default": 9},
            },
        },
        handler=lambda args: geohash_convert(
            float(args["lat"]) if args.get("lat") is not None else None,
            float(args["lon"]) if args.get("lon") is not None else None,
            args.get("geohash"),
            int(args.get("precision", 9)),
        ),
    )

    # --- Harness Spatial Layer Store Management ---
    def _list_layers_handler(_args: Dict[str, Any]) -> str:
        layers = get_default_store().list_layers()
        return json.dumps({"layer_count": len(layers), "layers": layers}, indent=2)

    def _inspect_layer_handler(args: Dict[str, Any]) -> str:
        handle = str(args.get("layer", "@last"))
        max_features = int(args.get("max_features", 5))
        try:
            return json.dumps(get_default_store().inspect_layer(handle, max_features=max_features), indent=2)
        except KeyError as exc:
            return json.dumps({"error": str(exc)})

    def _export_layer_handler(args: Dict[str, Any]) -> str:
        handle = str(args.get("layer", "@last"))
        output_path = str(args.get("output_path", "")).strip()
        if not output_path:
            return json.dumps({"error": "output_path is required."})
        store = get_default_store()
        try:
            geojson_obj = store.get_layer(handle)
        except KeyError as exc:
            return json.dumps({"error": str(exc)})

        fmt = str(args.get("format", "")).strip().lower()
        suffix = Path(output_path).suffix.lower()
        if not fmt:
            ext = suffix.lstrip(".")
            fmt = "geojson" if ext in ("geojson", "json", "") else ext
        if fmt not in _EXPORT_FORMATS:
            return json.dumps(
                {"error": f"Unsupported export format '{fmt}'. Use geojson, kml, csv, wkt, or html."}
            )
        if not suffix:
            output_path += f".{fmt}"
        elif suffix not in _EXPORT_SUFFIXES:
            return json.dumps(
                {"error": f"Refusing to write '{suffix}' files; use one of {', '.join(sorted(_EXPORT_SUFFIXES))}."}
            )
        try:
            target = safe_output_path(output_path, store.workspace_dir)
        except PathConfinementError as exc:
            return json.dumps({"error": str(exc)})

        if fmt == "geojson":
            content = json.dumps(geojson_obj, indent=2)
        elif fmt in ("csv", "kml", "wkt"):
            content = convert_spatial_format(geojson_obj, fmt)
        else:
            title = str(args.get("title", f"Humboldt Layer {handle}"))
            basemap = str(args.get("basemap", "positron"))
            content = generate_leaflet_html(geojson_obj, title=title, basemap=basemap)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return json.dumps(
            {
                "operation": "export_layer",
                "layer": handle,
                "format": fmt,
                "output_path": str(target),
                "bytes_written": len(content.encode("utf-8")),
            },
            indent=2,
        )

    def _clear_layers_handler(args: Dict[str, Any]) -> str:
        layer = args.get("layer")
        store = get_default_store()
        if layer:
            try:
                removed = store.remove_layer(str(layer))
                return json.dumps({"removed_layer": removed})
            except KeyError as exc:
                return json.dumps({"error": str(exc)})
        cleared = store.clear()
        return json.dumps({"cleared_count": cleared})

    registry.register_tool(
        name="list_layers",
        description="List all GeoJSON spatial layers stored in the session workspace (with @handles, counts, and bboxes)",
        parameters={"type": "object", "properties": {}},
        handler=_list_layers_handler,
    )
    registry.register_tool(
        name="inspect_layer",
        description="Inspect metadata, bounding box, and sample features of a stored @layer handle",
        parameters={
            "type": "object",
            "properties": {
                "layer": {"type": "string", "default": "@last", "description": "Layer handle such as '@last' or '@buffer_geometry_1'"},
                "max_features": {"type": "integer", "default": 5},
            },
        },
        handler=_inspect_layer_handler,
    )
    registry.register_tool(
        name="export_layer",
        description="Export a stored @layer to disk as GeoJSON, KML, CSV, WKT, or standalone Leaflet HTML map",
        parameters={
            "type": "object",
            "properties": {
                "layer": {"type": "string", "default": "@last", "description": "Layer handle to export"},
                "output_path": {"type": "string", "description": "Destination file path inside the workspace (relative paths resolve there); suffix must be .geojson, .json, .kml, .csv, .wkt or .html"},
                "format": {"type": "string", "enum": ["geojson", "kml", "csv", "wkt", "html"]},
                "title": {"type": "string", "default": "Humboldt Spatial Map"},
                "basemap": {"type": "string", "enum": ["positron", "dark", "osm"], "default": "positron"},
            },
            "required": ["output_path"],
        },
        handler=_export_layer_handler,
    )
    registry.register_tool(
        name="clear_layers",
        description="Remove a specific @layer or clear all layers from the session workspace",
        parameters={
            "type": "object",
            "properties": {
                "layer": {"type": "string", "description": "Optional @layer handle to remove; omit to clear all"},
            },
        },
        handler=_clear_layers_handler,
    )

    # --- Extended GIS, Hydrology, Geostatistics & Environmental Feeds (v0.5.0) ---
    registry.register_tool(
        name="filter_features",
        description="Filter vector features by attribute predicate (eq, ne, gt, gte, lt, lte, contains, in, exists), geometry type, and/or WGS84 bbox",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"type": "string", "description": "GeoJSON features, file path, or @layer"},
                "field": {"type": "string", "description": "Optional attribute property name to test"},
                "operator": {
                    "type": "string",
                    "enum": ["eq", "ne", "gt", "gte", "lt", "lte", "contains", "in", "exists", "not_exists"],
                    "default": "eq",
                },
                "value": {"description": "Comparison value (number, string, boolean, or array for 'in')"},
                "geometry_type": {"type": "string", "description": "Optional Shapely geometry type (Point, LineString, Polygon, etc.)"},
                "bbox": bbox_schema,
            },
            "required": ["geojson"],
        },
        handler=lambda args: filter_features(
            args.get("geojson", ""),
            args.get("field"),
            str(args.get("operator", "eq")),
            args.get("value"),
            args.get("geometry_type"),
            args.get("bbox"),
        ),
    )
    registry.register_tool(
        name="validate_and_repair_geometries",
        description="Inspect OGC topology validity (is_valid_reason) and repair self-intersections/rings with make_valid",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"type": "string", "description": "GeoJSON features, file path, or @layer"},
                "repair": {"type": "boolean", "default": True},
                "explode_collections": {"type": "boolean", "default": False},
            },
            "required": ["geojson"],
        },
        handler=lambda args: validate_and_repair_geometries(
            args.get("geojson", ""),
            bool(args.get("repair", True)),
            bool(args.get("explode_collections", False)),
        ),
    )
    registry.register_tool(
        name="aggregate_points_in_polygons",
        description="Summarize point counts, WGS84 area density (points/km²), and optional numeric stats inside polygons",
        parameters={
            "type": "object",
            "properties": {
                "polygons_geojson": {"type": "string", "description": "Polygon/MultiPolygon features, file path, or @layer"},
                "points_geojson": {"type": "string", "description": "Point features, file path, or @layer"},
                "value_field": {"type": "string", "description": "Optional numeric point attribute field to aggregate"},
                "keep_empty": {"type": "boolean", "default": True},
            },
            "required": ["polygons_geojson", "points_geojson"],
        },
        handler=lambda args: aggregate_points_in_polygons(
            args.get("polygons_geojson", ""),
            args.get("points_geojson", ""),
            args.get("value_field"),
            bool(args.get("keep_empty", True)),
        ),
    )
    registry.register_tool(
        name="compute_distance_matrix",
        description="WGS84 ellipsoidal k-nearest origin-destination distance matrix, bearings, and connecting spider LineStrings",
        parameters={
            "type": "object",
            "properties": {
                "origins_geojson": {"type": "string", "description": "Origin GeoJSON features, file path, or @layer"},
                "destinations_geojson": {"type": "string", "description": "Optional destination features (omit for self-distance matrix)"},
                "k_nearest": {"type": "integer", "default": 1},
                "max_distance_km": {"type": "number", "description": "Optional maximum distance filter in km"},
                "origin_id_field": {"type": "string"},
                "destination_id_field": {"type": "string"},
            },
            "required": ["origins_geojson"],
        },
        handler=lambda args: compute_distance_matrix(
            args.get("origins_geojson", ""),
            args.get("destinations_geojson"),
            int(args.get("k_nearest", 1)),
            float(args["max_distance_km"]) if args.get("max_distance_km") is not None else None,
            args.get("origin_id_field"),
            args.get("destination_id_field"),
        ),
    )
    registry.register_tool(
        name="generate_concave_hull_and_tin",
        description="Compute UTM concave hull polygons, Delaunay TIN triangles, or polygon Pole of Inaccessibility centers",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"type": "string", "description": "GeoJSON features, file path, or @layer"},
                "mode": {
                    "type": "string",
                    "enum": ["concave_hull", "delaunay_tin", "pole_of_inaccessibility"],
                    "default": "concave_hull",
                },
                "ratio": {"type": "number", "default": 0.3, "description": "Concave hull detail ratio (0=tightest, 1=convex hull)"},
                "tolerance_meters": {"type": "number", "default": 10.0, "description": "Precision tolerance for Pole of Inaccessibility"},
            },
            "required": ["geojson"],
        },
        handler=lambda args: generate_concave_hull_and_tin(
            args.get("geojson", ""),
            str(args.get("mode", "concave_hull")),
            float(args.get("ratio", 0.3)),
            float(args.get("tolerance_meters", 10.0)),
        ),
    )
    registry.register_tool(
        name="calculate_geodesic_destination",
        description="Direct geodesic problem on WGS84: origin + forward azimuth + distance (m) -> destination coordinate and arc",
        parameters={
            "type": "object",
            "properties": {
                "lat": {"type": "number"},
                "lon": {"type": "number"},
                "azimuth_deg": {"type": "number", "description": "Forward azimuth in degrees clockwise from North"},
                "distance_meters": {"type": "number", "description": "Distance along ellipsoid in meters"},
                "num_arc_points": {"type": "integer", "default": 24},
            },
            "required": ["lat", "lon", "azimuth_deg", "distance_meters"],
        },
        handler=lambda args: calculate_geodesic_destination(
            float(args.get("lat", 0.0)),
            float(args.get("lon", 0.0)),
            float(args.get("azimuth_deg", 0.0)),
            float(args.get("distance_meters", 0.0)),
            int(args.get("num_arc_points", 24)),
        ),
    )
    registry.register_tool(
        name="slippy_tile_convert",
        description="Convert between WGS84 lat/lon, Web Mercator Slippy XYZ tiles, Bing Quadkeys, and tile coverage GeoJSON grids",
        parameters={
            "type": "object",
            "properties": {
                "lat": {"type": "number"},
                "lon": {"type": "number"},
                "zoom": {"type": "integer", "default": 14},
                "x": {"type": "integer"},
                "y": {"type": "integer"},
                "quadkey": {"type": "string"},
                "bbox": bbox_schema,
            },
        },
        handler=lambda args: slippy_tile_convert(
            float(args["lat"]) if args.get("lat") is not None else None,
            float(args["lon"]) if args.get("lon") is not None else None,
            int(args.get("zoom", 14)),
            int(args["x"]) if args.get("x") is not None else None,
            int(args["y"]) if args.get("y") is not None else None,
            args.get("quadkey"),
            args.get("bbox"),
        ),
    )
    registry.register_tool(
        name="hot_spot_analysis_getis_ord",
        description="Ord & Getis (1995) Gi* local hot spot and cold spot statistical cluster mapping (90/95/99% confidence)",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"type": "string", "description": "Features with numerical values, file path, or @layer"},
                "value_field": {"type": "string", "description": "Numeric attribute field to evaluate"},
                "distance_threshold_km": {"type": "number", "description": "Optional neighborhood radius in km"},
                "weight_type": {"type": "string", "enum": ["fixed", "inverse_distance"], "default": "fixed"},
            },
            "required": ["geojson", "value_field"],
        },
        handler=lambda args: hot_spot_analysis_getis_ord(
            args.get("geojson", ""),
            str(args.get("value_field", "")),
            float(args["distance_threshold_km"]) if args.get("distance_threshold_km") is not None else None,
            str(args.get("weight_type", "fixed")),
        ),
    )
    registry.register_tool(
        name="idw_spatial_interpolation",
        description="Inverse Distance Weighted (IDW) spatial surface interpolation grid with Leave-One-Out Cross-Validation (LOOCV)",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"type": "string", "description": "Sample observation features, file path, or @layer"},
                "value_field": {"type": "string", "description": "Numeric attribute field to interpolate"},
                "power": {"type": "number", "default": 2.0},
                "grid_size": {"type": "integer", "default": 15},
                "k_neighbors": {"type": "integer", "default": 12},
            },
            "required": ["geojson", "value_field"],
        },
        handler=lambda args: idw_spatial_interpolation(
            args.get("geojson", ""),
            str(args.get("value_field", "")),
            float(args.get("power", 2.0)),
            int(args.get("grid_size", 15)),
            int(args.get("k_neighbors", 12)),
        ),
    )
    registry.register_tool(
        name="spatial_regression_ols",
        description="Ordinary Least Squares (OLS) regression with t-tests, VIF multicollinearity, Jarque-Bera, AICc, and residual Moran's I",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"type": "string", "description": "Features with dependent & independent fields, file path, or @layer"},
                "dependent_field": {"type": "string"},
                "independent_fields": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of numeric predictor attribute names",
                },
                "distance_threshold_km": {"type": "number", "description": "Optional distance threshold for residual Moran's I"},
            },
            "required": ["geojson", "dependent_field", "independent_fields"],
        },
        handler=lambda args: spatial_regression_ols(
            args.get("geojson", ""),
            str(args.get("dependent_field", "")),
            args.get("independent_fields", []),
            float(args["distance_threshold_km"]) if args.get("distance_threshold_km") is not None else None,
        ),
    )
    registry.register_tool(
        name="fetch_elevation_grid",
        description="Fetch a real Copernicus DEM 90m elevation grid matrix across a bbox from Open-Meteo",
        parameters={
            "type": "object",
            "properties": {
                "bbox": bbox_schema,
                "rows": {"type": "integer", "default": 7, "description": "Grid rows (3-10)"},
                "cols": {"type": "integer", "default": 7, "description": "Grid columns (3-10)"},
            },
            "required": ["bbox"],
        },
        handler=lambda args: fetch_elevation_grid(
            args.get("bbox", []),
            int(args.get("rows", 7)),
            int(args.get("cols", 7)),
        ),
    )
    registry.register_tool(
        name="analyze_terrain_hydrology",
        description="D8 flow direction/accumulation, Topographic Wetness Index (TWI), TRI, TPI, and Zevenbergen-Thorne curvature",
        parameters={
            "type": "object",
            "properties": {
                "elevation_grid": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "number"}},
                    "description": "2D matrix of elevation values (>=3x3)",
                },
                "cell_size_meters": {"type": "number", "default": 30.0},
                "stream_threshold": {"type": "integer", "description": "Optional minimum contributing cell threshold"},
            },
            "required": ["elevation_grid"],
        },
        handler=lambda args: analyze_terrain_hydrology(
            args.get("elevation_grid", []),
            float(args.get("cell_size_meters", 30.0)),
            int(args["stream_threshold"]) if args.get("stream_threshold") is not None else None,
        ),
    )
    registry.register_tool(
        name="calculate_line_of_sight",
        description="Curvature- & refraction-corrected terrain Line of Sight visibility analysis along WGS84 geodesic",
        parameters={
            "type": "object",
            "properties": {
                "start_lat": {"type": "number"},
                "start_lon": {"type": "number"},
                "end_lat": {"type": "number"},
                "end_lon": {"type": "number"},
                "observer_height_m": {"type": "number", "default": 2.0},
                "target_height_m": {"type": "number", "default": 2.0},
                "sample_points": {"type": "integer", "default": 25},
                "elevations_m": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Optional pre-sampled elevation profile (runs offline when supplied)",
                },
            },
            "required": ["start_lat", "start_lon", "end_lat", "end_lon"],
        },
        handler=lambda args: calculate_line_of_sight(
            float(args.get("start_lat", 0.0)),
            float(args.get("start_lon", 0.0)),
            float(args.get("end_lat", 0.0)),
            float(args.get("end_lon", 0.0)),
            float(args.get("observer_height_m", 2.0)),
            float(args.get("target_height_m", 2.0)),
            int(args.get("sample_points", 25)),
            args.get("elevations_m"),
        ),
    )
    registry.register_tool(
        name="calculate_route_matrix",
        description="Origin-Destination street network travel time (minutes) and distance (km) matrix via live OSRM Table API",
        parameters={
            "type": "object",
            "properties": {
                "locations": {
                    "description": "List of [lat, lon] waypoints (2-25) or GeoJSON/@layer string",
                },
                "profile": {"type": "string", "enum": ["driving", "walking", "cycling"], "default": "driving"},
                "source_indices": {"type": "array", "items": {"type": "integer"}},
                "destination_indices": {"type": "array", "items": {"type": "integer"}},
            },
            "required": ["locations"],
        },
        handler=lambda args: calculate_route_matrix(
            args.get("locations", []),
            str(args.get("profile", "driving")),
            args.get("source_indices"),
            args.get("destination_indices"),
        ),
    )
    registry.register_tool(
        name="query_air_quality",
        description="Query live Copernicus CAMS air quality (PM2.5, PM10, NO2, O3, SO2, CO, UV, European/US AQI, WHO checks)",
        parameters={
            "type": "object",
            "properties": {
                "lat": {"type": "number"},
                "lon": {"type": "number"},
                "forecast_days": {"type": "integer", "default": 3},
            },
            "required": ["lat", "lon"],
        },
        handler=lambda args: query_air_quality(
            float(args.get("lat", 0.0)),
            float(args.get("lon", 0.0)),
            int(args.get("forecast_days", 3)),
        ),
    )
    registry.register_tool(
        name="query_watershed_flood_discharge",
        description="Query live Open-Meteo GloFAS v4 watershed river discharge observations and flood ensemble forecast (m³/s)",
        parameters={
            "type": "object",
            "properties": {
                "lat": {"type": "number"},
                "lon": {"type": "number"},
                "past_days": {"type": "integer", "default": 7},
                "forecast_days": {"type": "integer", "default": 7},
            },
            "required": ["lat", "lon"],
        },
        handler=lambda args: query_watershed_flood_discharge(
            float(args.get("lat", 0.0)),
            float(args.get("lon", 0.0)),
            int(args.get("past_days", 7)),
            int(args.get("forecast_days", 7)),
        ),
    )
    registry.register_tool(
        name="local_morans_i_lisa",
        description="Compute Anselin Local Moran's I (LISA) HH/LL hot-cold clusters and HL/LH outliers",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"description": "GeoJSON FeatureCollection or @layer handle"},
                "value_field": {"type": "string"},
                "distance_threshold_km": {"type": "number"},
                "k_neighbors": {"type": "integer"},
                "permutations": {"type": "integer", "default": 999},
                "significance_level": {"type": "number", "default": 0.05},
                "random_seed": {"type": "integer", "default": 42},
            },
            "required": ["geojson", "value_field"],
        },
        handler=lambda args: local_morans_i_lisa(
            args.get("geojson", ""),
            str(args.get("value_field", "")),
            float(args["distance_threshold_km"]) if args.get("distance_threshold_km") is not None else None,
            int(args["k_neighbors"]) if args.get("k_neighbors") is not None else None,
            int(args.get("permutations", 999)),
            float(args.get("significance_level", 0.05)),
            int(args.get("random_seed", 42)),
        ),
    )
    registry.register_tool(
        name="classify_choropleth_breaks",
        description="Classify values via Fisher-Jenks natural breaks, Quantile, Equal Interval, Std, or Head-Tail",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"description": "GeoJSON FeatureCollection or @layer handle"},
                "value_field": {"type": "string"},
                "method": {"type": "string", "enum": ["fisher_jenks", "jenks", "quantile", "equal_interval", "std_mean", "head_tail"], "default": "fisher_jenks"},
                "num_classes": {"type": "integer", "default": 5},
            },
            "required": ["geojson", "value_field"],
        },
        handler=lambda args: classify_choropleth_breaks(
            args.get("geojson", ""),
            str(args.get("value_field", "")),
            str(args.get("method", "fisher_jenks")),
            int(args.get("num_classes", 5)),
        ),
    )
    registry.register_tool(
        name="ripleys_k_function",
        description="Compute Ripley's K(d), Besag L(d)-d, and CSR simulation envelopes for point patterns",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"description": "Point GeoJSON or @layer handle"},
                "distances_km": {"type": "array", "items": {"type": "number"}},
                "num_steps": {"type": "integer", "default": 10},
                "max_distance_km": {"type": "number"},
                "study_area_sq_km": {"type": "number"},
                "permutations": {"type": "integer", "default": 99},
                "random_seed": {"type": "integer", "default": 42},
            },
            "required": ["geojson"],
        },
        handler=lambda args: ripleys_k_function(
            args.get("geojson", ""),
            args.get("distances_km"),
            int(args.get("num_steps", 10)),
            float(args["max_distance_km"]) if args.get("max_distance_km") is not None else None,
            float(args["study_area_sq_km"]) if args.get("study_area_sq_km") is not None else None,
            int(args.get("permutations", 99)),
            int(args.get("random_seed", 42)),
        ),
    )
    registry.register_tool(
        name="build_spatial_weights_contiguity",
        description="Build libpysal-style spatial weights (Queen, Rook, KNN, DistanceBand) and connectivity diagnostics",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"description": "GeoJSON FeatureCollection or @layer handle"},
                "criterion": {"type": "string", "enum": ["queen", "rook", "knn", "distance_band"], "default": "queen"},
                "k_neighbors": {"type": "integer"},
                "distance_threshold_km": {"type": "number"},
                "tolerance_km": {"type": "number", "default": 0.05},
            },
            "required": ["geojson"],
        },
        handler=lambda args: build_spatial_weights_contiguity(
            args.get("geojson", ""),
            str(args.get("criterion", "queen")),
            int(args["k_neighbors"]) if args.get("k_neighbors") is not None else None,
            float(args["distance_threshold_km"]) if args.get("distance_threshold_km") is not None else None,
            float(args.get("tolerance_km", 0.05)),
        ),
    )
    registry.register_tool(
        name="spatial_clustering_kmeans",
        description="Partition spatial features into k spatially coherent clusters via weighted k-means++",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"description": "GeoJSON FeatureCollection or @layer handle"},
                "n_clusters": {"type": "integer", "default": 5},
                "value_fields": {"type": "array", "items": {"type": "string"}},
                "spatial_weight": {"type": "number", "default": 1.0},
                "random_seed": {"type": "integer", "default": 42},
                "max_iter": {"type": "integer", "default": 100},
            },
            "required": ["geojson"],
        },
        handler=lambda args: spatial_clustering_kmeans(
            args.get("geojson", ""),
            int(args.get("n_clusters", 5)),
            args.get("value_fields"),
            float(args.get("spatial_weight", 1.0)),
            int(args.get("random_seed", 42)),
            int(args.get("max_iter", 100)),
        ),
    )
    registry.register_tool(
        name="generate_multi_ring_buffer",
        description="Create concentric non-overlapping multi-ring proximity buffers around geometries",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"description": "GeoJSON or @layer handle"},
                "distances_km": {"type": "array", "items": {"type": "number"}},
                "dissolve": {"type": "boolean", "default": True},
            },
            "required": ["geojson", "distances_km"],
        },
        handler=lambda args: generate_multi_ring_buffer(
            args.get("geojson", ""),
            args.get("distances_km", []),
            bool(args.get("dissolve", True)),
        ),
    )
    registry.register_tool(
        name="smooth_and_densify_geometry",
        description="Apply Chaikin corner-cutting spline smoothing or metric ST_Segmentize densification",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"description": "Line/Polygon GeoJSON or @layer handle"},
                "operation": {"type": "string", "enum": ["chaikin", "densify", "both"], "default": "chaikin"},
                "iterations": {"type": "integer", "default": 2},
                "max_segment_km": {"type": "number", "default": 1.0},
            },
            "required": ["geojson"],
        },
        handler=lambda args: smooth_and_densify_geometry(
            args.get("geojson", ""),
            str(args.get("operation", "chaikin")),
            int(args.get("iterations", 2)),
            float(args.get("max_segment_km", 1.0)),
        ),
    )
    registry.register_tool(
        name="slice_and_chunk_line",
        description="Slice LineStrings by geodesic distance or split into fixed-length chunks along WGS84",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"description": "Line/Polygon GeoJSON or @layer handle"},
                "start_km": {"type": "number", "default": 0.0},
                "stop_km": {"type": "number"},
                "chunk_length_km": {"type": "number"},
            },
            "required": ["geojson"],
        },
        handler=lambda args: slice_and_chunk_line(
            args.get("geojson", ""),
            float(args.get("start_km", 0.0)),
            float(args["stop_km"]) if args.get("stop_km") is not None else None,
            float(args["chunk_length_km"]) if args.get("chunk_length_km") is not None else None,
        ),
    )
    registry.register_tool(
        name="topology_ops_explode_and_polygonize",
        description="Run Turf/PostGIS topology operations: explode vertices, detect self-kinks, polygonize, or line_merge",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"description": "GeoJSON or @layer handle"},
                "operation": {"type": "string", "enum": ["explode", "kinks", "polygonize", "line_merge"], "default": "explode"},
            },
            "required": ["geojson"],
        },
        handler=lambda args: topology_ops_explode_and_polygonize(
            args.get("geojson", ""),
            str(args.get("operation", "explode")),
        ),
    )
    registry.register_tool(
        name="analyze_gps_trajectory",
        description="Compute MovingPandas-style GPS speed, bearing, sinuosity, and dwell stop detections",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"description": "Timestamped Point collection or LineString GeoJSON / @layer"},
                "timestamp_field": {"type": "string", "default": "timestamp"},
                "stop_radius_m": {"type": "number", "default": 50.0},
                "min_stop_duration_sec": {"type": "number", "default": 120.0},
            },
            "required": ["geojson"],
        },
        handler=lambda args: analyze_gps_trajectory(
            args.get("geojson", ""),
            str(args.get("timestamp_field", "timestamp")),
            float(args.get("stop_radius_m", 50.0)),
            float(args.get("min_stop_duration_sec", 120.0)),
        ),
    )
    registry.register_tool(
        name="analyze_spatial_network_graph",
        description="Compute OSMnx-style street graph topology, circuity, Brandes centrality, and shortest path",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"description": "LineString street/network GeoJSON or @layer handle"},
                "origin": {"type": "array", "items": {"type": "number"}, "description": "Optional [lon, lat]"},
                "destination": {"type": "array", "items": {"type": "number"}, "description": "Optional [lon, lat]"},
                "weight_field": {"type": "string"},
                "snap_tolerance_m": {"type": "number", "default": 5.0},
            },
            "required": ["geojson"],
        },
        handler=lambda args: analyze_spatial_network_graph(
            args.get("geojson", ""),
            args.get("origin"),
            args.get("destination"),
            args.get("weight_field"),
            float(args.get("snap_tolerance_m", 5.0)),
        ),
    )
    registry.register_tool(
        name="spatial_suitability_mcda",
        description="Rank spatial sites using Weighted Linear Combination Multi-Criteria Decision Analysis (MCDA)",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"description": "GeoJSON FeatureCollection or @layer handle"},
                "criteria": {"type": "array", "items": {"type": "string"}},
                "weights": {"type": "array", "items": {"type": "number"}},
                "benefit_flags": {"type": "array", "items": {"type": "boolean"}},
                "top_k": {"type": "integer"},
            },
            "required": ["geojson", "criteria"],
        },
        handler=lambda args: spatial_suitability_mcda(
            args.get("geojson", ""),
            args.get("criteria", []),
            args.get("weights"),
            args.get("benefit_flags"),
            int(args["top_k"]) if args.get("top_k") is not None else None,
        ),
    )
    registry.register_tool(
        name="fill_depressions_and_delineate_watersheds",
        description="Fill DEM sinks via Barnes 2014 Priority-Flood, compute Strahler order, and delineate watersheds",
        parameters={
            "type": "object",
            "properties": {
                "elevation_grid": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                "cell_size_meters": {"type": "number"},
                "pour_points": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}},
                "stream_threshold": {"type": "integer", "default": 5},
            },
            "required": ["elevation_grid", "cell_size_meters"],
        },
        handler=lambda args: fill_depressions_and_delineate_watersheds(
            args.get("elevation_grid", []),
            float(args.get("cell_size_meters", 30.0)),
            args.get("pour_points"),
            int(args.get("stream_threshold", 5)),
        ),
    )
    registry.register_tool(
        name="generate_contour_isolines",
        description="Extract GeoJSON contour isolines from a georeferenced 2D grid via Marching Squares",
        parameters={
            "type": "object",
            "properties": {
                "grid_values": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                "origin_lon": {"type": "number"},
                "origin_lat": {"type": "number"},
                "cell_size_deg": {"type": "number"},
                "interval": {"type": "number"},
                "base_level": {"type": "number", "default": 0.0},
            },
            "required": ["grid_values", "origin_lon", "origin_lat", "cell_size_deg", "interval"],
        },
        handler=lambda args: generate_contour_isolines(
            args.get("grid_values", []),
            float(args.get("origin_lon", 0.0)),
            float(args.get("origin_lat", 0.0)),
            float(args.get("cell_size_deg", 0.001)),
            float(args.get("interval", 10.0)),
            float(args.get("base_level", 0.0)),
        ),
    )
    registry.register_tool(
        name="calculate_raster_zonal_stats",
        description="Compute zonal statistics (count, min, max, mean, median, std, sum) inside polygons",
        parameters={
            "type": "object",
            "properties": {
                "geojson": {"description": "Polygon GeoJSON or @layer handle"},
                "raster_grid": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                "origin_lon": {"type": "number"},
                "origin_lat": {"type": "number"},
                "cell_size_deg": {"type": "number"},
                "nodata": {"type": "number"},
            },
            "required": ["geojson", "raster_grid", "origin_lon", "origin_lat", "cell_size_deg"],
        },
        handler=lambda args: calculate_raster_zonal_stats(
            args.get("geojson", ""),
            args.get("raster_grid", []),
            float(args.get("origin_lon", 0.0)),
            float(args.get("origin_lat", 0.0)),
            float(args.get("cell_size_deg", 0.001)),
            float(args["nodata"]) if args.get("nodata") is not None else None,
        ),
    )
    registry.register_tool(
        name="calculate_viewshed_grid",
        description="Compute GRASS-style binary DEM viewshed visibility mask with Earth curvature and refraction",
        parameters={
            "type": "object",
            "properties": {
                "elevation_grid": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                "cell_size_meters": {"type": "number"},
                "observer_row": {"type": "integer"},
                "observer_col": {"type": "integer"},
                "observer_height_m": {"type": "number", "default": 1.7},
                "target_height_m": {"type": "number", "default": 0.0},
                "radius_cells": {"type": "integer"},
            },
            "required": ["elevation_grid", "cell_size_meters", "observer_row", "observer_col"],
        },
        handler=lambda args: calculate_viewshed_grid(
            args.get("elevation_grid", []),
            float(args.get("cell_size_meters", 30.0)),
            int(args.get("observer_row", 0)),
            int(args.get("observer_col", 0)),
            float(args.get("observer_height_m", 1.7)),
            float(args.get("target_height_m", 0.0)),
            int(args["radius_cells"]) if args.get("radius_cells") is not None else None,
        ),
    )
    registry.register_tool(
        name="plus_code_convert",
        description="Encode lat/lon into Google Open Location Code (Plus Code) or decode a Plus Code cell",
        parameters={
            "type": "object",
            "properties": {
                "operation": {"type": "string", "enum": ["encode", "decode"], "default": "encode"},
                "latitude": {"type": "number"},
                "longitude": {"type": "number"},
                "code": {"type": "string"},
                "code_length": {"type": "integer", "default": 10},
            },
            "required": [],
        },
        handler=lambda args: plus_code_convert(
            str(args.get("operation", "encode")),
            float(args["latitude"]) if args.get("latitude") is not None else None,
            float(args["longitude"]) if args.get("longitude") is not None else None,
            args.get("code"),
            int(args.get("code_length", 10)),
        ),
    )
    registry.register_tool(
        name="convert_ecef_and_enu",
        description="Transform 3D coordinates between WGS84 Geodetic, ECEF (EPSG:4978), and Local Tangent ENU",
        parameters={
            "type": "object",
            "properties": {
                "operation": {"type": "string", "enum": ["geodetic_to_ecef", "ecef_to_geodetic", "geodetic_to_enu", "enu_to_geodetic"], "default": "geodetic_to_ecef"},
                "points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                "ref_lat": {"type": "number"},
                "ref_lon": {"type": "number"},
                "ref_alt_m": {"type": "number", "default": 0.0},
            },
            "required": ["points"],
        },
        handler=lambda args: convert_ecef_and_enu(
            str(args.get("operation", "geodetic_to_ecef")),
            args.get("points"),
            float(args["ref_lat"]) if args.get("ref_lat") is not None else None,
            float(args["ref_lon"]) if args.get("ref_lon") is not None else None,
            float(args.get("ref_alt_m", 0.0)),
        ),
    )

    register_attribute_tools(registry)
    register_geometry_design_tools(registry)
    register_raster_analysis_tools(registry)
    register_landscape_metrics_tools(registry)
    register_geostatistics_tools(registry)
    register_spatial_relationships_tools(registry)
    register_planetary_grid_tools(registry)
    register_live_context_tools(registry)
    register_live_environment_tools(registry)
    register_workflow_tools(registry)
    register_urban_carto_tools(registry)
    register_rs_timeseries_tools(registry)
    register_live_space_geo_tools(registry)
    register_open_data_tools(registry)
    register_vector_cartography_tools(registry)
    register_analysis_extras_tools(registry)
    register_geoprocessing_pro_tools(registry)
    register_remote_sensing_pro_tools(registry)
    register_spectral_tools(registry)
    register_ml_tools(registry)
    register_gslr_raster_tools(registry)
    register_civic_overlay_tools(registry)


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
        except Exception as exc:
            logging.warning("Failed to load plugin module '%s': %s", module_name, exc)
