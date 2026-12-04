"""Centralized tool registry and plugin loader for GeoAI agents."""

from __future__ import annotations

import importlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from conversion_tools import (
    convert_spatial_format,
    generate_leaflet_html,
)
from dd2dms import convert_dd_to_dms
from distance import calculate_distance
from file_loaders import fetch_geo_boundaries, load_csv, load_geojson, load_kml
from geocode import geocode_locations, reverse_geocode_coordinates
from geodesy_tools import (
    calculate_azimuth_bearing,
    calculate_geodesic_destination,
    calculate_geodesic_geometry,
    detect_optimal_utm,
    reproject_geometry,
    slippy_tile_convert,
)
from hazard_tools import query_earthquakes, query_natural_events
from layer_store import LayerStore, get_default_store, is_geojson_layer_payload
from spatial_analysis_tools import (
    calculate_solar_position,
    generate_voronoi_polygons,
    geohash_convert,
    interpolate_points_along_line,
    nearest_neighbor_index,
    simplify_geometry,
)
from network_routing import (
    calculate_route,
    calculate_route_matrix,
    generate_isochrone,
)
from osm_harvesting import (
    query_air_quality,
    query_climate_weather_grid,
    query_osm_features,
    query_watershed_flood_discharge,
)
from raster_tools import (
    calculate_change_detection,
    calculate_spectral_indices,
    search_stac_imagery,
)
from spatial_stats import (
    directional_distribution_ellipse,
    hot_spot_analysis_getis_ord,
    idw_spatial_interpolation,
    kernel_density_estimation,
    spatial_autocorrelation_morans_i,
    spatial_clustering_dbscan,
    spatial_regression_ols,
)
from terrain_tools import (
    analyze_terrain_hydrology,
    calculate_line_of_sight,
    calculate_slope_aspect_hillshade,
    elevation_transect_profile,
    fetch_elevation_grid,
)
from vector_tools import (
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


@dataclass
class ToolDefinition:
    """Definition for an OpenAI/MCP callable geospatial tool."""

    name: str
    description: str
    parameters: Dict[str, Any]
    handler: ToolHandler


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
    ) -> None:
        self._tools[name] = ToolDefinition(
            name=name,
            description=description,
            parameters=parameters,
            handler=handler,
        )

    def list_tool_names(self) -> List[str]:
        return list(self._tools.keys())

    def get_tool(self, tool_name: str) -> Optional[ToolDefinition]:
        return self._tools.get(tool_name)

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
        parsed = parse_tool_args(raw_args)
        requested_save_as = save_as or parsed.get("save_as")
        try:
            output = tool.handler(parsed)
        except Exception as exc:  # noqa: BLE001 - report and continue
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
        except json.JSONDecodeError:
            return {}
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
        try:
            geojson_obj = get_default_store().get_layer(handle)
        except KeyError as exc:
            return json.dumps({"error": str(exc)})

        fmt = str(args.get("format", "")).strip().lower()
        target = Path(output_path)
        if not fmt:
            ext = target.suffix.lower().lstrip(".")
            fmt = "geojson" if ext in ("geojson", "json", "") else ext

        target.parent.mkdir(parents=True, exist_ok=True)
        if fmt == "geojson":
            content = json.dumps(geojson_obj, indent=2)
        elif fmt in ("csv", "kml", "wkt"):
            content = convert_spatial_format(geojson_obj, fmt)
        elif fmt == "html":
            title = str(args.get("title", f"Humboldt Layer {handle}"))
            basemap = str(args.get("basemap", "positron"))
            content = generate_leaflet_html(geojson_obj, title=title, basemap=basemap)
        else:
            return json.dumps(
                {"error": f"Unsupported export format '{fmt}'. Use geojson, kml, csv, wkt, or html."}
            )
        target.write_text(content, encoding="utf-8")
        return json.dumps(
            {
                "operation": "export_layer",
                "layer": handle,
                "format": fmt,
                "output_path": str(target.resolve()),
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
                "output_path": {"type": "string", "description": "Destination file path"},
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
        except Exception as exc:  # noqa: BLE001
            logging.warning("Failed to load plugin module '%s': %s", module_name, exc)
