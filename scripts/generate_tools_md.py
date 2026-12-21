"""Generate (or verify) TOOLS.md, assets/tools-catalog.json, and assets/tools-catalog.js
directly from tool_registry.create_registry().

Usage:
    python scripts/generate_tools_md.py          # write TOOLS.md + web JSON/JS catalogs, fix stated counts
    python scripts/generate_tools_md.py --check  # exit 1 if any generated artifact or stated
                                                 # version / tool count (README, web pages, pyproject) is stale
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from humboldt_geoai.geoai_version import read_pyproject_version
from scripts import doc_facts
from humboldt_geoai.tool_categories import CATEGORIES, CATEGORY_ORDER
from humboldt_geoai.tool_registry import ToolDefinition, create_registry

CATEGORY_DESCRIPTIONS: Dict[str, str] = {
    "Core GIS & Data I/O": "Geocoding, coordinate formatting, great-circle distance, GeoJSON/KML/CSV parsing, and geoBoundaries country/admin polygon harvesting.",
    "Vector Geoprocessing": "UTM-projected buffers, concentric multi-ring proximity bands, Chaikin spline smoothing & ST_Segmentize densification, geodesic line slicing/chunking, explode/kinks/polygonize topology ops, boolean overlays, STRtree joins, clips, dissolves, attribute/bbox filters, OGC topology repair, aggregation, OD spider matrices, concave hulls, Delaunay TINs, Poles of Inaccessibility, and grids.",
    "Geodesy & Projections": "Optimal WGS84 UTM zone detection, PROJ/EPSG reprojection, ellipsoidal area/length, forward/reverse azimuths, direct geodesic solver, Slippy XYZ / Quadkey tiles, Google Open Location Code (Plus Codes), and Space Geodesy WGS84 ECEF (EPSG:4978) / Local Tangent ENU transformations.",
    "Spatial Statistics": "PySAL-style Local Moran's I (LISA HH/LL/HL/LH), Fisher-Jenks optimal choropleth breaks (with Quantile/Equal/Std/Head-Tail), Ripley's K(d)/L(d)-d CSR envelopes, Queen/Rook/KNN/DistanceBand contiguity weights, weighted k-means++ clustering, Global Moran's I, directional ellipses, KDE, DBSCAN, Getis-Ord Gi*, IDW + LOOCV, OLS regression, and Multi-Criteria Decision Analysis (MCDA).",
    "Surface & Terrain": "Horn 1981 slope/aspect/hillshade, live DEM elevation profiles and grids, ESRI D8 flow hydrology, Barnes 2014 Priority-Flood depression filling & Strahler watersheds, Marching Squares contour isolines, TWI/TRI/TPI/curvature morphometry, curved-Earth Line of Sight, and binary DEM viewshed masks.",
    "Network Analysis": "Live OSRM street-network turn-by-turn routing, OD duration/distance matrices, modal travel-time catchments, MovingPandas-style GPS trajectory speed/bearing/stop detection, and OSMnx-style street graph circuity, Brandes centrality, and Dijkstra routing.",
    "Open Data Harvesting": "Live OpenStreetMap Overpass queries, Open-Meteo weather/climate grids, Copernicus CAMS air quality with WHO thresholds, and GloFAS river flood discharge.",
    "Raster & Earth Observation": "Earth Search STAC imagery discovery, 8 spectral indices (NDVI, NDWI, NBR, EVI, SAVI, NDBI, MNDWI, NDSI), bi-temporal change / USGS dNBR burn severity, and polygon raster zonal statistics.",
    "Conversion & Publishing": "GeoJSON conversion to CSV/WKT/KML and self-contained XSS-hardened Leaflet HTML map generation.",
    "Live Natural Hazards": "Real-time USGS ComCat earthquake feeds and NASA EONET v3 global natural event tracking.",
    "Live Environment & Climate": "Keyless live Open-Meteo ERA5 historical weather, NASA POWER climatology, Open-Meteo marine waves, NOAA SWPC space weather/aurora, NWS active alerts, USGS streamgauges, and NOAA CO-OPS tides.",
    "Live Context & Open Data": "Keyless live GBIF biodiversity occurrences, Wikipedia nearby articles, OpenSky/adsb.lol live aircraft, World Bank country indicators, and US Census geographies.",
    "Offline Spatial Analysis": "Zero-network NOAA solar geometry, UTM Voronoi polygons, Clark-Evans nearest neighbor tests, Douglas-Peucker simplification, line sampling, and Geohash encoding.",
    "Spatial Harness Layer Management": "Inspect, list, export, and clear GeoJSON layers stored under lightweight @layer and @last session/workspace handles.",
}

BROWSER_PLAYGROUND_TOOLS = {
    "geocode_locations",
    "calculate_distance",
    "convert_dd_to_dms",
    "fetch_geo_boundaries",
    "detect_optimal_utm",
    "query_climate_weather_grid",
    "elevation_transect_profile",
    "query_iss_position_and_passes",
    "query_earthquakes",
}

TOP_SIX_TOOLS = [
    "geocode_locations",
    "aggregate_points_in_polygons",
    "hot_spot_analysis_getis_ord",
    "analyze_terrain_hydrology",
    "calculate_route_matrix",
    "search_stac_imagery",
]

NEEDS_INTERNET = {
    "geocode_locations",
    "reverse_geocode_coordinates",
    "fetch_geo_boundaries",
    "elevation_transect_profile",
    "fetch_elevation_grid",
    "calculate_route",
    "calculate_route_matrix",
    "query_osm_features",
    "query_arcgis_featureserver",
    "query_census_tiger_boundaries",
    "query_climate_weather_grid",
    "query_air_quality",
    "query_watershed_flood_discharge",
    "search_stac_imagery",
    "query_earthquakes",
    "query_natural_events",
    "query_gbif_occurrences",
    "query_wikipedia_nearby",
    "query_live_aircraft",
    "query_world_bank_indicator",
    "query_us_census_geography",
    "query_historical_weather",
    "query_nasa_power_climatology",
    "query_marine_conditions",
    "query_space_weather_aurora",
    "query_nws_alerts",
    "query_usgs_streamgauges",
    "query_tide_predictions",
    "query_iss_position_and_passes",
    "query_overpass_landuse_summary",
    "query_inaturalist_observations",
    "query_country_profile",
    "query_fema_disaster_declarations",
    "query_usgs_point_elevation",
}

# Real landmark coordinates geocoded via OpenStreetMap Nominatim:
# - Strasbourg Cathedral: 48.5818885, 7.7510521
# - Gare de Strasbourg:   48.5852933, 7.7339249
# - Mont Sainte-Odile:    48.4374580, 7.4044908
EXAMPLES: Dict[str, Dict[str, Any]] = {
    "query_arcgis_featureserver": {
        "prompt": "Query public-access parks from the TPL ParkServe ArcGIS MapServer with coded-value domain decoding.",
        "args": {
            "layer_url": "https://server7.tplgis.org/arcgis7/rest/services/ParkServe/ParkServe_ProdNew/MapServer/2",
            "bbox": [-97.8, 30.22, -97.7, 30.32],
            "max_records": 50,
            "decode_domains": True,
        },
    },
    "query_census_tiger_boundaries": {
        "prompt": "Fetch 2020 Census ZCTA5 polygons with POP100 population for the Austin-Round Rock-San Marcos MSA (CBSA 12420).",
        "args": {
            "layer": "zcta5",
            "cbsa_code": "12420",
            "max_records": 150,
        },
    },
    "compute_per_capita_overlay": {
        "prompt": "Compute dissolved Open Access park acres per 1,000 residents across ZCTA5 zones in equal-area EPSG:5070.",
        "args": {
            "zones_geojson": (
                '{"type":"FeatureCollection","features":[{"type":"Feature",'
                '"properties":{"ZCTA5":"78704","POP100":49197,"AREALAND":22717602},'
                '"geometry":{"type":"Polygon","coordinates":[[[-97.80,30.21],[-97.73,30.21],'
                '[-97.73,30.27],[-97.80,30.27],[-97.80,30.21]]]}}]}'
            ),
            "overlay_geojson": (
                '{"type":"FeatureCollection","features":[{"type":"Feature",'
                '"properties":{"park_name":"Zilker Metro Park","park_access_label":"Open Access"},'
                '"geometry":{"type":"Polygon","coordinates":[[[-97.78,30.26],[-97.76,30.26],'
                '[-97.76,30.27],[-97.78,30.27],[-97.78,30.26]]]}}]}'
            ),
            "id_field": "ZCTA5",
            "pop_field": "POP100",
            "name_field": "park_name",
            "filter_field": "park_access_label",
            "filter_values": ["Open Access"],
            "equal_area_epsg": 5070,
            "min_pop": 500,
        },
    },
    "spectral_indices": {
        "prompt": "Compute NDVI and the tasseled cap components for this Landsat band sample.",
        "args": {"data": "blue,green,red,nir,swir1,swir2\n0.05,0.06,0.04,0.40,0.20,0.08"},
    },
    "principal_components": {
        "prompt": "Run a principal component analysis on these two correlated features.",
        "args": {"data": "a,b\n1,2\n2,1\n3,3\n4,2\n5,4"},
    },
    "assess_classification": {
        "prompt": "Build the confusion matrix and accuracy metrics for these reference/prediction pairs.",
        "args": {"data": "ref,pred\nforest,forest\nforest,water\nwater,water\nwater,water\nfield,field\nfield,forest"},
    },
    "fit_linear_regression": {
        "prompt": "Fit an OLS regression of y on x1 and x2 for this sample table.",
        "args": {"data": "x1,x2,y\n1,1,3\n2,1,4\n3,2,6\n4,2,7\n5,3,9\n6,3,10"},
    },
    "train_random_forest": {
        "prompt": "Train a random forest on this labelled sample and report out-of-bag accuracy and variable importance.",
        "args": {"data": "f1,f2,label\n0.0,0.0,a\n0.1,0.1,a\n0.2,0.2,a\n0.3,0.0,a\n0.4,0.1,a\n0.5,0.2,a\n0.6,0.0,a\n0.7,0.1,a\n0.8,0.2,a\n0.9,0.0,a\n5.0,5.0,b\n5.1,5.1,b\n5.2,5.2,b\n5.3,5.0,b\n5.4,5.1,b\n5.5,5.2,b\n5.6,5.0,b\n5.7,5.1,b\n5.8,5.2,b\n5.9,5.0,b", "n_trees": 15},
    },
    "cross_validate": {
        "prompt": "Cross-validate a k-NN classifier on this labelled sample with 4 folds.",
        "args": {"data": "f1,f2,label\n0.0,0.0,a\n0.1,0.1,a\n0.2,0.2,a\n0.3,0.0,a\n0.4,0.1,a\n0.5,0.2,a\n0.6,0.0,a\n0.7,0.1,a\n0.8,0.2,a\n0.9,0.0,a\n5.0,5.0,b\n5.1,5.1,b\n5.2,5.2,b\n5.3,5.0,b\n5.4,5.1,b\n5.5,5.2,b\n5.6,5.0,b\n5.7,5.1,b\n5.8,5.2,b\n5.9,5.0,b", "folds": 4},
    },
    "spatial_cross_validate": {
        "prompt": "Run spatial block cross-validation on this gridded labelled sample.",
        "args": {"data": "x,y,f1,label\n0,0,0,a\n0,0,10,b\n0,1,0,a\n0,1,10,b\n1,0,0,a\n1,0,10,b\n1,1,0,a\n1,1,10,b\n2,0,0,a\n2,0,10,b\n2,1,0,a\n2,1,10,b\n3,0,0,a\n3,0,10,b\n3,1,0,a\n3,1,10,b", "folds": 2, "strategy": "block_continuous"},
    },
    "apply_convolution": {
        "prompt": "Apply a 3x3 mean convolution filter to this grid.",
        "args": {"grid": "1,2,3\n4,5,6\n7,8,9", "kernel": "mean"},
    },
    "terrain_parameters": {
        "prompt": "Summarize slope and aspect for this elevation grid with 1 m cells.",
        "args": {"grid": "3,2,1\n3,2,1\n3,2,1", "cellsize": 1.0},
    },
    "zonal_statistics": {
        "prompt": "Compute per-zone statistics of the value grid grouped by the zone grid.",
        "args": {"values": "1,2\n3,4", "zones": "1,1\n2,2"},
    },
    "lidar_metrics": {
        "prompt": "Compute per-cell lidar height metrics for these x,y,z points with 10 m cells.",
        "args": {"points": "x,y,z\n0,0,1\n1,1,3\n2,2,2\n15,15,9", "cellsize": 10},
    },
    "geocode_locations": {
        "prompt": "Geocode Strasbourg Cathedral and Gare de Strasbourg.",
        "args": {"locations": "Strasbourg Cathedral; Gare de Strasbourg"},
    },
    "reverse_geocode_coordinates": {
        "prompt": "What address is at 48.5818885, 7.7510521?",
        "args": {"coordinates": "48.5818885,7.7510521"},
    },
    "convert_dd_to_dms": {
        "prompt": "Convert 48.5818885, 7.7510521 to degrees-minutes-seconds.",
        "args": {"coordinates": "48.5818885,7.7510521"},
    },
    "calculate_distance": {
        "prompt": "Compute the distance between Gare de Strasbourg (48.5852933, 7.7339249) and Strasbourg Cathedral (48.5818885, 7.7510521).",
        "args": {"coordinates": "48.5852933,7.7339249,48.5818885,7.7510521"},
    },
    "load_geojson": {
        "prompt": "Load the coordinates from examples/strasbourg_tram_stops.geojson into a table.",
        "args": {"geojson": "examples/strasbourg_tram_stops.geojson"},
    },
    "load_kml": {
        "prompt": "Parse this KML placemark for Strasbourg Cathedral into a coordinate table.",
        "args": {
            "kml": "<kml><Document><Placemark><name>Strasbourg Cathedral</name><Point><coordinates>7.7510521,48.5818885,0</coordinates></Point></Placemark></Document></kml>"
        },
    },
    "load_csv": {
        "prompt": "Parse the CSV coordinates in examples/args/load_csv_strasbourg.json.",
        "args_file": "examples/args/load_csv_strasbourg.json",
    },
    "fetch_geo_boundaries": {
        "prompt": "Fetch the national ADM0 political boundary for France (FRA).",
        "args": {"iso": "FRA", "adm": "ADM0"},
    },
    "buffer_geometry": {
        "prompt": "Create a 500-meter buffer around every tram stop in examples/strasbourg_tram_stops.geojson.",
        "args": {"geojson": "examples/strasbourg_tram_stops.geojson", "distance_meters": 500},
    },
    "spatial_overlay": {
        "prompt": "Intersect the Strasbourg walking route with the 1 km Cathedral buffer.",
        "args": {
            "layer_a": "examples/strasbourg_cathedral_1km.geojson",
            "layer_b": "examples/strasbourg_station_to_cathedral_route.geojson",
            "operation": "intersection",
        },
    },
    "spatial_join": {
        "prompt": "Join tram stops in examples/strasbourg_tram_stops.geojson that fall within the 1 km Cathedral buffer.",
        "args": {
            "target_geojson": "examples/strasbourg_tram_stops.geojson",
            "join_geojson": "examples/strasbourg_cathedral_1km.geojson",
            "predicate": "within",
        },
    },
    "clip_features": {
        "prompt": "Clip examples/strasbourg_tram_stops.geojson to the 1 km Strasbourg Cathedral buffer.",
        "args": {
            "input_geojson": "examples/strasbourg_tram_stops.geojson",
            "clip_mask": "examples/strasbourg_cathedral_1km.geojson",
        },
    },
    "dissolve_features": {
        "prompt": "Dissolve all tram stop features in examples/strasbourg_tram_stops.geojson by network.",
        "args": {
            "geojson": "examples/strasbourg_tram_stops.geojson",
            "attribute_field": "network:short",
        },
    },
    "convex_hull_and_bbox": {
        "prompt": "Compute the convex hull and bounding boxes for examples/strasbourg_tram_stops.geojson.",
        "args": {"geojson": "examples/strasbourg_tram_stops.geojson"},
    },
    "generate_tessellation": {
        "prompt": "Generate a 1 km hexagonal grid covering central Strasbourg.",
        "args": {"bbox": [7.72, 48.56, 7.78, 48.60], "shape_type": "hexagon", "cell_size_km": 1.0},
    },
    "detect_optimal_utm": {
        "prompt": "What is the optimal WGS84 UTM zone EPSG code for Strasbourg Cathedral (48.5818885, 7.7510521)?",
        "args": {"latitude": 48.5818885, "longitude": 7.7510521},
    },
    "reproject_geometry": {
        "prompt": "Reproject examples/strasbourg_cathedral_1km.geojson from EPSG:4326 to UTM Zone 32N (EPSG:32632).",
        "args": {
            "geojson": "examples/strasbourg_cathedral_1km.geojson",
            "src_epsg": "EPSG:4326",
            "dst_epsg": "EPSG:32632",
        },
    },
    "calculate_geodesic_geometry": {
        "prompt": "Calculate the WGS84 ellipsoidal area and perimeter of examples/strasbourg_cathedral_1km.geojson.",
        "args": {"geojson": "examples/strasbourg_cathedral_1km.geojson"},
    },
    "calculate_azimuth_bearing": {
        "prompt": "Compute the forward azimuth, bearing, and geodesic distance from Gare de Strasbourg to Strasbourg Cathedral.",
        "args": {
            "lat1": 48.5852933,
            "lon1": 7.7339249,
            "lat2": 48.5818885,
            "lon2": 7.7510521,
        },
    },
    "spatial_autocorrelation_morans_i": {
        "prompt": "Test whether earthquake magnitudes in examples/usgs_earthquakes_m45_30d.geojson are spatially clustered using Global Moran's I.",
        "args": {
            "geojson": "examples/usgs_earthquakes_m45_30d.geojson",
            "value_field": "magnitude",
        },
    },
    "directional_distribution_ellipse": {
        "prompt": "Compute the mean center and standard deviational ellipse for examples/strasbourg_tram_stops.geojson.",
        "args": {"geojson": "examples/strasbourg_tram_stops.geojson", "confidence_level": 0.68},
    },
    "kernel_density_estimation": {
        "prompt": "Estimate the kernel density surface and peak hotspot for examples/strasbourg_tram_stops.geojson.",
        "args": {"geojson": "examples/strasbourg_tram_stops.geojson", "bandwidth_km": 1.0, "grid_size": 30},
    },
    "spatial_clustering_dbscan": {
        "prompt": "Cluster tram stops in examples/strasbourg_tram_stops.geojson using DBSCAN with a 0.5 km radius.",
        "args": {"geojson": "examples/strasbourg_tram_stops.geojson", "eps_km": 0.5, "min_samples": 3},
    },
    "calculate_slope_aspect_hillshade": {
        "prompt": "Compute slope, circular aspect, and hillshade from the Vosges elevation grid in examples/args/slope_vosges_grid.json.",
        "args_file": "examples/args/slope_vosges_grid.json",
    },
    "elevation_transect_profile": {
        "prompt": "Fetch the elevation profile from Gare de Strasbourg to Strasbourg Cathedral.",
        "args": {"coordinates": [[48.5852933, 7.7339249], [48.5818885, 7.7510521]]},
    },
    "calculate_route": {
        "prompt": "Find the walking route from Gare de Strasbourg to Strasbourg Cathedral.",
        "args": {
            "start_lat": 48.5852933,
            "start_lon": 7.7339249,
            "end_lat": 48.5818885,
            "end_lon": 7.7510521,
            "profile": "walking",
        },
    },
    "generate_isochrone": {
        "prompt": "Generate 5, 10, and 15 minute walking catchment rings around Strasbourg Cathedral.",
        "args": {
            "lat": 48.5818885,
            "lon": 7.7510521,
            "intervals_minutes": [5, 10, 15],
            "profile": "walking",
        },
    },
    "query_osm_features": {
        "prompt": "Find tram stops within 3 km of Strasbourg Cathedral.",
        "args": {
            "amenity_or_tag": "railway=tram_stop",
            "lat": 48.5818885,
            "lon": 7.7510521,
            "radius_meters": 3000,
            "limit": 25,
        },
    },
    "query_climate_weather_grid": {
        "prompt": "Get a 7-day weather forecast for Strasbourg Cathedral (48.5818885, 7.7510521).",
        "args": {"lat": 48.5818885, "lon": 7.7510521, "forecast_days": 7},
    },
    "calculate_spectral_indices": {
        "prompt": "Compute NDVI from my Red and NIR reflectance band matrices.",
        "note": (
            "Requires your own 2D numeric reflectance arrays (`red_band`, `nir_band`, plus optional "
            "`green_band`/`blue_band`/`swir_band`). Pass them via `--args-file my_bands.json` "
            "with `{\"red_band\": [[...]], \"nir_band\": [[...]], \"index_type\": \"ndvi\"}`."
        ),
    },
    "search_stac_imagery": {
        "prompt": "Search recent Sentinel-2 L2A imagery over Strasbourg with <= 20% cloud cover.",
        "args": {"bbox": [7.72, 48.56, 7.78, 48.60], "max_cloud_cover": 20.0, "limit": 5},
    },
    "convert_spatial_format": {
        "prompt": "Convert examples/strasbourg_tram_stops.geojson to CSV.",
        "args": {"geojson": "examples/strasbourg_tram_stops.geojson", "target_format": "csv"},
    },
    "generate_leaflet_html": {
        "prompt": "Generate a standalone Leaflet HTML map for examples/strasbourg_tram_stops.geojson.",
        "args": {
            "geojson": "examples/strasbourg_tram_stops.geojson",
            "title": "Strasbourg Tram Stops",
            "basemap": "positron",
        },
    },
    "query_earthquakes": {
        "prompt": "Query global M4.5+ earthquakes from the past 7 days.",
        "args": {"min_magnitude": 4.5, "days": 7, "limit": 50},
    },
    "query_natural_events": {
        "prompt": "List active wildfires from NASA EONET over the last 30 days.",
        "args": {"category": "wildfires", "days": 30, "status": "open", "limit": 25},
    },
    "calculate_solar_position": {
        "prompt": "What are the solar elevation, azimuth, sunrise, and sunset times at Strasbourg Cathedral?",
        "args": {"lat": 48.5818885, "lon": 7.7510521, "datetime_utc": "2026-06-21T11:30:00Z"},
    },
    "generate_voronoi_polygons": {
        "prompt": "Create Thiessen/Voronoi service-area polygons around examples/strasbourg_tram_stops.geojson.",
        "args": {"geojson": "examples/strasbourg_tram_stops.geojson", "clip_buffer_km": 2.0},
    },
    "nearest_neighbor_index": {
        "prompt": "Test whether tram stops in examples/strasbourg_tram_stops.geojson are clustered or dispersed.",
        "args": {"geojson": "examples/strasbourg_tram_stops.geojson"},
    },
    "simplify_geometry": {
        "prompt": "Simplify examples/strasbourg_station_to_cathedral_route.geojson using a 25-meter tolerance.",
        "args": {
            "geojson": "examples/strasbourg_station_to_cathedral_route.geojson",
            "tolerance_meters": 25.0,
        },
    },
    "interpolate_points_along_line": {
        "prompt": "Sample points every 200 meters along examples/strasbourg_station_to_cathedral_route.geojson.",
        "args": {
            "geojson": "examples/strasbourg_station_to_cathedral_route.geojson",
            "interval_meters": 200.0,
        },
    },
    "geohash_convert": {
        "prompt": "Encode Strasbourg Cathedral (48.5818885, 7.7510521) as a 9-character Geohash.",
        "args": {"lat": 48.5818885, "lon": 7.7510521, "precision": 9},
    },
    "list_layers": {
        "prompt": "List all spatial layers currently saved in my workspace.",
        "note": (
            "Harness workspace command (reads stored `@layer` handles; run after saving a layer with "
            "`--save-as` or in chat/MCP mode): `geoai --workspace ./.geoai_layers layers`"
        ),
    },
    "inspect_layer": {
        "prompt": "Inspect the metadata and first 5 features of @last.",
        "note": (
            "Harness workspace command (inspects an existing `@layer` or `@last` saved via "
            "`--workspace` / `--save-as`): `geoai --workspace ./.geoai_layers run-tool inspect_layer --arg \"layer=@last\"`"
        ),
    },
    "export_layer": {
        "prompt": "Export @last to an interactive HTML map at map.html.",
        "note": (
            "Harness workspace command (writes a previously stored `@layer` or `@last` to disk): "
            "`geoai --workspace ./.geoai_layers run-tool export_layer --arg \"layer=@last\" --arg \"output_path=map.html\"`"
        ),
    },
    "clear_layers": {
        "prompt": "Clear all saved layers from the workspace.",
        "note": (
            "Harness workspace command (removes stored `@layer` handles): "
            "`geoai --workspace ./.geoai_layers layers --clear`"
        ),
    },
    "filter_features": {
        "prompt": "Filter earthquakes in examples/usgs_earthquakes_m45_30d.geojson with magnitude >= 5.5.",
        "args": {
            "geojson": "examples/usgs_earthquakes_m45_30d.geojson",
            "field": "magnitude",
            "operator": "gte",
            "value": 5.5,
        },
    },
    "validate_and_repair_geometries": {
        "prompt": "Validate OGC topology and repair any invalid geometries in examples/strasbourg_cathedral_1km.geojson.",
        "args": {"geojson": "examples/strasbourg_cathedral_1km.geojson", "repair": True},
    },
    "aggregate_points_in_polygons": {
        "prompt": "Count Strasbourg tram stops falling inside the 1 km Cathedral buffer and compute point density.",
        "args": {
            "polygons_geojson": "examples/strasbourg_cathedral_1km.geojson",
            "points_geojson": "examples/strasbourg_tram_stops.geojson",
        },
    },
    "compute_distance_matrix": {
        "prompt": "Find the nearest neighbor distance (WGS84 meters) for each Strasbourg tram stop.",
        "args": {"origins_geojson": "examples/strasbourg_tram_stops.geojson", "k_nearest": 1},
    },
    "generate_concave_hull_and_tin": {
        "prompt": "Compute a tight concave hull polygon enclosing examples/strasbourg_tram_stops.geojson.",
        "args": {"geojson": "examples/strasbourg_tram_stops.geojson", "mode": "concave_hull", "ratio": 0.3},
    },
    "calculate_geodesic_destination": {
        "prompt": "Find the destination 5 km due East (90 deg) from Strasbourg Cathedral on WGS84.",
        "args": {"lat": 48.5818885, "lon": 7.7510521, "azimuth_deg": 90.0, "distance_meters": 5000.0},
    },
    "slippy_tile_convert": {
        "prompt": "Get the Web Mercator Slippy z/x/y tile and Bing quadkey for Strasbourg Cathedral at zoom 14.",
        "args": {"lat": 48.5818885, "lon": 7.7510521, "zoom": 14},
    },
    "hot_spot_analysis_getis_ord": {
        "prompt": "Run Getis-Ord Gi* hot spot analysis on earthquake magnitudes in examples/usgs_earthquakes_m45_30d.geojson.",
        "args": {"geojson": "examples/usgs_earthquakes_m45_30d.geojson", "value_field": "magnitude"},
    },
    "idw_spatial_interpolation": {
        "prompt": "Interpolate a continuous magnitude surface over examples/usgs_earthquakes_m45_30d.geojson using IDW.",
        "args": {"geojson": "examples/usgs_earthquakes_m45_30d.geojson", "value_field": "magnitude", "grid_size": 10},
    },
    "spatial_regression_ols": {
        "prompt": "Model earthquake magnitude from depth_km and significance using spatial OLS regression.",
        "args": {
            "geojson": "examples/usgs_earthquakes_m45_30d.geojson",
            "dependent_field": "magnitude",
            "independent_fields": ["depth_km", "significance"],
        },
    },
    "fetch_elevation_grid": {
        "prompt": "Fetch a 5x5 Copernicus DEM elevation matrix over Mont Sainte-Odile in the Vosges.",
        "args": {"bbox": [7.39, 48.43, 7.42, 48.45], "rows": 5, "cols": 5},
    },
    "analyze_terrain_hydrology": {
        "prompt": "Compute D8 flow accumulation, TWI, TRI, TPI, and curvature on examples/args/slope_vosges_grid.json.",
        "args_file": "examples/args/slope_vosges_grid.json",
    },
    "calculate_line_of_sight": {
        "prompt": "Check terrain Line of Sight visibility across the Vosges elevation transect in examples/args/los_vosges_transect.json.",
        "args_file": "examples/args/los_vosges_transect.json",
    },
    "calculate_route_matrix": {
        "prompt": "Compute walking travel times and distances between Gare de Strasbourg, Cathedral, and central Strasbourg.",
        "args": {
            "locations": [[48.5852933, 7.7339249], [48.5818885, 7.7510521], [48.5734, 7.7521]],
            "profile": "walking",
        },
    },
    "calculate_change_detection": {
        "prompt": "Compute USGS dNBR burn severity or dNDVI change statistics between pre and post raster grids.",
        "note": (
            "Requires two identically shaped 2D numeric matrices (`pre_grid`, `post_grid`). Pass them via "
            "`--args-file change.json` with `{\"pre_grid\": [[...]], \"post_grid\": [[...]], \"mode\": \"dnbr\"}`."
        ),
    },
    "query_air_quality": {
        "prompt": "Query live Copernicus CAMS air quality (PM2.5, NO2, European/US AQI) for Strasbourg.",
        "args": {"lat": 48.5818885, "lon": 7.7510521, "forecast_days": 3},
    },
    "query_watershed_flood_discharge": {
        "prompt": "Check live GloFAS river discharge and 7-day flood forecast near Strasbourg.",
        "args": {"lat": 48.5818885, "lon": 7.7510521, "past_days": 7, "forecast_days": 7},
    },
    "local_morans_i_lisa": {
        "prompt": "Identify HH/LL hot-cold clusters and HL/LH spatial outliers of Strasbourg tram density.",
        "args": {
            "geojson": "examples/strasbourg_hex_grid_1km.geojson",
            "value_field": "point_count",
            "k_neighbors": 6,
            "permutations": 199,
        },
    },
    "classify_choropleth_breaks": {
        "prompt": "Classify Strasbourg 1 km hex tram counts using Fisher-Jenks optimal natural breaks.",
        "args": {
            "geojson": "examples/strasbourg_hex_grid_1km.geojson",
            "value_field": "point_count",
            "method": "fisher_jenks",
            "num_classes": 4,
        },
    },
    "ripleys_k_function": {
        "prompt": "Evaluate multi-scale clustering vs dispersion of Strasbourg tram stops using Ripley's K and L(d)-d.",
        "args": {"geojson": "examples/strasbourg_tram_stops.geojson", "num_steps": 6, "permutations": 19},
    },
    "build_spatial_weights_contiguity": {
        "prompt": "Construct a Queen contiguity spatial weights graph over the Strasbourg 1 km hexagonal grid.",
        "args": {"geojson": "examples/strasbourg_hex_grid_1km.geojson", "criterion": "queen"},
    },
    "spatial_clustering_kmeans": {
        "prompt": "Partition Strasbourg tram stops into 4 spatially balanced service zones with k-means++.",
        "args": {"geojson": "examples/strasbourg_tram_stops.geojson", "n_clusters": 4},
    },
    "generate_multi_ring_buffer": {
        "prompt": "Build dissolved 0.5 km and 1.0 km concentric transit coverage rings around Strasbourg tram stops.",
        "args": {"geojson": "examples/strasbourg_tram_stops.geojson", "distances_km": [0.5, 1.0], "dissolve": True},
    },
    "smooth_and_densify_geometry": {
        "prompt": "Smooth the Gare de Strasbourg to Cathedral walking route with Chaikin corner cutting.",
        "args": {
            "geojson": "examples/strasbourg_station_to_cathedral_route.geojson",
            "operation": "chaikin",
            "iterations": 2,
        },
    },
    "slice_and_chunk_line": {
        "prompt": "Split the Strasbourg walking route into equal 0.5 km geodesic segments along WGS84.",
        "args": {"geojson": "examples/strasbourg_station_to_cathedral_route.geojson", "chunk_length_km": 0.5},
    },
    "topology_ops_explode_and_polygonize": {
        "prompt": "Explode all vertices along the Gare de Strasbourg to Cathedral route with ring and vertex indices.",
        "args": {"geojson": "examples/strasbourg_station_to_cathedral_route.geojson", "operation": "explode"},
    },
    "analyze_gps_trajectory": {
        "prompt": "Analyze chronological displacement, speed, bearing, and stops along a timestamped GeoJSON point track.",
        "args": {
            "geojson": "examples/usgs_earthquakes_m45_30d.geojson",
            "timestamp_field": "time_utc",
            "stop_radius_m": 50000.0,
            "min_stop_duration_sec": 60.0,
        },
    },
    "analyze_spatial_network_graph": {
        "prompt": "Extract network graph nodes, edges, circuity, Brandes hub centrality, and path topology.",
        "args": {
            "geojson": "examples/strasbourg_station_to_cathedral_route.geojson",
            "origin": [7.7339249, 48.5852933],
            "destination": [7.7510521, 48.5818885],
        },
    },
    "spatial_suitability_mcda": {
        "prompt": "Rank global earthquake events by weighted MCDA hazard severity using examples/args/mcda_usgs_hazard.json.",
        "args_file": "examples/args/mcda_usgs_hazard.json",
    },
    "fill_depressions_and_delineate_watersheds": {
        "prompt": "Run Barnes Priority-Flood sink filling, Strahler order, and D8 watersheds on examples/args/slope_vosges_grid.json.",
        "args_file": "examples/args/slope_vosges_grid.json",
    },
    "generate_contour_isolines": {
        "prompt": "Extract 25 m elevation contour isolines over Mont Sainte-Odile from examples/args/contours_vosges_grid.json.",
        "args_file": "examples/args/contours_vosges_grid.json",
    },
    "calculate_raster_zonal_stats": {
        "prompt": "Compute zonal elevation statistics inside the summit sector polygon from examples/args/zonal_vosges_stats.json.",
        "args_file": "examples/args/zonal_vosges_stats.json",
    },
    "calculate_viewshed_grid": {
        "prompt": "Calculate the curvature-corrected binary viewshed from Mont Sainte-Odile summit in examples/args/viewshed_vosges_grid.json.",
        "args_file": "examples/args/viewshed_vosges_grid.json",
    },
    "plus_code_convert": {
        "prompt": "Encode Strasbourg Cathedral coordinates into a Google Open Location Code (Plus Code).",
        "args": {"operation": "encode", "latitude": 48.5818885, "longitude": 7.7510521, "code_length": 10},
    },
    "convert_ecef_and_enu": {
        "prompt": "Convert Strasbourg Cathedral into Local Tangent East-North-Up coordinates relative to Gare de Strasbourg.",
        "args": {
            "operation": "geodetic_to_enu",
            "points": [[7.7510521, 48.5818885, 144.0]],
            "ref_lat": 48.5852933,
            "ref_lon": 7.7339249,
            "ref_alt_m": 143.0,
        },
    },
    "summarize_attributes": {
        "prompt": "Summarize USGS earthquake magnitudes grouped by magnitude type, sorted by event count.",
        "args": {
            "geojson": "examples/usgs_earthquakes_m45_30d.geojson",
            "fields": ["magnitude", "depth_km"],
            "group_by": "magnitude_type",
            "sort_groups_by": "count",
        },
    },
    "calculate_field": {
        "prompt": "Compute tram stop density per square kilometer across Strasbourg hex bins using geodesic polygon area.",
        "args": {
            "geojson": "examples/strasbourg_hex_grid_1km.geojson",
            "expression": "point_count / _area_km2",
            "output_field": "stops_per_km2",
        },
    },
    "attribute_join": {
        "prompt": "Join tram hub tier classifications onto Strasbourg tram stops by stop name.",
        "args_file": "examples/args/attribute_join_strasbourg.json",
    },
    "calculate_shape_metrics": {
        "prompt": "Compute geodesic area, perimeter, Polsby-Popper compactness, Reock, and elongation for Strasbourg hex cells.",
        "args": {"geojson": "examples/strasbourg_hex_grid_1km.geojson"},
    },
    "generate_sampling_locations": {
        "prompt": "Generate 30 reproducible stratified random survey points inside Strasbourg 1 km hex cells.",
        "args": {
            "geojson": "examples/strasbourg_hex_grid_1km.geojson",
            "n_points": 30,
            "method": "stratified",
            "seed": 42,
        },
    },
    "find_nearest_features": {
        "prompt": "Find the 3 nearest tram stops to Strasbourg Cathedral with geodesic distances and connector lines.",
        "args": {
            "input_geojson": "examples/strasbourg_cathedral_1km.geojson",
            "near_geojson": "examples/strasbourg_tram_stops.geojson",
            "k_nearest": 3,
        },
    },
    "raster_focal_statistics": {
        "prompt": "Compute a 3x3 circular focal mean filter over the Mont Sainte-Odile elevation grid.",
        "args_file": "examples/args/focal_vosges_grid.json",
    },
    "raster_reclassify": {
        "prompt": "Reclassify Mont Sainte-Odile elevations into 4 equal-interval elevation bands with class areas.",
        "args_file": "examples/args/reclass_vosges_grid.json",
    },
    "raster_map_algebra": {
        "prompt": "Create a binary high-elevation mask (>= 700 m) across Mont Sainte-Odile using raster map algebra.",
        "args_file": "examples/args/algebra_vosges_grid.json",
    },
    "calculate_landscape_metrics": {
        "prompt": "Compute FRAGSTATS patch, edge, Shannon diversity, and contagion metrics for Kilimanjaro elevation zones.",
        "args_file": "examples/args/landscape_kilimanjaro_classes.json",
    },
    "calculate_least_cost_path": {
        "prompt": "Compute the Tobler hiking-time least-cost path to the Mont Sainte-Odile summit.",
        "args_file": "examples/args/lcp_vosges_tobler.json",
    },
    "ordinary_kriging_interpolation": {
        "prompt": "Fit an empirical variogram and run ordinary kriging over Kilimanjaro elevation samples.",
        "args_file": "examples/args/kriging_kilimanjaro_samples.json",
    },
    "geographically_weighted_regression": {
        "prompt": "Run Geographically Weighted Regression of earthquake magnitude vs depth across regional Japan-Korea events.",
        "args_file": "examples/args/gwr_japan_quakes.json",
    },
    "spatial_autocorrelation_gearys_c": {
        "prompt": "Test global Geary's C spatial autocorrelation of tram stop counts across Strasbourg hex cells.",
        "args": {
            "geojson": "examples/strasbourg_hex_grid_1km.geojson",
            "value_field": "point_count",
            "weights": "queen",
            "permutations": 99,
            "seed": 42,
        },
    },
    "planetary_geodesy": {
        "prompt": "Calculate geodesic distance and azimuth on Mars between Olympus Mons and Spirit crater coordinates.",
        "args": {
            "body": "mars",
            "operation": "distance",
            "coordinates": [[18.65, -133.8, -14.6, 175.5]],
        },
    },
    "grid_reference_convert": {
        "prompt": "Convert Strasbourg Cathedral coordinates to a 1-meter precision MGRS grid reference.",
        "args": {
            "system": "mgrs",
            "operation": "encode",
            "latitude": 48.5818885,
            "longitude": 7.7510521,
            "precision": 5,
        },
    },
    "query_gbif_occurrences": {
        "prompt": "Show recent cougar (Puma concolor) sightings from GBIF between 2020 and 2022 in the western US box.",
        "args": {"scientific_name": "Puma concolor", "bbox": [-120, 30, -100, 45], "year": "2020,2022", "limit": 20},
    },
    "query_wikipedia_nearby": {
        "prompt": "Find Wikipedia articles within 1 km of Strasbourg Cathedral with short article extracts.",
        "args": {"lat": 48.5846, "lon": 7.7507, "radius_m": 1000, "limit": 10, "language": "en", "include_extracts": True},
    },
    "query_live_aircraft": {
        "prompt": "Show live ADS-B aircraft currently flying over the Upper Rhine region.",
        "args": {"bbox": [7.0, 47.0, 9.0, 49.0], "limit": 50},
    },
    "query_world_bank_indicator": {
        "prompt": "Fetch World Bank total population (SP.POP.TOTL) for all countries in 2022 ready for attribute_join.",
        "args": {"indicator": "SP.POP.TOTL", "countries": "all", "year": "2022", "limit": 400},
    },
    "query_us_census_geography": {
        "prompt": "Look up US Census state, county, tract, and block group GEOIDs for Austin, Texas.",
        "args": {"lat": 30.2672, "lon": -97.7431},
    },
    "query_historical_weather": {
        "prompt": "Fetch ERA5 daily historical weather summary for Austin, Texas during the first week of June 2024.",
        "args": {"lat": 30.2672, "lon": -97.7431, "start_date": "2024-06-01", "end_date": "2024-06-07"},
    },
    "query_nasa_power_climatology": {
        "prompt": "Fetch NASA POWER monthly solar irradiance, temperature, rainfall, and wind climatology for Austin, TX.",
        "args": {"lat": 30.2672, "lon": -97.7431, "community": "RE"},
    },
    "query_marine_conditions": {
        "prompt": "Fetch live marine wave height, swell, and sea surface temperature offshore of San Francisco.",
        "args": {"lat": 37.75, "lon": -122.75, "days": 2},
    },
    "query_space_weather_aurora": {
        "prompt": "Check NOAA SWPC planetary Kp index and OVATION aurora visibility probability for Fairbanks, Alaska.",
        "args": {"lat": 64.84, "lon": -147.72},
    },
    "query_nws_alerts": {
        "prompt": "Fetch active NOAA/NWS severe weather alerts and forecast-zone polygons for Texas.",
        "args": {"state": "TX", "limit": 10},
    },
    "query_usgs_streamgauges": {
        "prompt": "Query live USGS instantaneous stream gauge discharge readings around Austin, Texas.",
        "args": {"bbox": [-98.0, 30.0, -97.5, 30.5]},
    },
    "query_tide_predictions": {
        "prompt": "Fetch 2-day NOAA CO-OPS high/low tide predictions for the nearest station to San Francisco.",
        "args": {"lat": 37.806, "lon": -122.465, "days": 2},
    },
    "run_spatial_pipeline": {
        "prompt": "Execute a 3-step spatial pipeline loading Strasbourg tram stops, filtering Place de l'Homme de Fer, and buffering 500 m.",
        "args_file": "examples/args/pipeline_strasbourg_stops.json",
    },
    "validate_geojson_schema": {
        "prompt": "Validate Strasbourg tram stops GeoJSON against RFC 7946 winding order, WGS84 bounds, and required 'name' properties.",
        "args": {
            "geojson": "examples/strasbourg_tram_stops.geojson",
            "required_properties": ["name"],
            "expected_geometry_types": ["Point"],
            "check_wgs84_bounds": True,
            "check_winding_order": True,
        },
    },
    "calculate_two_step_fca_accessibility": {
        "prompt": "Compute 2-Step Floating Catchment Area (2SFCA) Gaussian transit accessibility from Strasbourg hex centroids to CTS stops.",
        "args_file": "examples/args/urban_2sfca_strasbourg.json",
    },
    "compute_huff_gravity_model": {
        "prompt": "Run the Huff spatial interaction gravity model across Strasbourg hex cells and competing CTS transit hubs.",
        "args_file": "examples/args/urban_huff_strasbourg.json",
    },
    "calculate_spatial_segregation_indices": {
        "prompt": "Calculate Duncan Dissimilarity (D), Interaction, Isolation, Shannon Entropy, and Location Quotients on Strasbourg hex cells.",
        "args_file": "examples/args/segregation_strasbourg_hex.json",
    },
    "generate_great_circle_arcs": {
        "prompt": "Generate antimeridian-split WGS84 great-circle flight arcs from Strasbourg and San Francisco to Tokyo.",
        "args": {
            "pairs": [
                {"name": "SXB-HND", "from_lat": 48.5819, "from_lon": 7.7511, "to_lat": 35.5494, "to_lon": 139.7798},
                {"name": "SFO-NRT", "from_lat": 37.6213, "from_lon": -122.379, "to_lat": 35.772, "to_lon": 140.3929},
            ],
            "num_points": 30,
        },
    },
    "calculate_pca_spectral_bands": {
        "prompt": "Run Principal Component Analysis (PCA) dimensionality reduction across 3 Vosges terrain grids.",
        "args_file": "examples/args/pca_vosges_terrain.json",
    },
    "unsupervised_kmeans_raster": {
        "prompt": "Classify 3 normalized Vosges terrain grids into 3 unsupervised K-means terrain clusters.",
        "args_file": "examples/args/kmeans_vosges_terrain.json",
    },
    "analyze_ndvi_phenology_timeseries": {
        "prompt": "Extract SOS/POS/EOS phenology metrics, Sen's slope, and Mann-Kendall trend on Austin 2024 NASA POWER timeseries.",
        "args_file": "examples/args/phenology_austin_solar.json",
    },
    "query_iss_position_and_passes": {
        "prompt": "Track live International Space Station sub-satellite coordinates, velocity, visibility footprint, and range from Strasbourg.",
        "args": {"lat": 48.5819, "lon": 7.7511},
    },
    "query_sun_moon_ephemeris": {
        "prompt": "Calculate summer solstice sunrise, sunset, solar noon, golden hours, and lunar phase for Strasbourg.",
        "args": {"lat": 48.5819, "lon": 7.7511, "date_utc": "2026-06-21"},
    },
    "query_overpass_landuse_summary": {
        "prompt": "Summarize live OpenStreetMap urban morphology (buildings, roads, parks, water, amenities) within 400 m of Strasbourg Cathedral.",
        "args": {"lat": 48.5819, "lon": 7.7511, "radius_m": 400},
    },
    "query_inaturalist_observations": {
        "prompt": "Find recent iNaturalist wildlife observations within 10 km of Strasbourg Cathedral.",
        "args": {"latitude": 48.5819, "longitude": 7.7511, "radius_km": 10.0, "limit": 25},
    },
    "query_country_profile": {
        "prompt": "Look up Morocco's World Bank country metadata, income classification, and capital point location.",
        "args": {"country": "Morocco"},
    },
    "query_fema_disaster_declarations": {
        "prompt": "List recent OpenFEMA disaster declarations for Texas.",
        "args": {"state": "TX", "limit": 10},
    },
    "query_usgs_point_elevation": {
        "prompt": "Get the USGS 3DEP point elevation in meters at Austin, Texas (30.2672, -97.7431).",
        "args": {"latitude": 30.2672, "longitude": -97.7431, "units": "Meters"},
    },
    "calculate_line_sinuosity_metrics": {
        "prompt": "Compute geodesic length, endpoint distance, and sinuosity ratio for the Strasbourg tramway route.",
        "args": {"geojson": "examples/strasbourg_station_to_cathedral_route.geojson"},
    },
    "spatiotemporal_dbscan": {
        "prompt": "Cluster global USGS M4.5+ earthquakes into space-time swarms (eps_km=250, eps_hours=168).",
        "args": {
            "geojson": "examples/usgs_earthquakes_m45_30d.geojson",
            "time_field": "time_utc",
            "eps_km": 250.0,
            "eps_hours": 168.0,
            "min_samples": 3,
        },
    },
    "minimum_bounding_geometry": {
        "prompt": "Create an oriented bounding rectangle enclosing Strasbourg tram stops.",
        "args": {
            "geojson": "examples/strasbourg_tram_stops.geojson",
            "geometry_type": "oriented_rectangle",
        },
    },
    "offset_lines": {
        "prompt": "Offset the Strasbourg tramway route 15 meters to the left.",
        "args": {
            "geojson": "examples/strasbourg_station_to_cathedral_route.geojson",
            "distance_meters": 15.0,
            "side": "left",
            "join_style": "round",
        },
    },
    "snap_geometries": {
        "prompt": "Snap Strasbourg tram stops to the tramway route line within 100 meters.",
        "args": {
            "geojson": "examples/strasbourg_tram_stops.geojson",
            "reference_geojson": "examples/strasbourg_station_to_cathedral_route.geojson",
            "tolerance_meters": 100.0,
        },
    },
    "line_intersections": {
        "prompt": "Find intersection points where the Strasbourg route crosses 1 km hex grid boundaries.",
        "args": {
            "geojson": "examples/strasbourg_station_to_cathedral_route.geojson",
            "other_geojson": "examples/strasbourg_hex_grid_1km.geojson",
        },
    },
    "eliminate_sliver_polygons": {
        "prompt": "Eliminate Strasbourg hex grid polygons below 866025.403784 m^2 into their largest neighbor.",
        "args": {
            "geojson": "examples/strasbourg_hex_grid_1km.geojson",
            "max_area_m2": 866025.403784,
            "mode": "largest_neighbor",
        },
    },
    "merge_layers": {
        "prompt": "Merge the Strasbourg Cathedral zone polygon and tram stops into one layer.",
        "args": {
            "geojson_list": [
                "examples/strasbourg_cathedral_1km.geojson",
                "examples/strasbourg_tram_stops.geojson",
            ],
            "source_field": "source_layer",
        },
    },
    "central_tendency_metrics": {
        "prompt": "Calculate mean center, median center, central feature, and standard distance for Strasbourg tram stops.",
        "args": {"geojson": "examples/strasbourg_tram_stops.geojson"},
    },
    "tabulate_intersection": {
        "prompt": "Tabulate overlap area and percentage between Strasbourg hex zones and the Cathedral 1 km polygon.",
        "args": {
            "zones_geojson": "examples/strasbourg_hex_grid_1km.geojson",
            "classes_geojson": "examples/strasbourg_cathedral_1km.geojson",
            "zone_field": "point_count",
            "class_field": "name",
        },
    },
    "locate_points_along_route": {
        "prompt": "Locate Strasbourg tram stops along the station-to-cathedral route within 150 m.",
        "args": {
            "route_geojson": "examples/strasbourg_station_to_cathedral_route.geojson",
            "points_geojson": "examples/strasbourg_tram_stops.geojson",
            "max_distance_meters": 150.0,
        },
    },
    "euclidean_distance_raster": {
        "prompt": "Compute exact Euclidean distance (meters) from the Kilimanjaro 5843 m summit cell.",
        "args_file": "examples/args/edt_kilimanjaro_summit.json",
    },
    "raster_aggregate_resample": {
        "prompt": "Downsample the Kilimanjaro 32x32 DEM grid by 4x using mean block aggregation.",
        "args_file": "examples/args/resample_kilimanjaro_dem.json",
    },
    "hypsometric_analysis": {
        "prompt": "Compute hypsometric curve and hypsometric integral for the Kilimanjaro 32x32 DEM.",
        "args_file": "examples/args/hypsometric_kilimanjaro_dem.json",
    },
    "create_fishnet_and_graticule": {
        "prompt": "Generate a 4x4 metric UTM fishnet polygon grid over the Strasbourg Cathedral 1 km sector.",
        "args_file": "examples/args/release_create_fishnet_and_graticule.json",
    },
    "polygon_to_centerline_and_skeleton": {
        "prompt": "Extract Voronoi medial-axis skeleton and primary centerline from the Strasbourg street corridor polygon.",
        "args_file": "examples/args/release_polygon_to_centerline_and_skeleton.json",
    },
    "spatial_index_join_nearest_k": {
        "prompt": "Find the 3 nearest Strasbourg tram stops to the Cathedral zone using STRtree indexed spatial join.",
        "args_file": "examples/args/release_spatial_index_join_nearest_k.json",
    },
    "split_polygon_by_lines": {
        "prompt": "Split the Strasbourg Cathedral 1 km polygon by the station-to-cathedral route line and compute area shares.",
        "args_file": "examples/args/release_split_polygon_by_lines.json",
    },
    "calculate_service_area_isochrone_network": {
        "prompt": "Compute offline 300 m, 750 m, and 1500 m network service area isochrones along the Strasbourg route.",
        "args_file": "examples/args/release_calculate_service_area_isochrone_network.json",
    },
    "generate_spatial_report_markdown": {
        "prompt": "Generate a Markdown spatial intelligence report summarizing the Strasbourg 1 km hex grid and Cathedral overlap.",
        "args_file": "examples/args/release_generate_spatial_report_markdown.json",
    },
    "compute_glcm_texture_features": {
        "prompt": "Compute Haralick GLCM texture features (contrast, homogeneity, entropy, ASM) on the Kilimanjaro DEM.",
        "args_file": "examples/args/release_compute_glcm_texture_features.json",
    },
    "raster_otsu_and_adaptive_threshold": {
        "prompt": "Segment the Kilimanjaro 32x32 DEM into foreground and background masks using Otsu thresholding.",
        "args_file": "examples/args/release_raster_otsu_and_adaptive_threshold.json",
    },
    "raster_morphological_filter": {
        "prompt": "Apply a circular white top-hat morphological filter to isolate local peaks on the Kilimanjaro DEM.",
        "args_file": "examples/args/release_raster_morphological_filter.json",
    },
    "calculate_confusion_matrix_accuracy": {
        "prompt": "Compute classification confusion matrix, Overall Accuracy, and Cohen's Kappa for Kilimanjaro elevation zones.",
        "args_file": "examples/args/release_calculate_confusion_matrix_accuracy.json",
    },
    "calculate_raster_slope_position_landforms": {
        "prompt": "Classify Mount Kilimanjaro into Weiss 10-class TPI landforms from the 32x32 Copernicus DEM.",
        "args_file": "examples/args/release_calculate_raster_slope_position_landforms.json",
    },
    "extract_raster_profile_transect": {
        "prompt": "Extract a bilinear raster elevation profile transect diagonally across the Kilimanjaro 32x32 DEM.",
        "args_file": "examples/args/release_extract_raster_profile_transect.json",
    },
}


def _anchor(text: str) -> str:
    return (
        text.lower()
        .replace("&", "")
        .replace("/", "")
        .replace(" ", "-")
        .replace("--", "-")
        .strip("-")
    )


def _format_cli_arg_val(val: Any) -> str:
    if isinstance(val, str):
        return val
    return json.dumps(val, separators=(",", ":"))


def _render_cli_example(tool_name: str, ex: Dict[str, Any]) -> str:
    if "args_file" in ex:
        return f"geoai run-tool {tool_name} --args-file {ex['args_file']}"
    if "args" in ex:
        args_dict: Dict[str, Any] = ex["args"]
        formatted = {k: _format_cli_arg_val(v) for k, v in args_dict.items()}
        if all('"' not in v for v in formatted.values()):
            flags = " ".join(f'--arg "{k}={v}"' for k, v in formatted.items())
            return f"geoai run-tool {tool_name} {flags}".strip()
        return (
            f"# Pass JSON via a file when values contain double quotes:\n"
            f"geoai run-tool {tool_name} --args-file args.json"
        )
    return ""


def _render_param_table(tool: ToolDefinition) -> List[str]:
    props = tool.parameters.get("properties") or {}
    required = set(tool.parameters.get("required") or [])
    if not props:
        return ["_No parameters._"]

    lines = [
        "| Parameter | Type | Required | Default | Description |",
        "|---|---|---|---|---|",
    ]
    for pname, spec in props.items():
        ptype = spec.get("type", "any")
        if "enum" in spec:
            ptype = f"{ptype} ({', '.join(str(e) for e in spec['enum'])})"
        req_str = "yes" if pname in required else "no"
        default_str = f"`{spec['default']}`" if "default" in spec else "-"
        desc = str(spec.get("description", "")).replace("|", "\\|").replace("\n", " ") or "-"
        lines.append(f"| `{pname}` | `{ptype}` | {req_str} | {default_str} | {desc} |")
    return lines


def build_tools_markdown() -> str:
    reg = create_registry()
    tools_by_name: Dict[str, ToolDefinition] = {
        name: reg.get_tool(name)  # type: ignore[misc]
        for name in reg.list_tool_names()
    }

    missing_cats = set(tools_by_name) - set(CATEGORIES)
    if missing_cats:
        raise ValueError(f"Tools missing from CATEGORIES: {sorted(missing_cats)}")
    missing_examples = set(tools_by_name) - set(EXAMPLES)
    if missing_examples:
        raise ValueError(f"Tools missing from EXAMPLES: {sorted(missing_examples)}")

    grouped: Dict[str, List[ToolDefinition]] = {cat: [] for cat in CATEGORY_ORDER}
    for name in reg.list_tool_names():
        grouped[CATEGORIES[name]].append(tools_by_name[name])

    lines: List[str] = [
        "# Humboldt GeoAI Tool Reference",
        "",
        f"Complete reference for all **{len(tools_by_name)} registered tools** in `humboldt_geoai/tool_registry.py` "
        "(generated by `scripts/generate_tools_md.py`).",
        "",
        "> **Running the examples:** Example datasets referenced below live in the repository's "
        "[examples/](examples/README.md) directory. Run CLI commands from the repository root (or "
        "pass full paths to your own files).",
        "",
        "## Table of Contents",
        "",
    ]

    for cat in CATEGORY_ORDER:
        cat_tools = grouped[cat]
        tool_links = ", ".join(f"[`{t.name}`](#{t.name})" for t in cat_tools)
        lines.append(f"- **[{cat}](#{_anchor(cat)})** ({len(cat_tools)}): {tool_links}")
    lines.append("")

    for cat in CATEGORY_ORDER:
        lines.append(f"## {cat}")
        lines.append("")
        for tool in grouped[cat]:
            ex = EXAMPLES[tool.name]
            net_str = "yes" if tool.name in NEEDS_INTERNET else "no (runs offline)"
            lines.append(f"### {tool.name}")
            lines.append("")
            lines.append(tool.description)
            lines.append("")
            lines.append(f"- **Internet required:** {net_str}")
            lines.append(f"- **Chat / MCP prompt:** *\"{ex['prompt']}\"*")
            lines.append("")
            lines.extend(_render_param_table(tool))
            lines.append("")
            if "note" in ex:
                lines.append(f"**Usage note:** {ex['note']}")
                lines.append("")
            else:
                cli_cmd = _render_cli_example(tool.name, ex)
                lines.append("```bash")
                lines.append(cli_cmd)
                lines.append("```")
                lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _read_project_version() -> str:
    version = read_pyproject_version()
    if not version:
        raise RuntimeError("Could not read the version from pyproject.toml")
    return version


def _resolve_example_args(tool_name: str, ex: Dict[str, Any]) -> Dict[str, Any]:
    if "args" in ex:
        return dict(ex["args"])
    if "args_file" in ex:
        fpath = REPO_ROOT / ex["args_file"]
        if fpath.is_file():
            return json.loads(fpath.read_text(encoding="utf-8"))
    note_args = {
        "inspect_layer": {"layer": "@last", "max_features": 5},
        "export_layer": {"layer": "@last", "output_path": "map.html", "format": "html"},
        "clear_layers": {},
        "list_layers": {},
        "calculate_spectral_indices": {
            "red_band": [[0.1, 0.2], [0.1, 0.4]],
            "nir_band": [[0.7, 0.6], [0.8, 0.4]],
            "index_type": "ndvi",
        },
        "calculate_change_detection": {
            "pre_grid": [[0.6, 0.5], [0.4, 0.1]],
            "post_grid": [[-0.2, 0.1], [0.4, 0.3]],
            "mode": "dnbr",
        },
    }
    return note_args.get(tool_name, {})


def _render_python_snippet(tool_name: str, ex: Dict[str, Any], args_dict: Dict[str, Any]) -> str:
    if "args_file" in ex:
        return (
            "import json\n"
            "from tool_registry import create_registry\n\n"
            f'with open("{ex["args_file"]}", "r", encoding="utf-8") as f:\n'
            "    args = json.load(f)\n\n"
            "reg = create_registry()\n"
            f'result = reg.invoke("{tool_name}", args)\n'
            "print(result)"
        )
    args_literal = json.dumps(args_dict, indent=2, ensure_ascii=False)
    return (
        "from tool_registry import create_registry\n\n"
        "reg = create_registry()\n"
        f'result = reg.invoke("{tool_name}", {args_literal})\n'
        "print(result)"
    )


def _render_cli_snippet(tool_name: str, ex: Dict[str, Any]) -> str:
    cli_cmd = _render_cli_example(tool_name, ex)
    if cli_cmd:
        return cli_cmd
    note = ex.get("note", "")
    m = re.search(r"`(geoai [^`]+)`", note)
    if m:
        return m.group(1)
    return f"geoai run-tool {tool_name} --args-file args.json"


def build_tools_catalog() -> Dict[str, Any]:
    reg = create_registry()
    tools_by_name: Dict[str, ToolDefinition] = {
        name: reg.get_tool(name)  # type: ignore[misc]
        for name in reg.list_tool_names()
    }

    missing_cats = set(tools_by_name) - set(CATEGORIES)
    if missing_cats:
        raise ValueError(f"Tools missing from CATEGORIES: {sorted(missing_cats)}")
    missing_examples = set(tools_by_name) - set(EXAMPLES)
    if missing_examples:
        raise ValueError(f"Tools missing from EXAMPLES: {sorted(missing_examples)}")

    grouped: Dict[str, List[ToolDefinition]] = {cat: [] for cat in CATEGORY_ORDER}
    for name in reg.list_tool_names():
        grouped[CATEGORIES[name]].append(tools_by_name[name])

    categories_payload: List[Dict[str, Any]] = []
    tools_payload: List[Dict[str, Any]] = []

    for cat in CATEGORY_ORDER:
        cat_tools = grouped[cat]
        cat_slug = _anchor(cat)
        categories_payload.append(
            {
                "name": cat,
                "slug": cat_slug,
                "description": CATEGORY_DESCRIPTIONS.get(cat, ""),
                "count": len(cat_tools),
                "tools": [t.name for t in cat_tools],
            }
        )
        for tool in cat_tools:
            ex = EXAMPLES[tool.name]
            props = tool.parameters.get("properties") or {}
            required = set(tool.parameters.get("required") or [])
            params_list = []
            layer_aware = cat == "Spatial Harness Layer Management"
            for pname, spec in props.items():
                raw_type = spec.get("type", "any")
                ptype = raw_type
                if "enum" in spec:
                    ptype = f"{raw_type} ({', '.join(str(e) for e in spec['enum'])})"
                desc = str(spec.get("description", "")).strip() or "-"
                if any(tok in pname.lower() for tok in ("geojson", "layer")) or "@layer" in desc:
                    layer_aware = True
                params_list.append(
                    {
                        "name": pname,
                        "type": ptype,
                        "raw_type": raw_type,
                        "required": pname in required,
                        "has_default": "default" in spec,
                        "default": spec.get("default"),
                        "enum": spec.get("enum"),
                        "description": desc,
                    }
                )

            example_args = _resolve_example_args(tool.name, ex)
            mcp_payload = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": tool.name, "arguments": example_args},
            }

            tools_payload.append(
                {
                    "name": tool.name,
                    "category": cat,
                    "category_slug": cat_slug,
                    "description": tool.description,
                    "internet_required": tool.name in NEEDS_INTERNET,
                    "browser_playground": tool.name in BROWSER_PLAYGROUND_TOOLS,
                    "layer_aware": layer_aware,
                    "featured": tool.name in TOP_SIX_TOOLS,
                    "parameters": params_list,
                    "input_schema": tool.parameters,
                    "prompt": ex["prompt"],
                    "example_args": example_args,
                    "args_file": ex.get("args_file"),
                    "usage_note": ex.get("note"),
                    "snippets": {
                        "cli": _render_cli_snippet(tool.name, ex),
                        "python": _render_python_snippet(tool.name, ex, example_args),
                        "mcp": json.dumps(mcp_payload, indent=2, ensure_ascii=False),
                        "prompt": ex["prompt"],
                    },
                }
            )

    offline_count = sum(1 for t in tools_payload if not t["internet_required"])
    live_count = len(tools_payload) - offline_count
    return {
        "name": "Humboldt GeoAI",
        "version": _read_project_version(),
        "repository_url": "https://github.com/sounny/humboldtgeoai",
        "portal_url": "https://humboldt.sounny.com/",
        "tool_count": len(tools_payload),
        "offline_count": offline_count,
        "live_api_count": live_count,
        "featured_tools": TOP_SIX_TOOLS,
        "categories": categories_payload,
        "tools": tools_payload,
    }


def _check_or_write(path: Path, expected: str, *, check_only: bool) -> bool:
    if check_only:
        if not path.is_file():
            print(f"{path} does not exist. Run: python scripts/generate_tools_md.py", file=sys.stderr)
            return False
        current = path.read_text(encoding="utf-8").replace("\r\n", "\n")
        if current != expected:
            print(f"{path} is out of date. Run: python scripts/generate_tools_md.py", file=sys.stderr)
            return False
        return True
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(expected, encoding="utf-8")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate or check TOOLS.md and assets/tools-catalog.{json,js} from tool_registry."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check that generated artifacts are up to date without modifying them (exit 1 if stale).",
    )
    args = parser.parse_args()

    rendered_md = build_tools_markdown()
    catalog = build_tools_catalog()
    rendered_json = json.dumps(catalog, indent=2, ensure_ascii=False) + "\n"
    rendered_js = (
        "// Auto-generated from humboldt_geoai/tool_registry.py via scripts/generate_tools_md.py\n"
        f"window.HUMBOLDT_TOOLS_CATALOG = {json.dumps(catalog, separators=(',', ':'), ensure_ascii=False)};\n"
    )

    facts = doc_facts.Facts(catalog["version"], catalog["tool_count"], len(CATEGORY_ORDER))
    targets = [
        (REPO_ROOT / "TOOLS.md", rendered_md),
        (REPO_ROOT / "assets" / "tools-catalog.json", rendered_json),
        (REPO_ROOT / "assets" / "tools-catalog.js", rendered_js),
    ]

    if args.check:
        ok = all([_check_or_write(path, content, check_only=True) for path, content in targets])
        drifts = doc_facts.find_drift(facts=facts)
        for drift in drifts:
            print(drift.render(), file=sys.stderr)
        if drifts:
            print("Run: python scripts/generate_tools_md.py", file=sys.stderr)
        if not ok or drifts:
            return 1
        print(
            "TOOLS.md, assets/tools-catalog.{json,js}, and every stated version / tool count are up to date."
        )
        return 0

    for rel in doc_facts.apply_facts(facts=facts):
        print(f"Updated stated version / tool count in {rel}")
    for path, content in targets:
        _check_or_write(path, content, check_only=False)
        print(f"Wrote {path} ({len(content.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
