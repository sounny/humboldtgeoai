# geoaiagents (Humboldt GeoAI)

Autonomous geospatial agent harness, 45 open-source GIS/Remote Sensing tools, unified CLI, and zero-dependency stdio MCP server.

[![Live Web Portal](https://img.shields.io/badge/Live%20Web%20Playground-humboldt.sounny.com-38bdf8?style=for-the-badge&logo=leaflet&logoColor=white)](https://humboldt.sounny.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-emerald?style=for-the-badge)](LICENSE)

> **Live Interactive Web App**: Test Humboldt directly in your browser at [**https://humboldt.sounny.com/**](https://humboldt.sounny.com/) with live Leaflet cartography, Nominatim geocoding, live geoBoundaries polygons, Open-Meteo climate and elevation queries, geodesic distance/bearing, UTM zone detection, and BYO LLM tool-calling.

## Installation

Install as a Python package with modular extras:

```bash
# Core geospatial CLI + stdio MCP server (lightweight: numpy, shapely, pyproj, requests)
pip install -e .

# Add LLM chat harness (OpenAI, Gemini, OpenRouter, Ollama) + geopy
pip install -e ".[llm]"

# Add Gradio + Folium WebChat UI
pip install -e ".[web]"

# Everything (including pytest)
pip install -e ".[all,dev]"
```

Or install directly from GitHub:

```bash
pip install "git+https://github.com/sounny/humboldtgeoai.git"
```

Installed console commands:
- `geoai`: unified CLI, tool runner, interactive chat, and `geoai mcp` server
- `humboldt`: interactive terminal GeoAI harness REPL
- `geoai-mcp`: standalone stdio MCP server entrypoint
- `geoai-web`: Gradio + Folium web chat interface

## Use as an MCP Server (Antigravity, Claude Code, Cursor, VS Code)

Humboldt ships with a zero-dependency JSON-RPC 2.0 stdio MCP server exposing all **45 built-in tools** (plus any loaded `GEOAI_PLUGIN_MODULES`) and the `@layer` spatial workspace scratchpad:

```json
{
  "mcpServers": {
    "humboldt-geoai": {
      "command": "geoai-mcp",
      "args": ["--workspace", "./.geoai_layers"]
    }
  }
}
```

Or without installing entrypoints:

```json
{
  "mcpServers": {
    "humboldt-geoai": {
      "command": "python",
      "args": ["mcp_server.py", "--workspace", "./.geoai_layers"]
    }
  }
}
```

## Spatial Layer Store Harness (`@layer` Chaining)

When running in agent or MCP mode, tools that output GeoJSON (`query_osm_features`, `buffer_geometry`, `spatial_overlay`, `spatial_join`, `clip_features`, `dissolve_features`, `generate_tessellation`, `calculate_route`, `generate_isochrone`, etc.) automatically save their result in the session workspace and return a compact metadata handle (e.g., `@query_osm_features_1`, `@buffer_geometry_2`, or `@last`).

Downstream tools accept `@layer_name` directly as `geojson`, `layer_a`, `layer_b`, `target_geojson`, `join_geojson`, or `clip_mask`, so multi-step spatial workflows never flood LLM prompt tokens or lose coordinate precision:

```bash
geoai --workspace ./.geoai_layers run-tool buffer_geometry \
  --args-json '{"geojson": "{\"type\":\"Point\",\"coordinates\":[7.7381,48.5234]}", "distance_meters": 1000}' \
  --save-as isu_1km --compact

geoai --workspace ./.geoai_layers run-tool calculate_geodesic_geometry \
  --args-json '{"geojson": "@isu_1km"}'

geoai --workspace ./.geoai_layers run-tool export_layer \
  --args-json '{"layer": "@isu_1km", "output_path": "isu_1km.html"}'
```

## Tool Suite (45 Registered Tools)

All tools live in `tool_registry.py` and expose MCP `inputSchema`, OpenAI `tools` (`tool_calls`), and legacy `functions` schemas:

- **Core GIS & Data I/O** (`geocode.py`, `dd2dms.py`, `distance.py`, `file_loaders.py`):
  `geocode_locations`, `reverse_geocode_coordinates`, `convert_dd_to_dms`, `calculate_distance`, `load_geojson`, `load_kml`, `load_csv`, `fetch_geo_boundaries`
- **Vector Geoprocessing** (`vector_tools.py`):
  `buffer_geometry`, `spatial_overlay`, `spatial_join`, `clip_features`, `dissolve_features`, `convex_hull_and_bbox`, `generate_tessellation`
- **Geodesy & Projections** (`geodesy_tools.py`):
  `detect_optimal_utm`, `reproject_geometry`, `calculate_geodesic_geometry`, `calculate_azimuth_bearing`
- **Spatial Statistics** (`spatial_stats.py`):
  `spatial_autocorrelation_morans_i`, `directional_distribution_ellipse`, `kernel_density_estimation`, `spatial_clustering_dbscan`
- **Surface & Terrain** (`terrain_tools.py`):
  `calculate_slope_aspect_hillshade`, `elevation_transect_profile`
- **Network Analysis** (`network_routing.py`):
  `calculate_route`, `generate_isochrone`
- **Open Data Harvesting** (`osm_harvesting.py`):
  `query_osm_features`, `query_climate_weather_grid`
- **Raster & Earth Observation** (`raster_tools.py`):
  `calculate_spectral_indices`, `search_stac_imagery`
- **Conversion & Publishing** (`conversion_tools.py`):
  `convert_spatial_format`, `generate_leaflet_html`
- **Live Natural Hazards** (`hazard_tools.py`):
  `query_earthquakes` (USGS ComCat), `query_natural_events` (NASA EONET v3)
- **Offline Spatial Analysis** (`spatial_analysis_tools.py`):
  `calculate_solar_position`, `generate_voronoi_polygons`, `nearest_neighbor_index`, `simplify_geometry`, `interpolate_points_along_line`, `geohash_convert`
- **Spatial Harness Layer Management** (`layer_store.py`):
  `list_layers`, `inspect_layer`, `export_layer`, `clear_layers`

## LLM Provider Configuration

`.env` files in the current directory are auto-loaded. When `--provider auto` (default) is used, Humboldt detects credentials in this order:

1. Custom `OPENAI_BASE_URL`
2. OpenAI (`OPENAI_API_KEY`, default `gpt-4o-mini`)
3. Google Gemini (`GEMINI_API_KEY` or `GOOGLE_API_KEY`, default `gemini-2.5-flash`)
4. OpenRouter (`OPENROUTER_API_KEY`)
5. Local Ollama (`http://localhost:11434/v1`, default `llama3.2`)

You can also pick a preset explicitly:

```bash
geoai chat --provider gemini
geoai chat --provider ollama --model llama3.2
humboldt --provider openai --model gpt-4o-mini --workspace ./.geoai_layers
```

## Extending with Plugins

Create a Python module exposing `register_tools(registry)` (see `plugins/example_plugin.py`):

```bash
export GEOAI_PLUGIN_MODULES=plugins.example_plugin
geoai list-tools
```

## Testing

```bash
pytest -v
```

## License

MIT License. See [LICENSE](LICENSE).
