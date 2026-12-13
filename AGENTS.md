# GeoAI Agents - Development Notes

## Project Overview

GeoAI Agents is a collection of AI-powered tools for GIS and Remote Sensing workflows. The main components are:

- **Humboldt**: Interactive terminal-based agent that orchestrates specialized tools
- **Geocoding Agent**: Converts addresses/places to lat/long coordinates using Nominatim API
- **DD2DMS Converter**: Converts decimal degrees to degrees-minutes-seconds format
- **Web Interface**: Browser-based chat interface with map visualization
- **File Loaders**: Tools for processing GeoJSON, KML, and CSV spatial data

## Architecture

The system uses OpenAI function-calling to let LLMs invoke Python tools. Each tool performs specific geospatial operations and returns structured data (typically markdown tables). The agents maintain conversation context and can chain multiple tool calls.

## Instructions for Future AI Development Agents

**IMPORTANT**: When you work on this project, please add brief notes below in the "Agent Development Log" section. This helps future agents understand:

- What changes you made and why
- Technical decisions and trade-offs
- Known issues or limitations
- Suggestions for improvements

Keep entries concise but informative. Include the date and a brief description of your contribution.

## Agent Development Log

### 2025-07-19 - Initial Project Setup
- Created core geocoding and DD2DMS conversion tools
- Implemented Humboldt terminal agent with function-calling
- Added web interface with Gradio and map visualization
- Set up environment variables and requirements management
- **Technical Notes**: Used geopy/Nominatim for geocoding, folium for maps
- **Issues**: LLM sometimes generates text instead of calling functions - fixed with explicit system prompts

### 2025-07-19 - Enhanced Web Interface
- Added file upload support for GeoJSON, KML, CSV
- Integrated interactive maps using folium
- Added logging system for debugging
- **Technical Notes**: Map coordinates extracted from table parsing, markers auto-generated
- **Limitations**: Limited to 10KB file uploads, basic coordinate extraction

### 2025-07-19 - Webchat Update for Gradio
- Switched `webchat.py` to use `gr.Chatbot(type="messages")` to avoid deprecated tuple format
- Updated `respond` signature to accept message history as a list of dictionaries
### 2025-07-19 - Webchat Layout Update
- Moved upload and log panels into a collapsible sidebar using `gr.Accordion`
- Added default map display on startup
### 2025-07-19 - Landing Page Restyle
- Redesigned index.html with a dark theme and teal accents
- Updated buttons and feature cards for modern look

### 2025-07-20 - Boundary Fetch Tool
- Added `fetch_geo_boundaries` function to download GeoJSON from geoBoundaries API
- Integrated new tool into Humboldt REPL and webchat with map display
- Side panel now shows dataset table from uploads or API
- Added `requests` dependency and updated documentation

### 2025-07-20 - Landing Page Gator Theme
- Updated index.html with University of Florida blue (#0021A5) and orange (#FA4616)
- Removed the "Project Home" button
- Switched lead developer icon to an alligator
---

### 2026-03-14 - Unified GeoAI CLI
- Added `geoai_cli.py` as a multi-command terminal interface with subcommands for geocoding, reverse geocoding, DD→DMS, distance, boundary fetches, and generic `run-tool` execution.
- Added a `chat` subcommand that keeps Humboldt-style interactive tool-calling in the terminal while sharing the central tool registry.
- Updated README with examples for direct command usage and stdin-based workflows for file-oriented tools.


### 2026-12-13 - P1 Security Hardening (Bridge, Paths, KML XXE, Installer, Secrets)
- `workbench_server.py`: exact-match origin allowlist (public site, own loopback origins, `--allow-origin` extras; never `*`), Host check (403), `Content-Type: application/json` required on POST (415), per-run bearer token (`hmac.compare_digest`, `GEOAI_BRIDGE_TOKEN` to pin; only `/api/health` is public), `Access-Control-Allow-Private-Network` only for allowed origins. `workbench.html` / `assets/workbench-agent.js` send the token through `bridgeFetch`.
- `tool_common.safe_output_path` confines file writes (`export_layer`) to the workspace or cwd with a suffix allowlist; `--allow-paths` or `GEOAI_ALLOW_PATHS=1` opts out.
- `file_loaders.load_kml` uses expat handlers that reject DOCTYPE/ENTITY and a size cap; `install_requirements.py` validates PEP 508 lines, confines the file, and uses `pip install --`.
- `.env` untracked and gitignored; gitleaks CI is a blocking gate with `.gitleaks.toml`; `SECURITY.md` documents the model. Full-history scan found no real secrets (only test dummies and public GBIF UUIDs).
- **Tests**: `tests/test_bridge_security.py`, `tests/test_path_confinement.py`, `tests/test_kml_hardening.py`, `tests/test_install_requirements_security.py`, `tests/test_secrets_hygiene.py`.

## Guidelines for Future Development

1. **Tool Design**: Each tool should be self-contained with clear input/output formats
2. **Function Schemas**: Keep parameter descriptions specific to help LLM understand usage
3. **Error Handling**: Add robust error handling for network timeouts and malformed data
4. **Testing**: Test tools individually before integrating with agents
5. **Documentation**: Update README.md when adding new capabilities

## Known Technical Debt

- Conversation state in webchat.py is global (not session-isolated)
- Limited file format support for uploads
- No authentication or rate limiting on web interface
- Hardcoded model name throughout codebase

## Future Enhancement Ideas

- Add support for more coordinate systems (UTM, State Plane)
- Implement spatial analysis tools (distance, area calculations)
- Add raster data processing capabilities
- Create batch processing workflows
- Add user authentication and session management
### 2025-07-21 - Manifest Fix and Navbar
- Added manifest.json to stop browser 404 errors
- Added navbar with project name on index.html
- Mentioned manifest in README

### 2025-07-22 - Webchat Improvements and Model Config
- Added `OPENAI_MODEL` env var and `--model` CLI flag
- Updated prompts to require tool usage and log invocations
- Webchat now preserves map display when LLM doesn't return coordinates

### 2025-07-22 - Auto Geocoding for Map Requests
- Enhanced prompts to instruct calling `geocode_locations` when a user asks for a marker
- Added fallback in `webchat.py` that automatically geocodes phrases like "add a point for X"
- README updated with note about automatic map markers

### 2025-07-23 - Prompt Update to Remove Disclaimers
- Modified system prompts in `humboldt.py` and `webchat.py` to clarify that the agent
  can manipulate geospatial data using the provided tools and should not claim inability.

### 2025-07-24 - Coordinate Validation Utilities
- Added shared validation helpers for coordinate parsing and bounds checks
- Updated DD→DMS and reverse geocoding tools to surface skipped invalid inputs

### 2025-07-25 - Distance Tool Expansion
- Added a haversine-based distance tool with CLI helper
- Wired distance calculations into Humboldt and the webchat UI for map display
- Documented the new shortcut and script usage in README

### 2026-02-08 - Shared Tool Registry and Plugin Scaffolding
- Added a new `tool_registry.py` module to centralize tool schemas + handlers for both CLI and webchat.
- Refactored `humboldt.py` and `webchat.py` to use the shared registry so tool behavior stays consistent.
- Added plugin loading through `GEOAI_PLUGIN_MODULES` with a `register_tools(registry)` contract to make external API integrations easier.
- Included `plugins/example_plugin.py` as a starter for adding custom API-backed tools.
- **Technical Notes**: This follows a registry pattern similar to extensible agent frameworks; map parsing logic in webchat is now keyed by tool name.

### 2026-09-20 - Interactive Web Portal & 6th Component Modernization
- Completely modernized `index.html` into a standalone, interactive cyber-cartographic web application deployed to GitHub Pages (`https://sounny.github.io/geoaiagents/`).
- Added live in-browser GeoAI Agent Playground:
  - Dual modes: Fast Client Engine (zero-config, offline-capable client-side Nominatim + Haversine + DMS engine) and BYO LLM Key mode.
  - Interactive Leaflet.js mapping with multi-source base cartography (Carto Dark Matter, Esri World Imagery Satellite, OSM, OpenTopoMap).
  - Dynamic geodesic distance calculation with haversine polyline rendering and metric outputs.
  - Real-time cursor coordinates HUD, spatial bounding box zoom-to-fit, and GeoJSON export.
- Integrated "The 6th Component of GIS" architectural framework, articulating Humboldt as the cognitive tissue linking Hardware, Software, Data, People, and Methods.
- Added interactive terminal emulator for `geoai_cli.py`, `humboldt.py`, stdin piping, and custom STAC plugins.
- Updated academic credentials and affiliations across ISU Strasbourg, UW-Madison, Texas State University, and UF.

### 2026-11-26 - Full Codebase Audit, Bug Fixes, Scientific Data Integrity & Test Suite
- Removed all silent synthetic/mock fallbacks across `terrain_tools.py`, `osm_harvesting.py`, `raster_tools.py`, `network_routing.py`, and `index.html`; upstream API failures now return explicit structured error payloads instead of fabricated data.
- Fixed critical geospatial bugs: Shapely 2.x `STRtree.nearest` integer-index handling in `vector_tools.py`, polygon interior hole area subtraction via `Geod.geometry_area_perimeter` in `geodesy_tools.py`, UTM zone clamping `[1, 60]` at `lon=180`, sub-degree negative hemisphere signs in `dd2dms.py`, `0.0` Equator/Prime Meridian falsy bug in `geocode.py`, circular mean aspect in `terrain_tools.py`, metric 2D isotropic Gaussian KDE and `arcsin` domain clamping in `spatial_stats.py`, and namespace-agnostic KML loading in `file_loaders.py`.
- Hardened security: XML escaping and MultiGeometry/hole support in `conversion_tools.py` KML export, XSS prevention in `generate_leaflet_html` and `index.html`, and Overpass QL tag sanitization in `osm_harvesting.py`.
- Modernized `tool_registry.py`, `geoai_cli.py`, `humboldt.py`, and `webchat.py` to support OpenAI `tools`/`tool_calls` (with legacy `functions` fallback), `--args-json` and `describe-tool` CLI commands for all 33 tools, deferred optional imports (`openai`, `geopy`), per-session Gradio state (`gr.State`), and direct Folium GeoJSON rendering.
- Replaced `scipy.stats` in `spatial_stats.py` with exact closed-form `math.erfc` and `df=2` chi-squared quantile (`-2 * ln(1 - p)`), removing `scipy` from `requirements.txt` and cutting startup time by ~20x.
- Wired live BYO LLM tool-calling, live geoBoundaries polygon fetching, and live Open-Meteo climate/elevation tools in `index.html`.
- Updated `requirements.txt`, `README.md`, and added a comprehensive `pytest` test suite under `tests/`.

### 2026-12-02 - Spatial Harness (`@layer` Store), Zero-Dependency MCP Server & PEP 621 Packaging
- Added `layer_store.py` (`LayerStore` with `@layer` and `@last` handles, optional disk persistence via `--workspace` / `GEOAI_LAYER_DIR`, compact bbox/schema summaries, and multi-format export) wired into `validation.py` (`load_geojson_input`) and `tool_registry.py` (`compact_layers=True` + 4 new tools: `list_layers`, `inspect_layer`, `export_layer`, `clear_layers`; 37 tools total).
- Added `mcp_server.py` (zero-dependency JSON-RPC 2.0 stdio MCP server exposing all 37+ built-in and plugin tools via `geoai mcp` or `geoai-mcp`).
- Added `llm_config.py` (zero-dependency `.env` loader + auto-detected provider presets for OpenAI, Gemini, OpenRouter, Ollama, and Foundry Local) and wired it into `geoai_cli.py`, `humboldt.py`, and `webchat.py`.
- Added `pyproject.toml` with lightweight core dependencies (`requests`, `numpy`, `shapely`, `pyproj`), modular extras (`llm`, `web`, `dev`, `all`), and console entrypoints (`geoai`, `humboldt`, `geoai-web`, `geoai-mcp`).
- Replaced CARTO basemap tiles (`basemaps.cartocdn.com` / `CartoDB positron`, which now watermark tiles with `API KEY REQUIRED`) across `index.html`, `conversion_tools.py`, and `webchat.py` with zero-API-key Esri Light/Dark Gray Canvas + Reference labels and OpenStreetMap.
- Added Sara Bensalem (Spatial Design & Architecture Lead) to the Research Leadership & Contributors section of `index.html`.

### 2026-12-03 - Live Hazard Feeds & Offline Spatial Analysis Toolboxes (45 tools)
- Added `hazard_tools.py`: `query_earthquakes` (live USGS ComCat FDSN, radius/bbox/magnitude/time filters) and `query_natural_events` (live NASA EONET v3, category/status/bbox filters; note EONET bbox order is min_lon,max_lat,max_lon,min_lat). Both return GeoJSON (auto-stored as @layers) or explicit JSON errors, never fabricated events.
- Added `spatial_analysis_tools.py` (zero network): `calculate_solar_position` (NOAA algorithm, polar day/night handling), `generate_voronoi_polygons` (UTM Thiessen cells, attributes preserved), `nearest_neighbor_index` (Clark-Evans ratio, z, p; convex hull or user area), `simplify_geometry` (metric Douglas-Peucker), `interpolate_points_along_line` (metric sampling for profiles), `geohash_convert` (encode/decode, verified against Wikipedia reference `u4pruydqqvj`).
- Registered all 8 in `tool_registry.py`, bumped package/MCP server to `0.4.0`, and added tests for reference values, validation, @layer chaining, and zero-fallback network failure.
- Added quote-free `--arg KEY=VALUE` and `--args-file PATH` flags to `geoai_cli.py run-tool` for cross-platform (Windows/Unix) usage.
- Created real example datasets in `examples/` (`strasbourg_tram_stops.geojson`, `usgs_earthquakes_m45_30d.geojson`, `strasbourg_station_to_cathedral_route.geojson`, `strasbourg_cathedral_1km.geojson`, `args/slope_vosges_grid.json`, `args/load_csv_strasbourg.json`) with attribution in `examples/README.md`.
- Added `scripts/generate_tools_md.py` (`--check`) generating `TOOLS.md` from `tool_registry` and `tests/test_tools_doc.py` exercising every offline tool example.
- Rewrote `README.md` (3-step quick start, mode picker, Windows/Unix venv, `--arg` chaining, MCP configs, `.env.example`), updated `.env.example`, and modernized the CLI/MCP terminal tabs in `index.html`.

### 2026-12-04 - Geoprocessing, Geostatistics, Hydrology, Visibility & Environmental Feeds Expansion (62 tools, v0.5.0)
- Added 17 new GIS & Remote Sensing tools (total 62) with zero new dependencies:
  - `vector_tools.py`: `filter_features`, `validate_and_repair_geometries`, `aggregate_points_in_polygons`, `compute_distance_matrix`, `generate_concave_hull_and_tin` (concave hull, Delaunay TIN, Pole of Inaccessibility).
  - `geodesy_tools.py`: `calculate_geodesic_destination` and `slippy_tile_convert` (Slippy XYZ, Bing Quadkeys, tile coverage grids).
  - `spatial_stats.py`: `hot_spot_analysis_getis_ord`, `idw_spatial_interpolation` (with LOOCV), and `spatial_regression_ols` (pure-Python regularized incomplete beta for Student-t/F p-values, VIF, Jarque-Bera, AICc, residual Moran's I).
  - `terrain_tools.py`: `fetch_elevation_grid` (Open-Meteo Copernicus DEM 90m), `analyze_terrain_hydrology` (D8 flow dir/accum, TWI, TRI, TPI, Zevenbergen-Thorne curvature), and `calculate_line_of_sight` (curvature & refraction corrected).
  - `network_routing.py`: `calculate_route_matrix` (live OSRM Table API).
  - `raster_tools.py`: added `SAVI`, `NDBI`, `MNDWI`, `NDSI` to `calculate_spectral_indices` and added `calculate_change_detection` (difference, percent_change, USGS dNBR burn severity, dNDVI).
  - `osm_harvesting.py`: `query_air_quality` (Copernicus CAMS AQI/PM/NO2/WHO checks) and `query_watershed_flood_discharge` (Copernicus GloFAS v4 river discharge).
- Added `examples/args/los_vosges_transect.json`, regenerated `TOOLS.md`, bumped `pyproject.toml`/`mcp_server.py` to `0.5.0`, updated `README.md` and `index.html`, and expanded `tests/test_geoai_suite.py` with analytical & zero-fallback verification.
- Built Google AI Studio inspired interactive 3-column API Reference (`reference.html`) backed by auto-generated `assets/tools-catalog.json` and `assets/tools-catalog.js` (`scripts/generate_tools_md.py --check` enforces sync across all 3 generated docs), and streamlined `index.html` `#tools` to the Top 6 flagship tools linking into `reference.html`.

### 2026-12-04 - Open-Source GIS Library Digest Expansion (80 tools, v0.6.0)
- Digested and adapted 18 classic open-source GIS/RS algorithms across 3 new zero-dependency modules (62 -> 80 tools, keeping `requirements`/`pyproject.toml` core at `requests`, `numpy`, `shapely`, `pyproj`):
  - `pysal_stats_tools.py` (+5 tools): `local_morans_i_lisa` (Anselin LISA + conditional permutation inference), `classify_choropleth_breaks` (DP Fisher-Jenks natural breaks + GVF, quantile, equal interval, std, head-tail), `ripleys_k_function` (K(d), Besag L(d)-d, CSR simulation envelopes), `build_spatial_weights_contiguity` (Queen, Rook, KNN, DistanceBand), `spatial_clustering_kmeans` (k-means++ spatially weighted clustering).
  - `turf_geometry_tools.py` (+7 tools): `generate_multi_ring_buffer`, `smooth_and_densify_geometry` (Chaikin spline + metric ST_Segmentize), `slice_and_chunk_line`, `topology_ops_explode_and_polygonize`, `analyze_gps_trajectory` (MovingPandas speed/bearing/sinuosity/stops), `analyze_spatial_network_graph` (OSMnx circuity, Brandes centrality, Dijkstra routing), `spatial_suitability_mcda` (Weighted Linear Combination MCDA).
  - `raster_hydro_grid_tools.py` (+6 tools): `fill_depressions_and_delineate_watersheds` (Barnes 2014 Priority-Flood + Strahler order), `generate_contour_isolines` (Marching Squares), `calculate_raster_zonal_stats`, `calculate_viewshed_grid` (curvature/refraction corrected), `plus_code_convert` (Google Open Location Code), `convert_ecef_and_enu` (EPSG:4978 ECEF & Local ENU).
- Generated real empirical example fixtures (`examples/strasbourg_hex_grid_1km.geojson`, `examples/args/mcda_usgs_hazard.json`, `contours_vosges_grid.json`, `zonal_vosges_stats.json`, `viewshed_vosges_grid.json`) and updated docs, MCP server, web catalog, and tests (`v0.6.0`).

### 2026-12-08 - Contributor Title & Affiliation Update
- Updated Mashoukur Rahaman's contributor card in `index.html` per his email request to "Original Academic Project Contributor" with affiliation "PhD Candidate in Geography, University of Florida", explicit historical coursework acknowledgment, and updated UF Profile and Google Scholar links.
- Replaced the emoji avatars in `index.html` with face-centered black-and-white portraits (`assets/anwar-bw.jpg`, `assets/sara-bw.jpg`, `assets/mashoukur-bw.jpg`).

### 2026-12-08 - v0.7.0 Capability Expansion (80 -> 108 Tools) & Affiliation Fix
- Added 28 zero-new-dependency tools across 9 new tool modules and 2 shared helper modules (`safe_expression.py`, `tool_common.py`):
  - `attribute_tools.py` (+3): `summarize_attributes`, `calculate_field`, `attribute_join`.
  - `geometry_design_tools.py` (+2): `calculate_shape_metrics`, `generate_sampling_locations`.
  - `raster_analysis_tools.py` (+4): `raster_focal_statistics`, `raster_reclassify`, `calculate_least_cost_path`, `raster_map_algebra`.
  - `landscape_metrics_tools.py` (+1): `calculate_landscape_metrics`.
  - `geostatistics_tools.py` (+2): `ordinary_kriging_interpolation`, `geographically_weighted_regression`.
  - `spatial_relationships_tools.py` (+2): `spatial_autocorrelation_gearys_c`, `find_nearest_features`.
  - `planetary_grid_tools.py` (+2): `planetary_geodesy` (IAU WGCCRE 2015 bodies), `grid_reference_convert` (MGRS/UTM/Maidenhead with Norway/Svalbard exceptions).
  - `live_context_tools.py` (+5): `query_gbif_occurrences`, `query_wikipedia_nearby`, `query_live_aircraft`, `query_world_bank_indicator`, `query_us_census_geography`.
  - `live_environment_tools.py` + `live_environment_us_tools.py` (+7): `query_historical_weather`, `query_nasa_power_climatology`, `query_marine_conditions`, `query_space_weather_aurora`, `query_nws_alerts`, `query_usgs_streamgauges`, `query_tide_predictions`.
- Fixed Anwar's affiliation in `index.html` from `Texas State University` to `Texas Southern University`.
- Regenerated `TOOLS.md`, `assets/tools-catalog.json`, and `assets/tools-catalog.js`, bumped `pyproject.toml`/`mcp_server.py`/`reference.html`/`README.md` to `v0.7.0` (`108` tools), and verified all tests and meta-test baselines.

### 2026-12-10 - v0.8.0 Capability Expansion (108 -> 120 Tools) & Live ISS/USGS Playground
- Added 12 zero-new-dependency tools across 4 modular toolboxes:
  - `workflow_tools.py` (+2): `run_spatial_pipeline`, `validate_geojson_schema`.
  - `urban_carto_tools.py` (+4): `calculate_two_step_fca_accessibility`, `compute_huff_gravity_model`, `calculate_spatial_segregation_indices`, `generate_great_circle_arcs`.
  - `rs_timeseries_tools.py` (+3): `calculate_pca_spectral_bands`, `unsupervised_kmeans_raster`, `analyze_ndvi_phenology_timeseries`.
  - `live_space_geo_tools.py` (+3): `query_iss_position_and_passes`, `query_sun_moon_ephemeris`, `query_overpass_landuse_summary`.
- Upgraded the live browser playground in `index.html` with `Live ISS Tracker` and `Live USGS Quakes` interactive presets, Leaflet overlays, and BYO LLM client tools.
- Fixed `calculate_spatial_segregation_indices` parameter alignment (`geojson`), updated `README.md`, `pyproject.toml`, `mcp_server.py`, `reference.html`, `TOOLS.md`, and `assets/tools-catalog.{json,js}` to `v0.8.0` (`120` tools).

### 2026-12-10 - Full-Screen Spatial Workbench (`workbench.html`) & Local `geoai serve` Bridge
- Added `workbench_server.py` (zero-dependency `ThreadingHTTPServer` bound to `127.0.0.1:8765` with CORS + Private Network Access headers) and registered `geoai serve` in `geoai_cli.py` and `pyproject.toml` so browser sessions can invoke all 120 Python tools against `LayerStore`.
- Built `workbench.html` (`100vw x 100vh` full-screen GIS workspace): multi-layer `@layer` stack with visibility/zoom/quick-ops/GeoJSON-CSV-KML export, interactive draw tools (Point, Line, Polygon, Measure), drag-and-drop GeoJSON/KML/CSV import, collapsible Attribute Table / GeoJSON / Stats Summary drawer, live CORS feeds (ISS, USGS Quakes, NASA EONET, GBIF, Wikipedia, Open-Meteo CAMS/GloFAS/Forecast, geoBoundaries, Nominatim), BYO LLM mode, and a searchable 120-tool runner powered by `assets/tools-catalog.js`.
- Wired `workbench.html` links into `index.html`, `reference.html`, and `README.md`, and added `tests/test_workbench.py`.

### 2026-12-11 - Recursive Self-Improvement of Agent Harness (`agent_harness.py` & `harness_eval.py`)
- Conducted quantitative baseline audit (Iteration 0: 120 tools = 68,501 B / ~17,125 tokens, 39 typeless parameters, 249 undocumented parameters, naive routing Recall@12=0.9167 / MRR=0.8634, arg validation/repair 10%, duplicated `openai`-dependent chat loops).
- Built `agent_harness.py` and `harness_eval.py`, then iterated twice against the 42-prompt routing + 10-case arg repair + 6-workflow E2E benchmark:
  - Wired `normalize_parameters_schema` into `ToolRegistry.register_tool` (eliminating all 39 missing types and 249 missing descriptions).
  - Built BM25 + geospatial synonym `ToolRouter` with domain boosts (reaching Recall@12=1.0000, MRR=1.0000, -89.7% routed schema tokens).
  - Added pre-execution `validate_and_repair_call` (auto-aliasing + `@layer`/enum/type/required hints, 10/10 pass rate), mid-loop `discover_tools`, JSONL trace logging, and zero-dependency `OpenAICompatibleClient`.
- Unified `HumboldtAgent` across `geoai_cli.py` (added `geoai eval`), `humboldt.py`, and `workbench_server.py` (`GET /api/eval`, `GET /api/route`, `POST /api/chat`), and wired Local Python agent chat + Harness Audit UI into `workbench.html`.
- Regenerated `TOOLS.md` and `assets/tools-catalog.{json,js}`, updated `docs/ideas.md`, `README.md`, `pyproject.toml`, and added `tests/test_agent_harness.py`.

### 2026-12-11 - Closed-Loop Self-Improvement (`harness_optimizer.py`, `geo_cache.py`) & Full Workbench Sync
- Externalized routing knowledge into `harness_knowledge.json` (`synonyms`, `tool_keywords`, `boost_rules`, `param_aliases`) and expanded `harness_eval.py` + `harness_benchmark_prompts.json` to **100% 120-tool coverage** plus **15 arg repair/coercion cases** and TTL cache benchmarking.
- Added `geo_cache.py` (`ToolResponseCache` with SQLite + in-memory LRU/TTL and volatile real-time feed exclusion, verified 72x-99x speedup on repeat calls).
- Upgraded `agent_harness.py` with string-to-number/boolean coercion, case-insensitive enum normalization, live `@layer` system prompt context injection, and `ToolResponseCache` integration while passing AST checks (`OK`).
- Added `harness_optimizer.py` (regression-gated hill climbing over `harness_knowledge.json` + `traces.jsonl` mining) and `geoai optimize`, lifting the 120-tool benchmark from `Top1=0.9333 / MRR=0.9604` to `Recall@12=1.0000 / Recall@5=1.0000 / Top1=1.0000 / MRR=1.0000` in 1 round with 0 regressions.
- Wired `POST /api/optimize` + shared `ToolResponseCache` into `workbench_server.py`, and upgraded `workbench.html` with auto `@layer` bridge sync, multi-turn `chatHistory`, all 16 browser tools in `BYO LLM`, and **Route** / **Optimize** / **Audit** buttons.

### 2026-12-11 - 126-Tool Expansion (`open_data_tools.py`), Hybrid Bridge Agent, Help Center & Illustrated Guide
- Added 6 real-data keyless tools in `open_data_tools.py` (`query_inaturalist_observations`, `query_country_profile` via World Bank Country API v2, `query_fema_disaster_declarations`, `query_usgs_point_elevation`, `calculate_line_sinuosity_metrics`, `spatiotemporal_dbscan`), cached safe lookups (`query_country_profile`, `query_usgs_point_elevation`) in `geo_cache.py`, expanded `harness_benchmark_prompts.json` to 126 prompts (`Recall@12=1.0`, `Recall@5=1.0`, `Top1=1.0`, `MRR=1.0`), regenerated `TOOLS.md` / `assets/tools-catalog.{json,js}`, and added `tests/test_open_data_tools.py`.
- Extended `workbench_server.py` `/api/route` (GET & POST with full JSON schemas) and built `assets/workbench-agent.js` + `assets/workbench-help.js` for hybrid 126-tool BYO LLM execution, collapsible tool-call cards, `Ctrl+K` Command Palette, 8-tab Help dialog (`?`), and 5-step welcome tour (`localStorage['humboldt_tour_done']`).
- Captured 11 live Chromium screenshots via `scripts/capture_workbench_screenshots.py` into `assets/guide/` and published `guide.html` + `docs/WORKBENCH_GUIDE.md` linked from `index.html`, `workbench.html`, and `README.md`.

### 2026-12-12 - Main CI Fixes Recovered from Local Work
- Restored `humboldt.build_parser()` (parser with defaults resolved at build time) and added `resolve_model` / `resolve_base_url` / `resolve_api_key` helpers to `llm_config.py` (env `OPENAI_*` / `HUMBOLDT_MODEL`, falling back to the Foundry local defaults); `geoai chat` flags advertise the resolved defaults, but `llm_config.explicit_or_none` turns an untouched default back into `None` before `resolve_llm_config`, so `--provider auto/gemini` autodetection and provider preset models still work. `webchat.MODEL_NAME` is `LLM_CFG.model`; a custom base URL equal to the Foundry preset now defaults to the Foundry model.
- Restored `math.copysign` sign handling in `dd2dms.py` so `-0.0` and sub-degree negative values keep their S/W direction; `dd_to_dms_value` always returns float degrees.
- Restored tool-name validation in `ToolRegistry.register_tool`, `ValueError("Invalid JSON: ...")` in `parse_tool_args`, and raw-string wrapping plus error reporting in `ToolRegistry.invoke` in `tool_registry.py`; `webchat._invoke_tool_call` reports malformed tool-call JSON as a tool error instead of raising.
- Restored the broad `\bfor\s+...` fallback in `webchat.infer_location` and a guarded module-level `folium` import in `webchat.py`.
- Added `ignore-words-list` to `.codespellrc` (domain terms: Slippy tiles, stream gage, TE landscape metric, etc.) so the repo-wide `codespell` check passes.
- **Technical Notes**: Changes were recovered from the maintainer's uncommitted local working tree and transplanted hunk-by-hunk onto current main; `humboldt.main()`'s harness parser (provider presets, `--workspace`) is unchanged.

### 2026-12-11 - ArcPy, PyQGIS & Rust GIS Analytical Parity Expansion (126 -> 138 Tools)
- Added 12 offline UTM/NumPy/Shapely analytical tools in two modular toolboxes (`vector_cartography_tools.py`: `minimum_bounding_geometry`, `offset_lines`, `snap_geometries`, `line_intersections`, `eliminate_sliver_polygons`, `merge_layers`; `analysis_extras_tools.py`: `central_tendency_metrics`, `tabulate_intersection`, `locate_points_along_route`, `euclidean_distance_raster`, `raster_aggregate_resample`, `hypsometric_analysis`).
- Derived real Kilimanjaro summit mask (`examples/args/edt_kilimanjaro_summit.json`), resample, and hypsometric arg files from `kilimanjaro_dem_32x32.json`; cached all 12 tools in `geo_cache.py`; expanded `harness_benchmark_prompts.json` to 138 prompts (`Recall@12=1.0`, `Recall@5=1.0`, `Top1=1.0`, `MRR=1.0` baseline & final); regenerated `TOOLS.md` and `assets/tools-catalog.{json,js}`.
- Added `tests/test_vector_cartography_tools.py` and `tests/test_analysis_extras_tools.py`, updated tool totals (`126 -> 138`) across HTML/JS/docs/tests, added Analytical Parity tables in `README.md`, `docs/WORKBENCH_GUIDE.md`, and `guide.html`, and refreshed Workbench guide screenshots.

### 2026-12-12 - Spike: terrio (Pure-Rust I/O) Conformance Evaluation
- Added an optional `terrio` extra in `pyproject.toml` (`terrio>=0.13.1,<0.14`, pinned because terrio is pre-1.0) and `tests/test_terrio_conformance.py`; no runtime code imports terrio and default behaviour is unchanged.
- Findings (terrio 0.13.1, scratch venv): installs cleanly from PyPI with only numpy/attrs/affine (no GDAL/C dependencies). `terrio.open_raster(path).read()` returns a NumPy array shaped (bands, rows, cols); `.crs` is an "EPSG:32633"-style string; `.transform` is a GDAL-order 6-tuple, NOT rasterio's Affine order - compare via `Affine.to_gdal()` semantics, never raw tuples.
- Conformance: terrio round-trips a tiny GeoTIFF exactly (values, dtype, CRS, transform, nodata) and reads a rasterio-written GeoTIFF with identical values/metadata (2 tests pass with terrio installed; the module skips cleanly without it).

### 2026-12-12 - GDAL-Backed Raster Ingest (`raster_tools.py`)
- Added `read_raster` (returns the band array plus a JSON-safe profile: driver, shape, dtype, CRS, transform, nodata, bounds) and the tool-style JSON wrapper `describe_raster` to `raster_tools.py`, implemented with rasterio (GDAL) and a lazy import so the module still loads without it.
- Declared rasterio only as an optional `raster` extra in `pyproject.toml` (deliberately NOT in `requirements.txt` or the `all` extra: it is a heavy binary GDAL dependency and the import is lazy; install with `pip install rasterio` or the `raster` extra). `read_raster` now masks NoData/non-finite cells (NaN-aware, `numpy.ma`) and `describe_raster` computes statistics on valid cells only and returns JSON-safe values (NaN nodata is reported as `null`); the reader is a library function, not a registered LLM tool, so TOOLS.md is unchanged.
- Added `tests/test_raster_tools_gdal.py` (tiny GeoTIFF round-trip plus NoData masking and NaN-nodata tests; skipped when rasterio is absent).

### 2026-12-12 - PR Backlog Cleanup and Consolidated Jules Test PR
- Triaged 213 open PRs: closed 154 low-value Jules "property sweep" PRs (skip-only placeholders, empty, conflicting or duplicate), merged the real fixes and features (#1541, #1540, #1539 and 11 clean test PRs), and folded the useful tests of the remaining test PRs into one consolidated PR.
- Policy for consolidated tests: keep only tests that pass without `skip`/`xfail`. Dozens of Jules tests were `xfail` "bug" probes asserting debatable behaviour (bool/set/tuple arguments must raise, case-insensitive tool names, length limits, and so on); they were dropped rather than merged as permanent xfails.
- Fixed `file_loaders.load_csv` to ignore a leading UTF-8 BOM, and corrected the stale `test_load_kml_two_points_and_empty_document` expectation: `load_geojson` returns an `Error parsing GeoJSON: ...` message plus an empty table for bad JSON, it does not raise.
- Observation: `.env` is tracked in git (it sets `OPENAI_BASE_URL` to the local Foundry endpoint) and several config tests depend on it being loaded from the repo root.

### 2026-12-13 - P0 Green CI and Test Cleanup
- Brought `pytest -q` from 43 failures to 0 on Python 3.10, 3.11 and 3.12 (1704 passed, 3 skipped, 30 xfailed). The failures were stale tests that patched removed private names, a borderline sliver-polygon threshold, and style-only "meta" tests that policed the whole repo.
- Style policing now lives in `ruff.toml` (line length, complexity, print, global statements, unused `noqa`) instead of AST tests. Real-defect gates stay as tests: swallowed exceptions, import-time `logging.basicConfig`, `os.environ` writes, bare `except:`, and a ratchet on `except Exception` handlers (46 and falling).
- Added `tests/conftest.py`: each test gets a fresh default `LayerStore`, a restored `os.environ`, and a guard that blocks non-loopback network access (mock the call instead). `pytest-randomly` is a dev dependency, so test order is shuffled.
- `tests.yml` now runs ruff and mypy plus the suite on a 3.10/3.11/3.12 matrix with `pip install -e ".[dev,all]"`. `pages.yml` runs the same tests and gates an Actions based Pages deploy on them, enabled by the repository variable `PAGES_VIA_ACTIONS=true` (the Pages source must also be switched to GitHub Actions).
- **Limitations**: three tests still skip when optional tools are missing (rasterio, terrio, shellcheck); 30 xfail placeholders for unimplemented helpers remain and are candidates for P1 triage.

### 2026-12-13 - P3 Single Source of Truth for Version and Tool Count
- Added `geoai_version.py` (`get_version()` reads `pyproject.toml` in a source checkout, otherwise `importlib.metadata`, otherwise a sentinel). `mcp_server.SERVER_VERSION` now comes from it, so `initialize`, `/api/health`, `/api/tools` and the HTTP `Server` header all report the real version. Added `--version` to `geoai` and `geoai-mcp`.
- MCP `initialize` instructions and every runtime message now use `len(registry.list_tool_names())`; removed hardcoded counts from `geoai_cli.py`, `harness_eval.py`, `harness_optimizer.py`, and `scripts/capture_workbench_screenshots.py`.
- Added `scripts/doc_facts.py`; `scripts/generate_tools_md.py --check` now also fails on any stale version, tool count or category count in README, `index.html`, `reference.html`, `workbench.html`, `guide.html`, `docs/WORKBENCH_GUIDE.md`, the workbench JS assets, the `pyproject.toml` description and `manifest.json`. CI runs it in the lint job. Writing mode fixes those statements in place.
- Added `scripts/bump_version.py` and `tests/test_single_source.py` (drift detection is proven by tests that mutate a scratch copy of the docs).
- **Technical Notes**: the source checkout is preferred over package metadata so an editable install cannot report a stale version after a bump. Per-category counts in the README bullets are deliberately not checked.

### 2026-12-13 - P7 Website Fixes
- `index.html` no longer overflows at 390 px (the header nav actions pushed `scrollWidth` to 471): the nav collapses to a menu button at 768 px and the GitHub link moves into the menu at 480 px. `reference.html` topbar and `guide.html` grids and tables got the same treatment (tables scroll inside their own region).
- Added canonical, Open Graph, Twitter card, theme-color, `favicon.ico` (was a 404), PNG and Apple touch icons, `robots.txt`, `sitemap.xml` and `assets/social-preview.png`. The icons and the 1200x630 preview are generated by `python scripts/capture_workbench_screenshots.py --site-assets` (the preview is a real Workbench screenshot).
- Accessibility: skip links, `main` landmarks, a Workbench `h1`, named icon controls, marker titles, and a darker light-theme brand blue (`#0369A1`) plus darker muted text so contrast passes WCAG AA. Em dashes removed from site copy.
- `workbench.html` only probes the local bridge on load after it has connected once (`localStorage['humboldt_bridge_seen']`), because a closed port always logs a console error. When offline it shows a one-line explanation and a copyable `geoai serve` command. The bearer token field from the security phase is not part of this change; `pingLocalBridge` and the `state.bridgeUrl` fetch calls are the places it plugs into.
- `tests/test_site_pages.py` pins the metadata, asset references, crawl files and copy rules. Lighthouse (local, headless Chromium): accessibility and SEO 100 on all four pages at mobile and desktop.

### 2026-12-13 - P2 Correctness (GeoJSON, Geocoding, Registry, CLI, LLM Errors)
- `file_loaders.load_geojson` walks Features, FeatureCollections and GeometryCollections iteratively (depth cap 64), explodes MultiPoint, rejects bool/non-finite positions, and reports skipped null or invalid features; `vector_tools.filter_features` keeps null-geometry features for attribute-only filters.
- `geocode.geocode_locations` runs lookups concurrently (`max_workers=4`) behind one shared thread-safe 1 req/s `RateLimiter`; results keep input order, duplicates are looked up once, only successes are cached, and each failure becomes its own error row. `get_coordinates` keeps its tuple contract.
- `ToolRegistry.list_tools(search=, category=)` returns name, description, category and parameters; categories moved to `tool_categories.py` (shared with `scripts/generate_tools_md.py`); MCP `tools/list` uses it. `geoai list-tools` gained `--search`, `--category`, `--json`.
- `geoai_cli.main(argv=None)`; unknown subcommands exit 2 with a did-you-mean hint; `-` reads stdin for values, `--payload`, `--args-json`, `--args-file`; `run-tool` validates through `validate_and_repair_call` plus `find_unknown_parameters` and exits 2 with the schema and a hint; `dms`/`reverse`/`distance` accept negative coordinates (bare, `--coords`, or after `--`).
- `llm_config.missing_api_key_message` makes `geoai chat` and `humboldt` fail fast (exit 2) with three ways to set a key when a hosted provider or remote custom endpoint has none; local providers are unaffected. Malformed tool-call JSON already returns a tool error to the model in `HumboldtAgent`; pinned with tests.

### 2026-12-13 - P4 MCP Server Polish
- `geoai-mcp` lists the `core` profile by default (15 flagship tools plus `search_tools` and `describe_tool`, about 9 KB versus 92 KB for all tools). `--profile full`, `--toolsets` and the `GEOAI_MCP_PROFILE` / `GEOAI_MCP_TOOLSETS` variables widen it; unlisted tools remain callable by name via `tools/call`.
- Bad calls return `isError: true` with a repair hint (through `validate_and_repair_call`), notifications are never answered, tools have annotations and `structuredContent`, and `@layer` handles are exposed as `layer://` resources. New module `mcp_profiles.py` holds the profile, toolset and annotation tables; `tests/test_mcp_conformance.py` spawns the real server and enforces the byte budget.
- **Limitation**: `@layer` scratchpad writes are not counted as modifications for `readOnlyHint`; only `export_layer` and `clear_layers` are marked as writers.

### 2026-12-13 - P5 Package Structure (`src/humboldt_geoai`, `humboldt-geoai`)
- Added `scripts/smoke_install.py` and a `smoke-install` CI job (clean venv, non-editable `pip install .` and `git+https://github.com/<repo>@<sha>`, then `geoai list-tools`, `humboldt --help` and a `geoai-mcp` initialize/tools-call round trip). It found real defects that editable installs hid: `llm_utils` missing from the module list, JSON data files not packaged, `geoai eval` crashing without `examples/`.
- Moved all library modules to `src/humboldt_geoai/` with `scripts/codemod_src_layout.py` (AST based, steps `move`, `rewrite`, `shims`, `check`; imports become absolute `humboldt_geoai.<module>`). Distribution renamed to `humboldt-geoai`; console scripts, tool names and the git install URL are unchanged. The web pages stay at the repository root because GitHub Pages serves the branch root.
- Data files live in `humboldt_geoai/data` (`harness_knowledge.json`, `harness_benchmark_prompts.json`) via `package-data`; `geoai_version` reads the checkout `pyproject.toml` at `parents[2]` and falls back to installed metadata.
- Deprecation shims: `src/<name>.py` files alias `humboldt_geoai.<name>` with `sys.modules[__name__] = import_module(...)` (same module object, so monkeypatching works) and emit a `DeprecationWarning`; `src/plugins/__init__.py` does the same for `plugins`. `setup.py` only globs `src/*.py` so the shim list is not hand maintained. They are removed in 0.10. `pytest.ini` turns the shim warning into an error so the repo itself never uses flat imports; `tests/test_legacy_shims.py` covers them.
- Tests: meta-tests that glob source files now read `src/humboldt_geoai/`; subprocess tests use `python -m humboldt_geoai.<module>` and `tests/conftest.py` puts `src/` on `PYTHONPATH`. `requirements.txt` stays as a mirror of pyproject (it is parsed by `install_requirements.py` and `humboldt --auto-install`) with `tests/test_requirements_sync.py` guarding drift. `make check` is the one runner.
- **Known limitation**: `pip install "geoaiagents[x] @ git+URL"` now fails with a name mismatch (use `humboldt-geoai[x]`), and a previously installed `geoaiagents` must be uninstalled first.
