# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Entries before 0.9.0 were backfilled from the dated development log that used to live in `AGENTS.md`. Dates are the day the work landed on `main`; no git tags exist for versions before 0.9.0.

## [Unreleased]

- **Houston / Harris County FEMA Flood Risk vs. Population Density Case Study (`workbench.html`, `index.html`, `assets/cases/houston-flood-*`, `scripts/build_houston_flood_zcta.py`):**
  - Added reproducible equal-area (`EPSG:5070`) pipeline fetching live US Census TIGERweb Harris County (`FIPS 48201`), 2020 Census `ZCTA5` (`POP100`/`AREALAND`), Incorporated Places/CDPs, FEMA National Flood Hazard Layer Reduced Set (`SFHA_TF='T'`, dissolved before clipping), FEMA National Risk Index Census Tracts (area-weighted inland `IFLD` + coastal `CFLD` flood Expected Annual Loss USD), and OpenFEMA v2 Disaster Declarations Summaries.
  - Added `?case=houston-flood-zcta` (plus `houston-flood`, `harris-flood`, `fema-flood` aliases) with colorblind-safe `YlOrRd` choropleth, 5-metric switcher (`sfha_share_pct`, `est_pop_in_sfha`, `pop_density_sqmi`, `nri_flood_eal_usd`, `floodway_share_pct`), non-interactive dissolved SFHA overlay, Harris County KPI strip, per-ZCTA popup with `"Share this ZCTA"`, and clean layer switching between Austin and Houston case studies.

- **USGS Earthquakes & Antimeridian Buffer Fix (`workbench.html`):**
  - Added RFC 7946 antimeridian-safe geodesic buffer helper (`buildGeodesicBufferGeometry`) using Sutherland-Hodgman half-plane splitting so buffers near `+/-180` longitude (e.g., Fiji, Tonga, Alaska) become valid `MultiPolygon` geometries instead of horizontal world-spanning streaks.
  - Upgraded browser `query_earthquakes` to honor `days`, `lat`/`lon`/`radius_km`, and `bbox` arguments to match the Python tool schema.
  - Added magnitude-scaled seismic marker styling (`quakes-points`) with formatted popups, non-interactive `impact-buffer` and `hull-envelope` overlays so hulls/buffers never block marker clicks, and mission z-ordering that leaves `@usgs_quakes_1` (and `@nasa_eonet_1`) active in the Attribute Table and framed cleanly.

- **Harness Upgrade Sprint: Spatial Auditor, Civic Overlay Tools (161 -> 164), Native LLM Clients & Trace Mining (`spatial_auditor.py`, `civic_overlay_tools.py`, `llm_clients.py`, `agent_harness.py`, `harness_optimizer.py`, `geoai_cli.py`):**
  - Added post-tool spatial sanity and methodology auditor (`spatial_auditor.py`) wired directly into `HumboldtAgent._execute_tool_call()`, flagging geographic CRS area/buffer math (`EPSG:4326`), undissolved overlapping polygon double-counting, undecoded integer coded domains, small-population denominators (`<500`), uniformly null/zero fields, and out-of-bounds/null geometries; counts surface in telemetry and mission reports.
  - Added 3 general-purpose zero-API-key tools (`civic_overlay_tools.py`, bumping registry `161 -> 164`): `query_arcgis_featureserver` (paginated HTTPS GeoJSON + automatic `?f=pjson` coded-value domain inspection/decoding), `query_census_tiger_boundaries` (CBSA, County, 2020 ZCTA5 with `POP100`/`HU100`/`AREALAND`, Place, CDP), and `compute_per_capita_overlay` (equal-area projection, unclipped dissolve before clipping, per-1,000 and m2/capita metrics, low-pop exclusion, and quantile breaks).
  - Added native `AnthropicClient`, `GeminiNativeClient`, and `OllamaNativeClient` adapters plus `create_llm_client()`, `extract_token_usage()`, and `estimate_cost_usd()` (`llm_clients.py`, `llm_config.py`, `geoai_cli.py`, `humboldt.py`), replacing rough heuristics with real provider token/cost telemetry inside `HumboldtAgent`.
  - Extended `mine_trace_lessons()` and added `geoai eval --traces [PATH]` to turn real tool failures and spatial audit warnings in `traces.jsonl` into structured regression diagnostics.
- **Austin Metroplex Parks per Capita by ZCTA Case Study & Upgraded Shareable URLs (`workbench.html`, `index.html`, `assets/cases/`, `scripts/build_austin_parks_zcta.py`):**
  - Added reproducible equal-area (`EPSG:5070`) data pipeline fetching live US Census TIGERweb CBSA `12420` (Austin-Round Rock-San Marcos MSA), 2020 Census `ZCTA5` polygons with `POP100`, Census Places/CDPs, and unclipped Trust for Public Land ParkServe polygons filtered strictly to verified `park_access = 3` (`Open Access`) and dissolved before clipping (`91` ZCTAs, `86` residential >= 500 residents, `2,297,588` population, `103,857.0` dissolved Open Access park acres, metro `45.2` ac/1k, median ZCTA `15.75` ac/1k, `54/86` meeting NRPA `10.8` ac/1k, `14/86` below WHO `9 m2/cap`).
  - Added colorblind-safe `YlGnBu` choropleth rendering, floating collapsible legend with metric switcher (`park_acres_per_1000`, `park_sqm_per_capita`, `park_acres`, `park_share_pct`, `pop_2020`), metro KPI strip, top 150 Open Access park footprints overlay, and per-ZCTA `"Share this ZCTA"` popup links.
  - Upgraded shareable URLs to support `?case=`, `?metric=`, `?zcta=`, `?data=<https-geojson>`, and `?choropleth=<field>`, plus address-bar `history.replaceState` sync and a collapsible public HTTPS GeoJSON share option in `#share-dialog`.
- **GA4-Driven Workbench UX Sprint (`workbench.html`, `index.html`, `assets/humboldt-analytics.js`):**
  - Auto-expanded the Copilot panel on mobile/compact screens when switching to `BYO LLM` or `Local Python` mode, and added 1-click browser demo fallbacks (`fallbackToBrowserDemo`) inside both setup panels so users without keys or a local bridge never hit a dead end.
  - Added a contextual post-draw action bar (`#draw-next-bar`) right after drawing a point, line, or polygon (`Buffer 10 km`, `Weather Here`, `Air Quality`, `GBIF Species`, `Export GeoJSON`).
  - Added 1-click instant live demo mission links (`#hero-live-missions`) under the homepage hero CTA and tracked `?preset=` clicks as `mission_<slug>` in GA4.
- **Guided workbench setup for the local bridge (`workbench_server.py`, `workbench.html`, `scripts/doc_facts.py`):**
  - Added `GET /api/doctor` to the bridge (bearer token required, same origin and host guards as every other endpoint). It returns the Python version, the core and optional dependency split from `doctor.py`, the registry tool count, and the single `python -m pip install ...` command that installs whatever is missing. No network probes and no MCP self-test, so the page can poll it cheaply.
  - Replaced the one-line offline hint in the workbench with a "Get connected in 4 steps" panel: install Python 3.10+, install Humboldt with `pip install "git+https://github.com/sounny/humboldtgeoai.git"`, start `geoai serve` and paste the printed token, then connect. While the panel is open the page retries the bridge every 3 seconds and connects on its own.
  - When the bridge is connected but packages are missing, a second panel names each missing package in plain language, shows the one fix command with a copy button, and offers a re-check button backed by `/api/doctor`.
  - Extended `scripts/doc_facts.py` so the generator now governs the hyphenated and prose tool-count statements ("150-Tool Runner", "150 geospatial and remote sensing tools", the runner filter's "(150)", and similar) and rewrote every stale 150 count across the site and docs to 161, including the README badge and prose. The runner filter's "All Toolboxes" option is also refreshed from the live catalog at runtime.
- **Shareable One-Click Workbench Mission URLs & Share Dialog (`workbench.html`, `assets/workbench-help.js`, `assets/humboldt-analytics.js`):**
  - Added deep-link URL launching (`?preset=usgs-quakes`, `iss-track`, `nasa-eonet`, `gbif-species`, `city-corridor`, single presets, `?q=`, `?basemap=`, `?lat=&lon=&z=`) that runs zero-key multi-step browser workflows automatically on load without triggering the first-visit tour popup.
  - Added a first-run floating 1-tap mission launcher (`#quick-mission-banner`) and Copilot mission pills so first-time desktop and mobile users get a multi-step map result in one tap.
  - Added a topbar `Share` button (`#share-btn`) and modal (`#share-dialog`) to generate, copy, natively share, or post mission links to LinkedIn without ever exposing keys, tokens, or local files.

### Added

- **11 supervised-learning tools based on *Geospatial Supervised Learning using R* (Maxwell, Farhadpour, and Solouki).** Implemented in `spectral_tools.py`, `ml_tools.py`, and `gslr_raster_tools.py` under `src/humboldt_geoai/`: `spectral_indices` and `principal_components` (Ch. 2), `apply_convolution` and `terrain_parameters` (Ch. 2), `lidar_metrics` (Ch. 5), `zonal_statistics` (Ch. 7), `assess_classification` (Ch. 8), `fit_linear_regression` (Ch. 8-9), `train_random_forest` with out-of-bag accuracy and permutation importance (Ch. 10), `cross_validate` (Ch. 13-14), and `spatial_cross_validate` with spatial block and leave-location-out resampling (Ch. 15). Pure standard-library implementations with explicit seeds for reproducibility.

## [1.0.0] - 2026-12-17

### Added

- **12 Pro GIS & Remote Sensing tools (138 -> 150 tools across 14 categories).**
  - `geoprocessing_pro_tools.py` (+6): `create_fishnet_and_graticule`, `polygon_to_centerline_and_skeleton`, `spatial_index_join_nearest_k`, `split_polygon_by_lines`, `calculate_service_area_isochrone_network`, and `generate_spatial_report_markdown`.
  - `remote_sensing_pro_tools.py` (+6): `compute_glcm_texture_features`, `raster_otsu_and_adaptive_threshold`, `raster_morphological_filter`, `calculate_confusion_matrix_accuracy`, `calculate_raster_slope_position_landforms`, and `extract_raster_profile_transect`.
- **Autonomous Missions, SSE Streaming & Session Persistence (`agent_harness.py`, `session_store.py`).**
  - `SessionStore` persists multi-turn agent and mission sessions as JSON transcripts with Markdown export.
  - `HumboldtAgent.stream_turn()` emits live `route`, `tool_start`, `tool_end`, `reply`, and `done` events, with consecutive-failure loop detection.
  - `HumboldtAgent.run_mission()` decomposes complex geospatial goals into a step plan, tracks telemetry (`step_count`, `tool_calls_count`, `cache_hits`, `repairs_count`), and produces a structured Markdown report.
- **Full MCP Prompts, Logging, Framed Stdio, Client Config & HTTP Endpoint (`mcp_server.py`).**
  - Implemented `prompts/list` and `prompts/get` (6 geospatial workflow templates), `logging/setLevel`, `Content-Length` framed stdio transport alongside NDJSON, and `build_mcp_client_config()` supporting `claude`, `cursor`, `vscode`, `antigravity`, and `gemini`.
  - Added `POST /mcp` Streamable HTTP JSON-RPC endpoint (returning `202 Accepted` for notifications) in `workbench_server.py`.
- **CLI & REPL Expansion (`geoai_cli.py`, `humboldt.py`).**
  - Added `geoai mission <goal>` (`--report PATH`, `--max-steps`, `--json`), `geoai mcp-config` (`--client`, `--profile`, `--workspace`, `--out`), and `geoai sessions` (`list`, `show`, `export`).
  - Added interactive `humboldt` REPL slash commands (`/help`, `/layers`, `/inspect`, `/tools`, `/mission`, `/doctor`, `/save`) backed by `SessionStore` and `ToolResponseCache`, and removed dead `_request_completion`.
- **Workbench SSE Streaming, Mission UI & Container Packaging (`workbench.html`, `assets/workbench-agent.js`, `workbench_server.py`, `Dockerfile`, `docker-compose.yml`).**
  - Added `POST /api/chat/stream` (SSE), `POST /api/mission`, `GET /api/sessions`, and `GET /api/sessions/<id>` behind the existing origin and bearer-token security guards.
  - Wired SSE streaming (`POST /api/chat/stream` with `POST /api/chat` fallback) and Mission mode (`#mission-mode-toggle` and `#local-mission-btn` calling `POST /api/mission`) into `workbench.html` and `assets/workbench-agent.js`.
  - Updated `Dockerfile` and `docker-compose.yml` for `humboldt-geoai` with `GEOAI_BRIDGE_TOKEN` support.

### Changed

- Updated `geo_cache.py`, `tool_categories.py`, `harness_benchmark_prompts.json`, and `harness_knowledge.json` for 150-tool coverage (`Recall@12=1.0`, `MRR=1.0` on train; ~91.6% schema token reduction).
- Bumped package version, MCP server version, catalog metadata, and documentation to `1.0.0`.

## [0.9.0] - 2026-12-13

The rework release: a green and gated CI, a security pass, a real Python package, a single source of truth for the version and tool count, a smaller default MCP surface, and honest routing benchmarks.

### Upgrade notes
- **The distribution was renamed from `geoaiagents` to `humboldt-geoai`.** Uninstall the old name and reinstall: `pip uninstall geoaiagents`, then `pip install "git+https://github.com/sounny/humboldtgeoai.git"`. Both distributions install the same console scripts, so leaving the old one in place causes conflicts. Extras follow the new name (`pip install "humboldt-geoai[all] @ git+..."`). Command names (`geoai`, `humboldt`, `geoai-mcp`, `geoai-web`), tool names and the install URL are unchanged.
- **The flat import shims are removed in 0.10.** `import geocode`, `import tool_registry`, `import plugins.example_plugin` and the like keep working in 0.9 through shims in `src/` that emit a `DeprecationWarning`. Switch to `import humboldt_geoai.<module>`.
- `geoai-mcp` now lists the `core` profile by default (17 tools instead of every tool). Use `--profile full` for the old behavior; every tool stays callable by name either way.
- Releases are built from tags: pushing a `v*` tag builds the sdist and wheel and attaches them to a GitHub release. Nothing is published to PyPI yet.

### Added
- `geoai doctor`: checks the Python version, core and optional dependencies, the LLM settings (never printing keys), network reachability of Nominatim, Open-Meteo, USGS and Overpass, and a real MCP initialize / tools/list / tool call round trip. `--offline`, `--json` and `--skip-mcp` are available. Issue forms for bugs ask for its output.
- Held-out routing benchmark (`humboldt_geoai/data/harness_heldout_prompts.json`): 135 hand-written paraphrases, 13 multi-tool, 15 ambiguous and 20 negative prompts that `geoai optimize` never reads. `geoai eval` now reports the train split and the held-out split separately; on this release the held-out paraphrase Recall@12 is 0.81 and Top-1 is 0.51 (train: 1.00 for both, because it is tuned on). `workbench.html` shows the held-out numbers in the audit log.
- 18 tools since 0.8.0 (120 to 138), all offline or keyless: `query_inaturalist_observations`, `query_country_profile`, `query_fema_disaster_declarations`, `query_usgs_point_elevation`, `calculate_line_sinuosity_metrics`, `spatiotemporal_dbscan`, and 12 analytical parity tools modeled on ArcPy, PyQGIS and Rust GIS (`minimum_bounding_geometry`, `offset_lines`, `snap_geometries`, `line_intersections`, `eliminate_sliver_polygons`, `merge_layers`, `central_tendency_metrics`, `tabulate_intersection`, `locate_points_along_route`, `euclidean_distance_raster`, `raster_aggregate_resample`, `hypsometric_analysis`).
- Hybrid bridge agent in the workbench (`assets/workbench-agent.js`, `assets/workbench-help.js`): Command Palette, Help Center, tour, and the illustrated guide (`guide.html`, `docs/WORKBENCH_GUIDE.md`).
- `read_raster` and `describe_raster` (rasterio, optional `raster` extra) and an optional `terrio` extra with a conformance test; neither is a dependency of the core install.
- `geoai --version` and `geoai-mcp --version`; `geoai_version.get_version()` is the single reader of the version (`pyproject.toml` in a source checkout, otherwise installed metadata).
- `scripts/bump_version.py` and `scripts/doc_facts.py`; `python scripts/generate_tools_md.py --check` now fails on any stale version, tool count or category count in the README, web pages, workbench assets, `manifest.json` and `pyproject.toml`, and CI runs it.
- `ToolRegistry.list_tools(search=, category=)` and `geoai list-tools --search --category --json`.
- `docs/` index, architecture diagram, MCP client guide and a tool-writing tutorial; `CITATION.cff` updated for the new name; GitHub issue forms; release workflow.
- Website: social and SEO metadata, favicon set, `robots.txt`, `sitemap.xml`, skip links and landmarks, WCAG AA contrast; Lighthouse accessibility and SEO score 100 on the four pages.

### Changed
- Package structure: the library moved into the `humboldt_geoai` package under `src/` (data files in `humboldt_geoai/data`, plugins in `humboldt_geoai/plugins`). Packages are discovered from `src/` instead of a hand-written `py-modules` list.
- Root clutter removed (`plan.md`, `submit.py`, `tox.ini`, `requirements-dev.txt`); `ideas.md` moved to `docs/`; the `Makefile` is the single task runner and `requirements.txt` is a documented mirror of `pyproject.toml`. The dated development log moved from `AGENTS.md` into this file; `AGENTS.md` now holds short working rules.
- MCP server (`mcp_server.py`, new `mcp_profiles.py`): `tools/list` defaults to the `core` profile (15 flagship tools plus `search_tools` and `describe_tool`, about 9 KB instead of 92 KB); `--profile full`, `--toolsets` and `GEOAI_MCP_PROFILE` / `GEOAI_MCP_TOOLSETS` list more. Unknown tools, bad arguments and tool failures return `isError: true` with a repair hint; notifications never get a response. Tools carry annotations, JSON output adds `structuredContent`, and `@layer` handles are `layer://` resources. `tests/test_mcp_conformance.py` spawns the real server and enforces a 15 KB budget.
- CLI: unknown subcommands exit 2 with a did-you-mean hint; `-` reads stdin for values, `--payload`, `--args-json` and `--args-file`; `run-tool` validates arguments against the tool schema and exits 2 with the parameters and a hint; `dms`, `reverse` and `distance` accept negative coordinates; `geoai chat` and `humboldt` fail fast with three ways to set a key when a hosted provider has none.
- Geocoding runs lookups concurrently behind one shared 1 request per second rate limiter, keeps input order, looks duplicates up once, and reports each failure as its own row.
- CI: ruff, mypy and the suite run on Python 3.10, 3.11 and 3.12; test order is shuffled (`pytest-randomly`); tests get an isolated layer store and environment and cannot reach the network unless mocked; style policing moved from meta tests into `ruff.toml`; Pages deploys are gated on the test job when `PAGES_VIA_ACTIONS=true`; a smoke job installs the built package into a clean venv and runs every console script.

### Deprecated
- The flat import names (`import geocode`, `import tool_registry`, `import plugins.example_plugin`, ...) still work through shims in `src/` that alias the `humboldt_geoai` module and emit a `DeprecationWarning`. They are removed in 0.10.

### Fixed
- `load_geojson` walks Features, FeatureCollections and GeometryCollections (depth capped), explodes MultiPoint, rejects non-finite coordinates, and reports skipped features; `filter_features` keeps null-geometry features for attribute-only filters.
- `dd2dms` keeps the S/W direction for `-0.0` and sub-degree negative values; `load_csv` ignores a leading UTF-8 BOM; malformed tool-call JSON is returned to the model as a tool error instead of raising.
- A non-editable install ships every module and the harness JSON data files (`llm_utils` and the data files were missing), and `geoai eval` no longer crashes when the `examples/` fixtures are absent (fixture based workflows and the cache benchmark are reported as skipped).
- The `raster` extra hint printed by `read_raster` named the old distribution; it now says `humboldt-geoai[raster]`.
- `pytest -q` went from 43 failures to 0, and `codespell` passes repo-wide.

### Security
- `geoai serve` bridge: exact-match CORS allowlist (no `*`), `Host` validation against DNS rebinding, `415` for non-JSON POST bodies, a per-run bearer token on every endpoint except `GET /api/health`, the Private Network Access header only for allowed origins, and a new `geoai serve --allow-origin` flag.
- `export_layer` and other file-writing tools are confined to the workspace (or current directory) with a suffix allowlist; `--allow-paths` / `GEOAI_ALLOW_PATHS=1` opt out (`tool_common.safe_output_path`).
- `load_kml` rejects DOCTYPE and entity declarations (XXE, entity expansion) and caps input size.
- `install_requirements.py` validates every requirements line (no option injection), confines the file to the working directory, and calls `pip install --`.
- `.env` is no longer tracked and is gitignored (`.env.example` is the template); gitleaks blocks CI on findings (`.gitleaks.toml`); `SECURITY.md` documents the threat model.

## [0.8.0] - 2026-12-10

### Added
- 12 tools (108 to 120): `run_spatial_pipeline`, `validate_geojson_schema`, `calculate_two_step_fca_accessibility`, `compute_huff_gravity_model`, `calculate_spatial_segregation_indices`, `generate_great_circle_arcs`, `calculate_pca_spectral_bands`, `unsupervised_kmeans_raster`, `analyze_ndvi_phenology_timeseries`, `query_iss_position_and_passes`, `query_sun_moon_ephemeris`, `query_overpass_landuse_summary`.
- `workbench.html`, a full-screen spatial workbench (multi-layer `@layer` stack, drawing tools, drag-and-drop GeoJSON/KML/CSV, live feeds, a searchable tool runner, BYO LLM mode), and `geoai serve`, a localhost bridge so the page can call every Python tool.
- Live ISS and USGS earthquake presets in the `index.html` playground.
- Agent harness (`agent_harness.py`, `harness_eval.py`, `harness_optimizer.py`, `geo_cache.py`): BM25 plus synonym tool routing, pre-execution argument repair and coercion, mid-loop `discover_tools`, JSONL traces, a zero-dependency OpenAI-compatible client, a TTL response cache (72x to 99x on repeats), `geoai eval` and `geoai optimize`, and knowledge externalized to `harness_knowledge.json`. Routing on the 120-tool benchmark went from Top-1 0.93 to 1.00 after one optimizer round (train prompts).

### Fixed
- `calculate_spatial_segregation_indices` parameter naming (`geojson`).

## [0.7.0] - 2026-12-08

### Added
- 28 tools (80 to 108) across nine new modules and two shared helpers (`safe_expression.py`, `tool_common.py`): attribute tools (`summarize_attributes`, `calculate_field`, `attribute_join`), shape and sampling design, raster focal statistics / reclassify / least-cost path / map algebra, FRAGSTATS-style landscape metrics, ordinary kriging and geographically weighted regression, Geary's C and nearest features, planetary geodesy and MGRS / UTM / Maidenhead grid references, and live feeds (GBIF, Wikipedia, aircraft, World Bank, US Census, historical weather, NASA POWER, marine conditions, space weather, NWS alerts, USGS streamgauges, NOAA tides).

### Fixed
- Corrected a contributor's affiliation on the landing page.

## [0.6.0] - 2026-12-04

### Added
- 18 tools (62 to 80) adapted from classic open-source GIS libraries, still with only `requests`, `numpy`, `shapely` and `pyproj` as dependencies: PySAL-style statistics (Local Moran's I, Fisher-Jenks and other classifiers, Ripley's K, contiguity weights, spatial k-means), Turf-style geometry (multi-ring buffers, Chaikin smoothing, line slicing, polygonize, GPS trajectory analysis, street network graph analysis, MCDA) and raster/hydrology tools (Priority-Flood watersheds, contours, zonal statistics, viewshed, Plus Codes, ECEF/ENU).
- Real fixtures for the new tools under `examples/` (hex grid, MCDA, contours, zonal statistics, viewshed).

## [0.5.0] - 2026-12-04

### Added
- 17 tools (45 to 62): `filter_features`, `validate_and_repair_geometries`, `aggregate_points_in_polygons`, `compute_distance_matrix`, concave hull / TIN, geodesic destination, slippy tile conversion, Getis-Ord hot spots, IDW with leave-one-out validation, OLS spatial regression, elevation grid and terrain hydrology, line of sight, OSRM route matrix, `SAVI` / `NDBI` / `MNDWI` / `NDSI` indices, change detection (including dNBR), air quality and flood discharge.
- Interactive API reference (`reference.html`) generated from `assets/tools-catalog.json` and `assets/tools-catalog.js`.

## [0.4.0] - 2026-12-03

### Added
- Live hazard feeds (`hazard_tools.py`: USGS earthquakes, NASA EONET) and offline spatial analysis tools (`spatial_analysis_tools.py`: solar position, Voronoi, Clark-Evans nearest neighbor index, geometry simplification, line interpolation, geohash): 37 to 45 tools. Failures return explicit errors, never fabricated events.
- `--arg KEY=VALUE` and `--args-file PATH` for `geoai run-tool`, which work the same in PowerShell, cmd, bash and zsh.
- `examples/` with real datasets and attribution, `TOOLS.md` generated by `scripts/generate_tools_md.py`, and a rewritten README with a three-step quick start.

## Before 0.4.0

History from the original development log, oldest first. These changes were not versioned.

- **2025-07**: first geocoding (Nominatim) and decimal-degree to DMS tools, the Humboldt terminal agent with OpenAI function calling, the Gradio web chat with Folium maps, file upload for GeoJSON, KML and CSV, a coordinate validation layer, a haversine distance tool, the `OPENAI_MODEL` setting and `--model`, automatic geocoding for "add a point for X" requests, a boundary fetch tool (geoBoundaries), and the first landing page.
- **2026-02**: shared `ToolRegistry` (`tool_registry.py`) and plugin loading through `GEOAI_PLUGIN_MODULES`.
- **2026-03**: unified `geoai` CLI (geocode, reverse, DMS, distance, boundaries, `run-tool`, `chat`).
- **2026-09**: the interactive web playground on GitHub Pages (client-side engine and BYO LLM mode, Leaflet maps, terminal emulator).
- **2026-11**: full audit. Removed all silent synthetic fallbacks (upstream failures now return explicit errors), fixed geospatial bugs (Shapely 2 `STRtree.nearest`, polygon hole areas, UTM zone clamping, sub-degree negative hemispheres, `0.0` coordinates, circular mean aspect, metric KDE, KML namespaces), hardened KML export and HTML output against injection, moved to OpenAI `tools` / `tool_calls`, replaced `scipy` with closed forms, per-session Gradio state, and added the first pytest suite.
- **2026-12-02**: the `@layer` spatial harness (`layer_store.py`, `list_layers`, `inspect_layer`, `export_layer`, `clear_layers`), the zero-dependency MCP server, `llm_config.py` with provider presets (OpenAI, Gemini, OpenRouter, Ollama, Foundry Local), `pyproject.toml` with extras and console scripts, and zero-key Esri basemaps replacing CARTO tiles that now watermark.

[Unreleased]: https://github.com/sounny/humboldtgeoai/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/sounny/humboldtgeoai/releases/tag/v1.0.0
[0.9.0]: https://github.com/sounny/humboldtgeoai/releases/tag/v0.9.0
