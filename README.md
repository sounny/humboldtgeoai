# Humboldt GeoAI (`humboldt-geoai`)

Autonomous spatial agent harness with **138 open-source GIS, geodesy, remote sensing, hydrology, urban accessibility, geostatistics, planetary, and live environment tools**, unified CLI, Python library, and zero-dependency stdio MCP server, live in your browser at **[https://humboldt.sounny.com/](https://humboldt.sounny.com/)**.

[![Live Web Portal](https://img.shields.io/badge/Live%20Web%20Playground-humboldt.sounny.com-38bdf8?style=for-the-badge&logo=leaflet&logoColor=white)](https://humboldt.sounny.com/)
[![Full-Screen Workbench](https://img.shields.io/badge/Spatial%20Workbench-Full%20Screen-0284c7?style=for-the-badge&logo=leaflet&logoColor=white)](https://humboldt.sounny.com/workbench.html)
[![Workbench Guide](https://img.shields.io/badge/Illustrated%20Guide-Step%20by%20Step-6366f1?style=for-the-badge)](https://humboldt.sounny.com/guide.html)
[![Tool Reference](https://img.shields.io/badge/Tool%20Reference-138%20Tools-10b981?style=for-the-badge)](TOOLS.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-6366f1?style=for-the-badge)](LICENSE)

### Full-Screen Spatial Workbench & Hybrid 138-Tool Bridge

Open the full-screen `100vw x 100vh` GIS workspace at **[https://humboldt.sounny.com/workbench.html](https://humboldt.sounny.com/workbench.html)** (`workbench.html`, with an 8-tab `?` Help Center, first-visit tour, `Ctrl+K` Command Palette, collapsible tool-call cards, and step-by-step **[Illustrated Guide](guide.html)** / **[docs/WORKBENCH_GUIDE.md](docs/WORKBENCH_GUIDE.md)**) to stack multiple `@layer` outputs, draw Points/Lines/Polygons, drag-and-drop GeoJSON/KML/CSV files, run live browser feeds, and execute hybrid **BYO LLM** workflows that automatically merge top-12 `/api/route` Python tools with the 16 browser tools when connected.

To unlock all **138 Python tools** directly inside the browser workbench via localhost HTTP:

```bash
pip install -e .
geoai serve --port 8765
```

`geoai serve` prints a one-time bridge token; paste it into the workbench **Token** field. The bridge only accepts loopback `Host` headers, allows CORS only from `https://humboldt.sounny.com` and its own loopback origins (add more with `--allow-origin http://localhost:8000`), and requires `Content-Type: application/json`. Tools that write files (for example `export_layer`) are confined to the workspace; pass `--allow-paths` (or set `GEOAI_ALLOW_PATHS=1`) to lift that. See [SECURITY.md](SECURITY.md).

## Quick Start (3 Steps)

1. **Requirement:** Python **3.10 or newer**.
2. **Install directly from GitHub:**
   ```bash
   pip install "git+https://github.com/sounny/humboldtgeoai.git"
   ```
3. **List tools and run one right away** (no API key or internet required):
   ```bash
   geoai list-tools
   geoai run-tool calculate_solar_position --arg "lat=48.5734" --arg "lon=7.7521"
   ```
   This prints a JSON report with the current solar elevation and azimuth (degrees clockwise from North), equation of time, UTC sunrise, solar noon, sunset, and day length for Strasbourg.

## Choose How to Use It

| Mode | What you need | First command / link |
|---|---|---|
| **Browser playground** | Any modern web browser (zero install) | Open [https://humboldt.sounny.com/](https://humboldt.sounny.com/) |
| **Command line (`geoai`)** | Core install (Python 3.10+) | `geoai run-tool geohash_convert --arg "lat=48.5734" --arg "lon=7.7521" --arg "precision=7"` |
| **AI chat in terminal (`humboldt`)** | `[llm]` extra + one LLM key (or local Ollama) | `humboldt --provider gemini` |
| **Inside an AI app via MCP (`geoai-mcp`)** | Core install + MCP client (Claude, Cursor, VS Code, Antigravity) | Configure `geoai-mcp` (see [Use Inside AI Apps (MCP)](#use-inside-ai-apps-mcp)) |
| **Python library** | Core install | `python -c "import humboldt_geoai.tool_registry as tr; print(len(tr.create_registry().list_tool_names()))"` |

## Install Options

### Recommended: Use a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install "git+https://github.com/sounny/humboldtgeoai.git"
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install "git+https://github.com/sounny/humboldtgeoai.git"
```

### Package Extras

- **Core CLI + MCP server** (lightweight: `numpy`, `shapely`, `pyproj`, `requests`):
  ```bash
  pip install "git+https://github.com/sounny/humboldtgeoai.git"
  ```
- **Add AI terminal chat (`[llm]`)** (adds `openai` client + `geopy`):
  ```bash
  pip install "humboldt-geoai[llm] @ git+https://github.com/sounny/humboldtgeoai.git"
  ```
- **Add Gradio + Folium web chat UI (`[web]`):**
  ```bash
  pip install "humboldt-geoai[web] @ git+https://github.com/sounny/humboldtgeoai.git"
  ```
- **Everything (`[all]`):**
  ```bash
  pip install "humboldt-geoai[all] @ git+https://github.com/sounny/humboldtgeoai.git"
  ```

### Developer Install (From Cloned Repo)

```bash
git clone https://github.com/sounny/humboldtgeoai.git
cd humboldtgeoai
pip install -e ".[all,dev]"
```

Console commands installed: `geoai`, `humboldt`, `geoai-mcp`, `geoai-web`.

### Package Layout and Upgrading

The library is the `humboldt_geoai` package under `src/` (for example `humboldt_geoai.tool_registry`); the web pages (`index.html`, `workbench.html`, `guide.html`, `reference.html`) stay at the repository root for GitHub Pages. Module names in this README (for example `vector_tools.py`) refer to modules inside `src/humboldt_geoai/`.

The distribution was renamed from `geoaiagents` to `humboldt-geoai`; command names and tool names are unchanged. If you installed the old name, run `pip uninstall geoaiagents` first, because both distributions install the same console scripts. The old flat imports (`import geocode`, `import plugins.example_plugin`) still work for one minor release through deprecation shims that emit a `DeprecationWarning` and are removed in 0.10; use `import humboldt_geoai.geocode` instead.

## Running Tools from the Command Line

Use `--arg "key=value"` so your commands work identically in PowerShell, cmd, bash, and zsh without nested quote escaping. Wrap each `--arg` in double quotes — values that are valid JSON (numbers, booleans, arrays) are parsed automatically, and everything else stays a string:

```bash
geoai run-tool detect_optimal_utm --arg "latitude=48.5818885" --arg "longitude=7.7510521"
geoai run-tool geohash_convert --arg "geohash=u4pruydqqvj"
geoai run-tool query_earthquakes --arg "min_magnitude=4.5" --arg "days=7" --arg "limit=10"
```

For large inputs (like a 2D elevation matrix), pass a JSON file with `--args-file`:

```bash
geoai run-tool calculate_slope_aspect_hillshade --args-file examples/args/slope_vosges_grid.json
```

Inspect any tool's exact parameters before running it:

```bash
geoai describe-tool buffer_geometry
```

`run-tool` checks your arguments against the tool schema before running it. A misspelled parameter, a missing required one, or a wrong type exits with status 2 and prints the tool's parameters plus a hint on stderr. Find tools by keyword or category, and use `-` to read any value from stdin:

```bash
geoai list-tools --search "elevation"
geoai list-tools --category "Surface & Terrain" --json
echo "48.8566, 2.3522" | geoai dms -
geoai dms --coords=-33.9,151.2          # values that start with a minus sign
```

### Chaining Layers with `--workspace` and `@layer`

Pass `--workspace` to persist GeoJSON outputs between commands, `--save-as` to name a layer, and `@layer` (or `@last`) in downstream commands instead of copying raw coordinates (using the real datasets in [examples/](examples/README.md)):

```bash
# 1. Buffer Strasbourg tram stops by 500 m and save as @tram_500m
geoai --workspace ./.geoai_layers run-tool buffer_geometry \
  --arg "geojson=examples/strasbourg_tram_stops.geojson" \
  --arg "distance_meters=500" \
  --save-as tram_500m --compact

# 2. Measure true WGS84 ellipsoidal areas on @tram_500m
geoai --workspace ./.geoai_layers run-tool calculate_geodesic_geometry \
  --arg "geojson=@tram_500m"

# 3. Export @last to a standalone interactive Leaflet map
geoai --workspace ./.geoai_layers run-tool export_layer \
  --arg "layer=@last" \
  --arg "output_path=tram_500m.html"

# List or clear workspace layers
geoai --workspace ./.geoai_layers layers
geoai --workspace ./.geoai_layers layers --clear

# Audit schemas, BM25 top-K tool routing (-89.8% schema tokens), arg coercion/repair, E2E workflows, and TTL cache
geoai eval

# Run closed-loop regression-gated optimization over harness_knowledge.json
geoai optimize --apply
```

## Self-Improving Agent Harness (`agent_harness.py`, `harness_optimizer.py`, `geo_cache.py`)

Humboldt loads externalized domain knowledge from `humboldt_geoai/data/harness_knowledge.json`, routes queries dynamically via BM25 instead of stuffing all 138 schemas into every prompt, normalizes all parameter JSON Schemas at registration (`0` missing types or descriptions), repairs parameter aliases/types/enums (`"500"` -> `500`, `"ROUND"` -> `"round"`, `lat` -> `latitude`), injects live `@layer` context, caches deterministic responses in SQLite/LRU TTL (`geo_cache.py`), supports mid-loop `discover_tools(query)`, and runs OpenAI/Gemini/OpenRouter/Ollama/Foundry Local via zero-dependency HTTP (`POST /chat/completions`) and localhost `POST /api/chat`, `GET`/`POST /api/route`, `GET /api/eval`, and `POST /api/optimize`.

## Use Inside AI Apps (MCP)

Humboldt includes a zero-dependency JSON-RPC 2.0 stdio MCP server for all **138 tools** (plus plugins) with `@layer` chaining.

Sending every schema on each `tools/list` costs about 92 KB (roughly 23k tokens), so the server lists a small **core** profile by default: 15 flagship tools plus two meta tools, `search_tools` and `describe_tool`, in about 9 KB. Every other tool stays callable by name through `tools/call`, and `search_tools` finds them by keyword.

| Profile | Lists | `tools/list` size | Select with |
|---|---|---|---|
| `core` (default) | 15 flagship tools + `search_tools` + `describe_tool` | about 9 KB | nothing, or `--profile core` |
| `full` | all 138 tools + 2 meta tools | about 100 KB | `--profile full` or `GEOAI_MCP_PROFILE=full` |
| toolsets | the toolsets you name (`core`, `io`, `vector`, `geodesy`, `stats`, `terrain`, `network`, `raster`, `live`, `offline`, `layers`, `other`) | varies | `--toolsets core,terrain` or `GEOAI_MCP_TOOLSETS=core,terrain` |

Tools carry MCP annotations (`readOnlyHint`, `openWorldHint` for live-network tools, `destructiveHint` for `clear_layers`), results include `structuredContent` for JSON output, failed calls return `isError: true` with a repair hint, and stored `@layer` handles are readable as `layer://<name>` resources.

If `geoai-mcp` is on your PATH (always use an **absolute path** for `--workspace` because GUI apps start MCP servers from arbitrary working directories), the default **core** profile:

```json
{
  "mcpServers": {
    "humboldt-geoai": {
      "command": "geoai-mcp",
      "args": ["--workspace", "/absolute/path/to/geoai_layers"]
    }
  }
}
```

The **full** profile (every tool listed, larger context cost):

```json
{
  "mcpServers": {
    "humboldt-geoai": {
      "command": "geoai-mcp",
      "args": ["--profile", "full", "--workspace", "/absolute/path/to/geoai_layers"]
    }
  }
}
```

Or without the console script, using the absolute path to the Python interpreter of the environment where Humboldt is installed:

**Windows:**
```json
{
  "mcpServers": {
    "humboldt-geoai": {
      "command": "C:\\path\\to\\venv\\Scripts\\python.exe",
      "args": ["-m", "humboldt_geoai.mcp_server", "--workspace", "C:\\path\\to\\geoai_layers"]
    }
  }
}
```

**macOS / Linux:**
```json
{
  "mcpServers": {
    "humboldt-geoai": {
      "command": "/path/to/venv/bin/python",
      "args": ["-m", "humboldt_geoai.mcp_server", "--workspace", "/path/to/geoai_layers"]
    }
  }
}
```

Where to add this configuration:
- **Claude Desktop:** **%APPDATA%\Claude\claude_desktop_config.json** (Windows) or **~/Library/Application Support/Claude/claude_desktop_config.json** (macOS)
- **Cursor:** **~/.cursor/mcp.json** (or **.cursor/mcp.json** in your project)
- **VS Code:** **.vscode/mcp.json** in your workspace (or user settings under **mcp.servers**)
- **Antigravity:** Open **Manage MCP Servers** in the Antigravity settings / sidecar config and paste the server entry

Restart your AI app after saving, then ask: *"List your Humboldt tools."*

## AI Chat Setup

Terminal chat (`humboldt` or `geoai chat`) requires the `[llm]` extra (`pip install "humboldt-geoai[llm] @ git+https://github.com/sounny/humboldtgeoai.git"`).

1. Copy `.env.example` to **.env** in your working directory and fill in **one** API key (or leave empty to use local Ollama):
   - Windows PowerShell: `Copy-Item .env.example .env`
   - macOS / Linux: `cp .env.example .env`
2. When `--provider auto` (default) is used, Humboldt checks credentials in order:
   1. Custom `OPENAI_BASE_URL`
   2. OpenAI (`OPENAI_API_KEY`, default gpt-4o-mini)
   3. Google Gemini (`GEMINI_API_KEY` or `GOOGLE_API_KEY`, default gemini-2.5-flash)
   4. OpenRouter (`OPENROUTER_API_KEY`)
   5. Local Ollama at `http://localhost:11434/v1` (default llama3.2)

Pick a provider explicitly at any time:

```bash
geoai chat --provider gemini
geoai chat --provider ollama --model llama3.2
humboldt --provider openai --model gpt-4o-mini --workspace ./.geoai_layers
```

## Tool Overview

All 138 tools are documented with parameter tables, interactive snippet builders, chat prompts, offline/internet requirements, and copy-paste CLI commands in the **[Interactive Web API Reference](https://humboldt.sounny.com/reference.html)** (`reference.html`), **[Illustrated Workbench Guide](https://humboldt.sounny.com/guide.html)** (`docs/WORKBENCH_GUIDE.md`), **[TOOLS.md](TOOLS.md)**, and **[assets/tools-catalog.json](assets/tools-catalog.json)** (real sample files are in **[examples/](examples/README.md)**):

- **Core GIS & Data I/O** (`geocode.py`, `dd2dms.py`, `distance.py`, `file_loaders.py`, `workflow_tools.py`): 9 tools (including RFC 7946 GeoJSON schema/winding validator)
- **Vector Geoprocessing** (`vector_tools.py`, `turf_geometry_tools.py`, `attribute_tools.py`, `geometry_design_tools.py`, `spatial_relationships_tools.py`, `urban_carto_tools.py`, `vector_cartography_tools.py`, `analysis_extras_tools.py`): 31 tools (buffer, multi-ring buffer, Chaikin smooth/densify, geodesic line slice/chunk, explode/kinks/polygonize, overlay, STRtree join, clip, dissolve, filter, topology repair, point-in-polygon aggregation, k-nearest distance matrix, Generate Near Table, concave hull / Delaunay TIN / Pole of Inaccessibility, tessellation, 2SFCA catchment accessibility, summary statistics, safe field calculator, tabular attribute join, shape compactness metrics, stratified/systematic/random sampling, minimum bounding geometry, offset lines, snap geometries, line intersections, eliminate sliver polygons, merge layers, tabulate intersection, locate points along route)
- **Geodesy & Projections** (`geodesy_tools.py`, `raster_hydro_grid_tools.py`, `planetary_grid_tools.py`, `urban_carto_tools.py`): 11 tools (UTM detector, CRS transform, WGS84 area/length, azimuth/bearing, forward geodesic destination, antimeridian-split great-circle arcs, Slippy XYZ / Quadkey tiles, Plus Codes, ECEF/ENU, MGRS/UTM/Maidenhead grid references, planetary geodesy on Mars/Moon/Mercury/Venus/Galilean moons/Titan/Pluto)
- **Spatial Statistics** (`spatial_stats.py`, `pysal_stats_tools.py`, `turf_geometry_tools.py`, `geostatistics_tools.py`, `spatial_relationships_tools.py`, `urban_carto_tools.py`, `analysis_extras_tools.py`): 19 tools (Global & Local Moran's I LISA, Global Geary's C, Fisher-Jenks/Quantile/Equal/Std/Head-Tail breaks, Ripley's K & CSR envelopes, Queen/Rook/KNN/DistanceBand weights, spatial k-means++, Huff gravity market share, Duncan segregation indices & Location Quotients, directional ellipse, KDE, DBSCAN, Getis-Ord Gi*, IDW + LOOCV, Ordinary Kriging + variogram fitting, GWR with AICc bandwidth, OLS spatial regression, MCDA, central tendency metrics)
- **Surface & Terrain** (`terrain_tools.py`, `raster_hydro_grid_tools.py`, `raster_analysis_tools.py`, `open_data_tools.py`, `analysis_extras_tools.py`): 11 tools (Horn slope/aspect/hillshade, live DEM transect, DEM grid fetcher, USGS 3DEP point elevation, hypsometric curve & integral analysis, D8 flow hydrology & TWI/TRI/TPI/curvature, Line of Sight, Priority-Flood sink fill & Strahler watersheds, Marching Squares contours, curvature-corrected viewshed, Dijkstra & Tobler hiking least-cost path)
- **Network Analysis** (`network_routing.py`, `turf_geometry_tools.py`): 5 tools (OSRM turn-by-turn routing, multi-ring isochrones, OSRM OD travel-time/distance matrix, GPS trajectory speed/stop analysis, street network graph topology & Brandes centrality / Dijkstra routing)
- **Open Data Harvesting** (`osm_harvesting.py`, `live_space_geo_tools.py`): 5 tools (Overpass OSM features, OSM urban morphology landuse summary, Open-Meteo climate grid, Copernicus CAMS air quality, GloFAS watershed flood discharge)
- **Raster & Earth Observation** (`raster_tools.py`, `raster_hydro_grid_tools.py`, `raster_analysis_tools.py`, `landscape_metrics_tools.py`, `rs_timeseries_tools.py`, `analysis_extras_tools.py`): 13 tools (8 spectral indices including SAVI/NDBI/MNDWI/NDSI, bi-temporal change/dNBR burn severity, AWS Earth Search STAC, raster zonal statistics, focal window statistics, raster reclassify, raster map algebra, Euclidean distance raster transform, integer-factor aggregate resample, FRAGSTATS landscape metrics, multi-band PCA, unsupervised raster K-means, NDVI phenology & Mann-Kendall trend)
- **Conversion & Publishing** (`conversion_tools.py`): 2 tools
- **Live Natural Hazards** (`hazard_tools.py`): 2 tools (USGS earthquakes, NASA EONET v3)
- **Live Environment & Climate** (`live_environment_tools.py`, `live_environment_us_tools.py`, `live_space_geo_tools.py`): 8 tools (Open-Meteo ERA5 historical weather, NASA POWER climatology, Open-Meteo marine waves, NOAA SWPC Kp & OVATION aurora, live ISS position & horizon visibility, NWS active alerts, USGS streamgauges, NOAA CO-OPS tides)
- **Live Context & Open Data** (`live_context_tools.py`, `open_data_tools.py`): 8 tools (GBIF occurrences, iNaturalist citizen-science observations, Wikipedia nearby, OpenSky/adsb.lol live aircraft, World Bank indicators & country profiles, US Census geographies, OpenFEMA disaster declarations)
- **Offline Spatial Analysis** (`spatial_analysis_tools.py`, `live_space_geo_tools.py`, `open_data_tools.py`): 9 tools (NOAA solar, sun/moon ephemeris & golden hours, Voronoi, Clark-Evans ANN, Douglas-Peucker, line interpolation, line sinuosity metrics, spatiotemporal ST-DBSCAN clustering, Geohash)
- **Spatial Harness Layer Management** (`layer_store.py`, `workflow_tools.py`): 5 tools (list/inspect/export/clear `@layer` handles and declarative multi-step `run_spatial_pipeline` DAG runner)

## Analytical Parity (ArcPy, PyQGIS & Rust GIS Ecosystem)

The 12 newest offline analytical tools (`vector_cartography_tools.py`, `analysis_extras_tools.py`) close analytical gaps against ArcGIS Pro (`arcpy`), QGIS Processing (`native` / `qgis`), and the Rust GIS ecosystem (`WhiteboxTools`, `opengeos/RustGIS`, and `GeoRust`):

| Humboldt Tool | ArcPy Equivalent | PyQGIS Equivalent | Rust / WhiteboxTools Equivalent |
|---|---|---|---|
| `minimum_bounding_geometry` | `arcpy.management.MinimumBoundingGeometry` | `native:minimumboundinggeometry` | WhiteboxTools `MinimumBoundingBox` / `MinimumBoundingCircle` |
| `offset_lines` | Copy Parallel | `native:offsetline` | GeoRust / GEOS offset curve |
| `snap_geometries` | `arcpy.edit.Snap` | `native:snapgeometries` | GeoRust / GEOS snap tolerance |
| `line_intersections` | `arcpy.analysis.Intersect` | `native:lineintersections` | GeoRust / `rstar` line intersections |
| `eliminate_sliver_polygons` | `arcpy.management.Eliminate` | `qgis:eliminateselectedpolygons` | Polygon sliver merge |
| `merge_layers` | `arcpy.management.Merge` | `native:mergevectorlayers` | Feature collection concatenation |
| `central_tendency_metrics` | `arcpy.stats.MeanCenter` / `MedianCenter` / `CentralFeature` / `StandardDistance` | Mean coordinate(s) / Central feature | Spatial central tendency |
| `tabulate_intersection` | `arcpy.analysis.TabulateIntersection` | Overlap analysis | Polygon cross-tabulation |
| `locate_points_along_route` | `arcpy.lr.LocateFeaturesAlongRoutes` | Interpolate point on line / Linear referencing | Linear referencing measure |
| `euclidean_distance_raster` | `arcpy.sa.EucDistance` | Raster proximity (GDAL) | WhiteboxTools `EuclideanDistance` |
| `raster_aggregate_resample` | `arcpy.sa.Aggregate` | `native:alignrasters` / Resample | WhiteboxTools `AggregateRaster` |
| `hypsometric_analysis` | Elevation distribution / surface stats | Zonal elevation percentiles | WhiteboxTools `HypsometricAnalysis` |

## Extending with Plugins

Create a Python module exposing `register_tools(registry)` (see `src/humboldt_geoai/plugins/example_plugin.py`), then enable it with `GEOAI_PLUGIN_MODULES`:

```bash
export GEOAI_PLUGIN_MODULES=humboldt_geoai.plugins.example_plugin
geoai list-tools
```

## Testing

```bash
make test        # or: python -m pytest -q
make check       # ruff, mypy, generated-docs drift check and tests
```

## License

MIT License. See [LICENSE](LICENSE).
