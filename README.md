# Humboldt GeoAI (`humboldt-geoai`)

Autonomous spatial agent harness with **164 open-source GIS, geodesy, remote sensing, hydrology, urban accessibility, geostatistics, planetary, and live environment tools**, unified CLI, Python library, and zero-dependency stdio/HTTP MCP server, live in your browser at **[https://humboldt.sounny.com/](https://humboldt.sounny.com/)**.

[![Live Web Portal](https://img.shields.io/badge/Live%20Web%20Playground-humboldt.sounny.com-38bdf8?style=for-the-badge&logo=leaflet&logoColor=white)](https://humboldt.sounny.com/)
[![Full-Screen Workbench](https://img.shields.io/badge/Spatial%20Workbench-Full%20Screen-0284c7?style=for-the-badge&logo=leaflet&logoColor=white)](https://humboldt.sounny.com/workbench.html)
[![Workbench Guide](https://img.shields.io/badge/Illustrated%20Guide-Step%20by%20Step-6366f1?style=for-the-badge)](https://humboldt.sounny.com/guide.html)
[![Tool Reference](https://img.shields.io/badge/Tool%20Reference-164%20Tools-10b981?style=for-the-badge)](TOOLS.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-6366f1?style=for-the-badge)](LICENSE)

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

## Design Principles

- **Honest failure.** Tools never fabricate data. When an upstream API is down or returns nothing, the tool returns an explicit error payload instead of a plausible fallback.
- **One registry.** Every tool is registered once with a JSON Schema; the CLI, chat agent, MCP server and browser bridge all read from it. See [docs/architecture.md](docs/architecture.md).
- **`@layer` store.** GeoJSON results are stored under handles (`@tram_500m`, `@last`), so a model passes a handle to the next tool instead of copying coordinates through its context.
- **Small context cost.** A router sends a few relevant schemas, and the MCP server lists a 164 tool `core` profile by default.
- **One source of truth.** The version lives in `pyproject.toml` and the tool count in the registry; a CI check fails when a doc or page states a stale number.

## Documentation

| | |
|---|---|
| [docs/index.md](docs/index.md) | Index of everything below, plus design principles and troubleshooting |
| [docs/architecture.md](docs/architecture.md) | Registry, layer store, router, front ends |
| [docs/mcp.md](docs/mcp.md) | MCP profiles and client configuration (Claude Desktop, Cursor, VS Code, Antigravity) |
| [docs/writing-a-tool.md](docs/writing-a-tool.md) | Add your own tool as a plugin |
| [TOOLS.md](TOOLS.md) | Generated reference for every tool |
| [CHANGELOG.md](CHANGELOG.md) | Release history |
| [SECURITY.md](SECURITY.md) | Threat model and how to report a vulnerability |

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

The distribution was renamed from `geoaiagents` to `humboldt-geoai`; command names and tool names are unchanged. **If you installed the old name, uninstall it and reinstall:** `pip uninstall geoaiagents`, then `pip install "git+https://github.com/sounny/humboldtgeoai.git"`. Both distributions install the same console scripts, so leaving the old one in place causes conflicts. The old flat imports (`import geocode`, `import plugins.example_plugin`) still work in 0.9 through deprecation shims that emit a `DeprecationWarning`; the shims are removed in 0.10, so use `import humboldt_geoai.geocode` instead.

## Running Tools from the Command Line

Use `--arg "key=value"` so your commands work identically in PowerShell, cmd, bash, and zsh without nested quote escaping. Wrap each `--arg` in double quotes. Values that are valid JSON (numbers, booleans, arrays) are parsed automatically, and everything else stays a string:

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

# Audit schemas, train and held-out tool routing, arg coercion/repair, E2E workflows, and TTL cache
geoai eval

# Run autonomous multi-step spatial missions & inspect saved sessions
geoai mission "Find Strasbourg tram stops within 500 m and export a summary" --max-steps 8
geoai sessions list

# Run closed-loop regression-gated optimization over harness_knowledge.json
geoai optimize --apply
```

## Routing Quality (`geoai eval`)

Humboldt does not send all 164 schemas on every model call. A BM25 router with geospatial synonyms (`agent_harness.py`, knowledge in `humboldt_geoai/data/harness_knowledge.json`) selects the top 12, which cuts schema tokens by about 92%. Arguments are repaired before a call (`"500"` to `500`, `"ROUND"` to `"round"`, `lat` to `latitude`), live `@layer` context is injected into the prompt, and deterministic responses are cached (`geo_cache.py`). `geoai optimize` hill-climbs the knowledge file, so the prompts it tunes on must not be used to judge it. `geoai eval` therefore reports two splits:

| Split | Prompts | Recall@12 | Recall@5 | Top-1 | MRR |
|---|---|---|---|---|---|
| Train (tuned on by `geoai optimize`) | 150 | 1.00 | 1.00 | 1.00 | 1.00 |
| **Held-out paraphrases** (never tuned on) | 135 | **0.81** | 0.70 | **0.49** | 0.59 |

The held-out set (`humboldt_geoai/data/harness_heldout_prompts.json`) also has 13 multi-tool prompts (all needed tools in the top 12 for 92%), 15 ambiguous prompts with several acceptable tools (any acceptable tool in the top 12 for 73%), and 20 prompts that no tool should answer (score AUC 0.92 against real requests). The train line only shows that the optimizer fits its data; **quote the held-out numbers** when judging routing. They are measured with `geoai eval` on v1.0.0 and move whenever tools or knowledge change.

```bash
geoai eval              # schema audit, train and held-out routing, arg repair, workflows, cache
geoai optimize --apply  # regression-gated tuning of harness_knowledge.json (train prompts only)
```

## Browser Workbench and Local Bridge

Open the full-screen `100vw x 100vh` GIS workspace at **[https://humboldt.sounny.com/workbench.html](https://humboldt.sounny.com/workbench.html)** (`workbench.html`, with an 8-tab `?` Help Center, first-visit tour, `Ctrl+K` Command Palette, collapsible tool-call cards, and step-by-step **[Illustrated Guide](guide.html)** / **[docs/WORKBENCH_GUIDE.md](docs/WORKBENCH_GUIDE.md)**) to stack multiple `@layer` outputs, draw Points/Lines/Polygons, drag-and-drop GeoJSON/KML/CSV files, run live browser feeds, and execute hybrid **BYO LLM** workflows that automatically merge top-12 `/api/route` Python tools with the 16 browser tools when connected.

To unlock all **164 Python tools** directly inside the browser workbench via localhost HTTP, install Humboldt (see below) and run:

```bash
geoai serve --port 8765
```

`geoai serve` prints a one-time bridge token; paste it into the workbench **Token** field. The bridge only accepts loopback `Host` headers, allows CORS only from `https://humboldt.sounny.com` and its own loopback origins (add more with `--allow-origin http://localhost:8000`), and requires `Content-Type: application/json`. Tools that write files (for example `export_layer`) are confined to the workspace; pass `--allow-paths` (or set `GEOAI_ALLOW_PATHS=1`) to lift that. See [SECURITY.md](SECURITY.md).

## Use Inside AI Apps (MCP)

`geoai-mcp` is a zero-dependency stdio MCP server for all **164 tools** (plus plugins) with `@layer` chaining. By default it lists a small `core` profile (15 flagship tools plus `search_tools` and `describe_tool`, about 9 KB instead of 92 KB); every other tool stays callable by name. Add it to your client (use an absolute path for `--workspace`):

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

Profiles (`--profile full`, `--toolsets core,terrain`), per-client config generators (`geoai mcp-config --client claude`), MCP Prompts/Resources/Logging, Streamable HTTP (`POST /mcp`), interpreter based entries for Windows and macOS/Linux, and annotation details are in **[docs/mcp.md](docs/mcp.md)**. Restart your app, then ask: *"List your Humboldt tools."*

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

### Supervised Learning Tools

Humboldt includes a supervised-learning toolset whose methods follow
[Geospatial Supervised Learning using R](https://www.wvview.org/gslr/index.html)
by Aaron Maxwell, Sarah Farhadpour, and Behnam Solouki (West Virginia
View), a free online text on geospatial data preprocessing, machine
learning, and accuracy assessment. The tools accept CSV text and return
markdown tables:

- `spectral_indices` - NDVI, NDBI, NDSI, NDWI, NDMI, and tasseled cap
  brightness/greenness/wetness from band samples (Chapter 2)
- `principal_components` - PCA eigenvalues, variance explained, and
  loadings for feature reduction (Chapter 2)
- `apply_convolution` - 3x3 convolution filters (mean, sharpen,
  laplacian, Sobel) over a text grid (Chapter 2)
- `terrain_parameters` - slope and aspect summaries from an elevation
  grid using Horn's method (Chapter 2)
- `lidar_metrics` - per-cell point count and height metrics (max, mean,
  95th percentile) from x,y,z points (Chapter 5)
- `zonal_statistics` - per-object statistics of a value grid within
  segment zones (Chapter 7)
- `assess_classification` - confusion matrix with overall accuracy,
  kappa, balanced accuracy, and per-class producer's/user's accuracy
  and F1 (Chapter 8)
- `fit_linear_regression` - OLS coefficients with R-squared, RMSE, and
  MAE (Chapters 8-9)
- `train_random_forest` - random forest classifier with out-of-bag
  accuracy and permutation importance (Chapter 10)
- `cross_validate` - random k-fold cross-validation for a k-NN or
  random forest classifier (Chapters 13-14)
- `spatial_cross_validate` - spatial block and leave-location-out
  cross-validation, which avoid the optimistic estimates random
  resampling gives for spatially autocorrelated data (Chapter 15)

Example:

```bash
geoai run-tool assess_classification --arg "data=ref,pred
forest,forest
forest,water
water,water"
```

### webchat.py

## Troubleshooting (`geoai doctor`)

```bash
geoai doctor            # Python, dependencies, LLM settings (no keys printed), network probes, MCP self-test
geoai doctor --offline  # skip the network probes
```

It exits with status 1 only for a missing core dependency, a broken registry or a failed MCP round trip; an unreachable upstream service is a warning. Please paste the output into bug reports.

## Tool Overview

All 164 tools are documented with parameter tables, interactive snippet builders, chat prompts, offline/internet requirements, and copy-paste CLI commands in the **[Interactive Web API Reference](https://humboldt.sounny.com/reference.html)** (`reference.html`), **[Illustrated Workbench Guide](https://humboldt.sounny.com/guide.html)** (`docs/WORKBENCH_GUIDE.md`), **[TOOLS.md](TOOLS.md)**, and **[assets/tools-catalog.json](assets/tools-catalog.json)** (real sample files are in **[examples/](examples/README.md)**):

- **Core GIS & Data I/O** (`geocode.py`, `dd2dms.py`, `distance.py`, `file_loaders.py`, `workflow_tools.py`): 9 tools (including RFC 7946 GeoJSON schema/winding validator)
- **Vector Geoprocessing** (`vector_tools.py`, `turf_geometry_tools.py`, `attribute_tools.py`, `geometry_design_tools.py`, `spatial_relationships_tools.py`, `urban_carto_tools.py`, `vector_cartography_tools.py`, `geoprocessing_pro_tools.py`, `analysis_extras_tools.py`): 35 tools (buffer, multi-ring buffer, Chaikin smooth/densify, geodesic line slice/chunk, explode/kinks/polygonize, overlay, STRtree join, nearest-k spatial index join, clip, dissolve, filter, topology repair, split polygon by lines, fishnet & graticule generator, polygon centerline & skeleton, point-in-polygon aggregation, k-nearest distance matrix, Generate Near Table, concave hull / Delaunay TIN / Pole of Inaccessibility, tessellation, 2SFCA catchment accessibility, summary statistics, safe field calculator, tabular attribute join, shape compactness metrics, stratified/systematic/random sampling, minimum bounding geometry, offset lines, snap geometries, line intersections, eliminate sliver polygons, merge layers, tabulate intersection, locate points along route)
- **Geodesy & Projections** (`geodesy_tools.py`, `raster_hydro_grid_tools.py`, `planetary_grid_tools.py`, `urban_carto_tools.py`): 11 tools (UTM detector, CRS transform, WGS84 area/length, azimuth/bearing, forward geodesic destination, antimeridian-split great-circle arcs, Slippy XYZ / Quadkey tiles, Plus Codes, ECEF/ENU, MGRS/UTM/Maidenhead grid references, planetary geodesy on Mars/Moon/Mercury/Venus/Galilean moons/Titan/Pluto)
- **Spatial Statistics** (`spatial_stats.py`, `pysal_stats_tools.py`, `turf_geometry_tools.py`, `geostatistics_tools.py`, `spatial_relationships_tools.py`, `urban_carto_tools.py`, `analysis_extras_tools.py`): 19 tools (Global & Local Moran's I LISA, Global Geary's C, Fisher-Jenks/Quantile/Equal/Std/Head-Tail breaks, Ripley's K & CSR envelopes, Queen/Rook/KNN/DistanceBand weights, spatial k-means++, Huff gravity market share, Duncan segregation indices & Location Quotients, directional ellipse, KDE, DBSCAN, Getis-Ord Gi*, IDW + LOOCV, Ordinary Kriging + variogram fitting, GWR with AICc bandwidth, OLS spatial regression, MCDA, central tendency metrics)
- **Surface & Terrain** (`terrain_tools.py`, `raster_hydro_grid_tools.py`, `raster_analysis_tools.py`, `open_data_tools.py`, `analysis_extras_tools.py`, `remote_sensing_pro_tools.py`): 13 tools (Horn slope/aspect/hillshade, live DEM transect, DEM grid fetcher, USGS 3DEP point elevation, hypsometric curve & integral analysis, Weiss TPI slope-position landforms, raster profile transect extraction, D8 flow hydrology & TWI/TRI/TPI/curvature, Line of Sight, Priority-Flood sink fill & Strahler watersheds, Marching Squares contours, curvature-corrected viewshed, Dijkstra & Tobler hiking least-cost path)
- **Network Analysis** (`network_routing.py`, `turf_geometry_tools.py`, `geoprocessing_pro_tools.py`): 6 tools (OSRM turn-by-turn routing, multi-ring isochrones, offline network service-area isochrone, OSRM OD travel-time/distance matrix, GPS trajectory speed/stop analysis, street network graph topology & Brandes centrality / Dijkstra routing)
- **Open Data Harvesting** (`osm_harvesting.py`, `live_space_geo_tools.py`): 5 tools (Overpass OSM features, OSM urban morphology landuse summary, Open-Meteo climate grid, Copernicus CAMS air quality, GloFAS watershed flood discharge)
- **Raster & Earth Observation** (`raster_tools.py`, `raster_hydro_grid_tools.py`, `raster_analysis_tools.py`, `landscape_metrics_tools.py`, `rs_timeseries_tools.py`, `analysis_extras_tools.py`, `remote_sensing_pro_tools.py`): 17 tools (8 spectral indices including SAVI/NDBI/MNDWI/NDSI, bi-temporal change/dNBR burn severity, AWS Earth Search STAC, raster zonal statistics, focal window statistics, GLCM texture features, Otsu & adaptive thresholding, morphological filters, confusion matrix accuracy assessment, raster reclassify, raster map algebra, Euclidean distance raster transform, integer-factor aggregate resample, FRAGSTATS landscape metrics, multi-band PCA, unsupervised raster K-means, NDVI phenology & Mann-Kendall trend)
- **Conversion & Publishing** (`conversion_tools.py`, `geoprocessing_pro_tools.py`): 3 tools (format conversion GeoJSON/CSV/KML, Leaflet web map generator, structured spatial report Markdown generator)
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

Create a Python module exposing `register_tools(registry)` and enable it with `GEOAI_PLUGIN_MODULES`. The step-by-step tutorial, a complete plugin in under 15 lines, is [docs/writing-a-tool.md](docs/writing-a-tool.md); the bundled starter is `src/humboldt_geoai/plugins/example_plugin.py`.

```bash
export GEOAI_PLUGIN_MODULES=humboldt_geoai.plugins.example_plugin
geoai list-tools
```

## Testing

```bash
make test        # or: python -m pytest -q
make check       # ruff, mypy, generated-docs drift check and tests
```

## Citing

Citation metadata is in [CITATION.cff](CITATION.cff); GitHub shows a "Cite this repository" button from it.

## License

MIT License. See [LICENSE](LICENSE).
