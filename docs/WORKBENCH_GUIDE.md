# Humboldt Spatial Workbench & Hybrid Agent Guide

Step-by-step illustrated walkthrough of the **Humboldt Spatial Workbench** (`workbench.html`) and local **161-tool GeoAI Python bridge** (`geoai serve`).

---

## 1. Welcome Tour & Overview

First-time visitors see an interactive 5-step tour (`localStorage['humboldt_tour_done']`) highlighting the Left Layer Stack, Map & Drawing Bar, Copilot & Bridge Controls, All 161 Tools / `Ctrl+K` Palette, and the `?` Help Center.

![First-visit 5-step welcome tour](../assets/guide/00-welcome-tour.png)

Dismiss the tour (or replay it anytime from Help -> **Replay Welcome Tour**) to enter the full-screen `100vw x 100vh` workspace:

![Full-screen workbench overview](../assets/guide/01-overview.png)

---

## 2. In-App Help Center (`?`)

Press `?` (when focus is outside text inputs) or click **Help** in the top navigation bar to open the 8-tab Help dialog covering Quick Start, Execution Modes, Layers & `@layer`, Drawing & Quick Ops, Tool Runner & Command Palette, Route / Eval / Optimize, Keyboard Shortcuts, and Troubleshooting.

![8-tab In-App Help Center dialog](../assets/guide/02-help-dialog.png)

---

## 3. Execution Modes

Switch modes cleanly from the centered topbar pill bar:

1. **Browser Engine**: Runs 16 client-side GIS and live-feed tools with zero setup or API key (Nominatim geocoding, WhereTheISS, USGS Earthquakes, NASA EONET, Open-Meteo weather/air quality/flood/elevation, GBIF, Wikipedia, geoBoundaries, UTM detection, geodesic distance, DMS conversion, convex hull/bbox, buffer).
2. **BYO LLM**: Enter an OpenAI (`sk-...`), OpenRouter (`sk-or-...`), or Google AI Studio (`AIza...`) API key. When the Local Python Bridge is offline, the LLM uses the 16 browser tools. When the bridge is connected, the Workbench automatically posts your prompt to `POST /api/route` (`top_k=12`) and merges the top-routed Python tools (with full JSON schemas) alongside the 16 browser tools in hybrid mode, rendering every invocation as a collapsible tool-call card with status, elapsed ms, arguments JSON, and output preview.
3. **Local Python (161)**: Connects directly to your local `geoai serve` bridge (`POST /api/chat/stream` SSE with `POST /api/chat` fallback, plus **Mission** mode via `POST /api/mission`), running the full server-side `HumboldtAgent` with automatic `@layer` syncing, SQLite TTL caching (`ToolResponseCache`), type coercion, and your `.env` LLM configuration.

---

## 4. Layers, Drag-and-Drop Import & Inspector

Click **+ Import** (or drag `.geojson`, `.json`, `.csv`, or `.kml` files onto the map) to register datasets in the left **Layers** stack under `@layer` handles. Selecting any layer populates the bottom **Attribute Table**, **GeoJSON**, and **Stats Summary** drawer.

![Imported GeoJSON layer and attribute table](../assets/guide/03-import-layer.png)

Switch drawer tabs to inspect bounding boxes, geometry types, and numeric field summaries, or export the active layer as GeoJSON, CSV, or KML:

![Layer Inspector Stats Summary tab](../assets/guide/04-layer-inspector.png)

---

## 5. Drawing Toolbar & Quick Ops

Use the floating top map toolbar to switch between **Pan**, **Point**, **Line**, **Polygon**, **Measure**, **Import**, and **Fit All**. Press **Finish** (or **Cancel** / `Esc`) to turn sketches directly into `@layer` features.

Below the left layer list, **Active Layer Ops** provides one-click operations (`Centroids`, `Bounding Box`, `Convex Hull`, `Buffer 10 km`, `Validate 7946`, and `Push to Local`). When connected to `geoai serve`, `buffer_geometry` runs directly on the Python bridge and logs a collapsible tool-call card:

![Buffer 10 km active layer op with tool card](../assets/guide/05-quick-op-buffer.png)

---

## 6. All 161 Tools Runner & Command Palette (`Ctrl+K`)

Switch the right panel to **All 161 Tools** to browse by keyword or across all 14 toolboxes. Click **Use Active @layer** to inject your active layer handle into JSON arguments, click **Execute Tool**, or copy the matching `geoai run-tool` CLI command.

![161-Tool Catalog Runner executing sinuosity metrics](../assets/guide/06-tool-runner.png)

Press `Ctrl+K` (or `Cmd+K` on macOS, or click **Tools Ctrl+K** in the topbar) from anywhere to filter all 161 tools via keyboard navigation (`ArrowUp`/`ArrowDown` + `Enter`):

![Keyboard Command Palette filtering dbscan tools](../assets/guide/07-command-palette.png)

---

## 7. Run the Full Agent Locally (`geoai serve` & `.env`)

To unlock all **161 Python tools** (Shapely, PySAL spatial statistics, terrain hydrology, spectral indices, ST-DBSCAN, line sinuosity, OpenFEMA, USGS 3DEP, World Bank, and iNaturalist) inside the hosted or local Workbench:

### Step A: Install and verify CLI flags

```bash
pip install -e .
geoai list-tools
geoai serve --host 127.0.0.1 --port 8765
```

Verified `geoai serve` options:
- `--host HOST`: Bind address for the local workbench bridge (default: `127.0.0.1`).
- `--port PORT`: Port for the local workbench bridge (default: `8765`).
- `--allow-origin ORIGIN`: Also accept this exact browser origin (repeatable, for example `http://localhost:8000` when you serve `workbench.html` yourself). Wildcards are refused.

The bridge is locked down by default: it only answers requests whose `Host` is a loopback name, only allows CORS from `https://humboldt.sounny.com` and its own loopback origins, requires `Content-Type: application/json` on POST, and requires a per-run bearer token on every endpoint except `GET /api/health`. `geoai serve` prints the token at startup; set `GEOAI_BRIDGE_TOKEN` to choose your own. See [SECURITY.md](../SECURITY.md).

### Step B: Configure `.env` for local `geoai chat` / bridge `/api/chat`

`llm_config.py` loads KEY=VALUE pairs from `.env` cleanly without overwriting existing environment variables, supporting five OpenAI-compatible presets:

| Provider | Env Key Variable | Default Endpoint | Default Model |
|---|---|---|---|
| `openai` | `OPENAI_API_KEY` | `https://api.openai.com/v1` | `gpt-4o-mini` |
| `gemini` | `GEMINI_API_KEY` | `https://generativelanguage.googleapis.com/v1beta/openai/` | `gemini-2.5-flash` |
| `openrouter` | `OPENROUTER_API_KEY` | `https://openrouter.ai/api/v1` | `meta-llama/llama-3.1-8b-instruct:free` |
| `ollama` | `OLLAMA_API_KEY` (default `ollama`) | `http://localhost:11434/v1` | `llama3.2` |
| `foundry` | `OPENAI_API_KEY` (default `unused`) | `http://localhost:5272/v1/` | `Phi-4-mini-cpu-int4-rtn-block-32-acc-level-4-onnx` |

### Step C: Connect the Bridge & Switch to Local Python (161)

In the Workbench, select **Local Python (161)** (or click the topbar status pill), paste the bridge token printed by `geoai serve` into the **Token** field, and click **Connect**. When online, the pill turns green (`Local Bridge: 161 Tools`) and unlocks **Hybrid BYO LLM** tool routing as well:

![Local Python Bridge connected to 161 tools](../assets/guide/08-bridge-connected.png)

---

## 8. Route Preview, Empirical Audit & Closed-Loop Optimize

Inside **Local Python (161)** mode:

- **Route** (`GET` / `POST /api/route`): Previews the Top-12 BM25-routed tools selected for your current prompt:

![Top-12 BM25 Route preview in Copilot](../assets/guide/09-route-preview.png)

- **Audit** (`GET /api/eval` or `geoai eval --json [--top-k 12]`): Runs full schema completeness checks, 161-tool routing accuracy (`Recall@12`, `Top1`, `MRR`, schema token savings), 15/15 coercion/repair checks, E2E workflows, and cache speedup:

![Live 161-tool harness Audit readout](../assets/guide/10-eval-results.png)

- **Optimize** (`POST /api/optimize` or `geoai optimize --apply [--max-rounds 5] [--json]`): Runs regression-gated hill-climbing over `humboldt_geoai/data/harness_knowledge.json` to refine keyword routing weights while preventing regressions.

---

## 9. Keyboard Shortcuts

| Shortcut | Action |
|---|---|
| `?` | Open 8-tab Help Center (when focus is outside text inputs) |
| `Ctrl+K` / `Cmd+K` | Open 161-Tool Command Palette |
| `Enter` / `Ctrl+Enter` | Run prompt in Copilot box (`Shift+Enter` for newline) |
| `Esc` | Close open dialog, dismiss Welcome Tour, or cancel active drawing |

---

## 10. Troubleshooting

- **Bridge asks for a token (401 in the log)**: paste the token printed by `geoai serve` (or your `GEOAI_BRIDGE_TOKEN`) into the Token field. A 403 means the page origin is not allowed; restart with `geoai serve --allow-origin <origin>`.
- **Bridge shows `Local Bridge: Offline`**: Start `geoai serve --port 8765`, verify the Bridge URL matches `http://127.0.0.1:8765`, and click **Connect**. If accessing from `https://humboldt.sounny.com` in Chromium, allow Private Network Access if prompted or open `workbench.html` via local HTTP.
- **Missing API key error**: Browser Engine and all 16 browser presets work without a key. For BYO LLM, paste an OpenAI (`sk-...`), OpenRouter (`sk-or-...`), or Google AI Studio (`AIza...`) key. For server-side Local Python chat, set an API key in `.env` as shown in Section 7.
- **Tool badge says `CLI/Local`**: NumPy, Shapely, PySAL, raster/hydrology, OpenFEMA, and USGS 3DEP tools execute in Python. Connect `geoai serve` or copy the `geoai run-tool ...` CLI command.

---

## 11. Analytical Parity (ArcPy, PyQGIS & Rust GIS)

Humboldt GeoAI provides zero-key, pure-Python analytical parity across core ArcPy, PyQGIS, and Rust GIS workflows (`opengeos/RustGIS`, `GeoRust`, and `WhiteboxTools`):

| Humboldt Tool | ArcPy Equivalent | PyQGIS Equivalent | Rust / WhiteboxTools Equivalent |
|---|---|---|---|
| `minimum_bounding_geometry` | `arcpy.management.MinimumBoundingGeometry` | `native:minimumboundinggeometry` | WhiteboxTools `MinimumBoundingBox` / `MinimumBoundingCircle` |
| `offset_lines` | Copy Parallel | `native:offsetline` | GeoRust / GEOS offset curve |
| `snap_geometries` | `arcpy.edit.Snap` | `native:snapgeometries` | GeoRust / GEOS snap tolerance |
| `line_intersections` | `arcpy.analysis.Intersect` | `native:lineintersections` | GeoRust / `rstar` line intersections |
| `eliminate_sliver_polygons` | `arcpy.management.Eliminate` | `qgis:eliminateselectedpolygons` | Polygon sliver merge |
| `merge_layers` | `arcpy.management.Merge` | `native:mergevectorlayers` | Feature collection concatenation |
| `central_tendency_metrics` | `arcpy.stats.MeanCenter` / `MedianCenter` / `CentralFeature` / `StandardDistance` | Mean coordinate(s) | Spatial central tendency |
| `tabulate_intersection` | `arcpy.analysis.TabulateIntersection` | Overlap analysis | Polygon cross-tabulation |
| `locate_points_along_route` | `arcpy.lr.LocateFeaturesAlongRoutes` | Linear referencing | Line measure projection |
| `euclidean_distance_raster` | `arcpy.sa.EucDistance` | Raster proximity | WhiteboxTools `EuclideanDistance` |
| `raster_aggregate_resample` | `arcpy.sa.Aggregate` | `native:alignrasters` / Resample | WhiteboxTools `AggregateRaster` |
| `hypsometric_analysis` | Elevation distribution stats | Elevation percentiles | WhiteboxTools `HypsometricAnalysis` |
