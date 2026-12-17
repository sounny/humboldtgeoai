# Humboldt ideas and development status

A living list of improvements for a provider-agnostic GeoAI agent with a webchat-first UX. Each idea has a brief note and a status tag.

## Core scaffolding

- Provider-agnostic LLM adapter (`OpenAICompatibleClient` in `agent_harness.py` + `llm_config.py`) supporting OpenAI, Gemini, OpenRouter, Ollama, and Foundry Local. Status: Achieved
- Dynamic BM25 + geospatial synonym tool router (`ToolRouter`) cutting per-turn prompt schema tokens by ~89.7% plus mid-loop `discover_tools`. Status: Achieved
- Pre-execution parameter normalizer, alias self-repair, and `@layer` / enum validation (`validate_and_repair_call`). Status: Achieved
- Quantitative harness evaluator (`harness_eval.py` + `geoai eval`) tracking schema completeness, Recall@12, MRR, arg repair rate, and E2E offline workflows. Status: Achieved
- Pluggable tool registry (easy to add/replace tools without touching agent loop). Status: Achieved (tool_registry pattern in humboldt.py)
- Multi-step tool loop with max-steps guard and safe JSON arg parsing. Status: Achieved
- Direct slash commands to call tools without the LLM (/geocode, /reverse, /dms). Status: Achieved
- Unified config via .env, CLI flags, and sensible defaults. Status: Partial (CLI flags present; .env supported via os.getenv)

## GIS tools and data I/O

- Geocoding tools (forward, reverse) with Nominatim (geopy). Status: Achieved
- DD → DMS converter for coordinate formatting. Status: Achieved
- File loader tools (GeoJSON, KML, CSV) to extract coordinates for mapping. Status: Achieved (`file_loaders.py` + `workbench.html` drag-and-drop)
- Geocoding provider abstraction (Nominatim, Mapbox, Google) behind a common interface. Status: Planned
- Result export helpers (CSV, GeoJSON, KML, Leaflet HTML) for downstream apps. Status: Achieved (`conversion_tools.py`, `layer_store.py`, `workbench.html`)
- Validation utilities for coordinates, GeoJSON RFC 7946, and tool call arguments. Status: Achieved (`validation.py`, `workflow_tools.py`, `agent_harness.py`)

## Webchat-first experience

- Full-screen Spatial Workbench UI (`workbench.html`) + hybrid 150-tool BYO-LLM `/api/route` bridge + `Ctrl+K` palette + 8-tab `?` Help dialog + interactive tour + illustrated `guide.html` (with ArcPy/PyQGIS/Rust GIS parity table) & Gradio webchat (`webchat.py`); agent emits collapsible tool-call cards, Mission reports, repairs, and stacked `@layer` GeoJSON outputs. Status: Achieved
- Map preview component (Leaflet) that reacts to geocode, live feeds, drawing, and selection. Status: Achieved (`workbench.html` + `index.html`)
- Streaming responses in webchat (`POST /api/chat/stream` SSE + `HumboldtAgent.stream_turn`). Status: Achieved
- Upload support in webchat for GeoJSON/KML/CSV; pass file text to loader tools or `/api/layers/upload`. Status: Achieved

## Providers and runtimes

- Hugging Face integration (Inference API + Transformers local pipeline fallback). Status: Planned
- Local model backends (ONNX, llama.cpp) with a thin chat wrapper. Status: Planned
- Model selection and per-model capability flags (function-calling vs tool-calls). Status: Planned

## Reliability, performance, and ops

- Caching geocoding, reverse geocoding, and deterministic GIS results (`geo_cache.py`, SQLite + LRU with TTL). Status: Achieved
- Rate limiting and retry/backoff for Nominatim and provider APIs. Status: Planned
- Structured logging for tool calls and errors; debug flag surfaces internals. Status: Partial (debug logging and messages enabled)
- Telemetry hooks (JSONL trace logging + `/api/eval` + step callbacks) to feed UI and logs concurrently. Status: Achieved
- Robust error handling and user-facing recovery prompts (`validate_and_repair_call` hints + auto-aliasing). Status: Achieved

## Packaging and developer experience

- Auto dependency check/installation workflow with safe fallbacks. Status: Achieved
- Dockerfile + compose for containerized execution (`Dockerfile`, `docker-compose.yml`). Status: Achieved
- Unit/integration tests for tools and agent loop; CI on PRs (`.github/workflows/ci.yml`). Status: Achieved
- Minimal plugin API for registering new tools and schemas. Status: Planned
- Documentation for adapters (how to add a new provider/tool). Status: Planned

## Nice-to-haves

- RAG over geospatial docs (CRS guides, OSM tags) to augment answers. Status: Planned
- CRS transformers and datum conversions (`pyproj` integration + WGS84 ECEF/ENU + MGRS + planetary bodies). Status: Achieved (`geodesy_tools.py`, `raster_hydro_grid_tools.py`, `planetary_grid_tools.py`)
- Batch geocoding with progress updates and resumable jobs. Status: Planned
- Offline mode for basic conversions, spatial analysis, and local Ollama/Foundry models. Status: Achieved (`OpenAICompatibleClient` + `spatial_analysis_tools.py`)

---

How to contribute: pick a Planned/Partial item, open an issue proposing the approach (adapter/tool/UX), then submit a PR with tests and docs. The agent loop is in `humboldt.py` and tools live beside it for now.
