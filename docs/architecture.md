# Architecture

```mermaid
flowchart LR
    subgraph Front ends
        CLI["geoai CLI<br/>run-tool, chat, eval, doctor"]
        CHAT["humboldt<br/>terminal chat agent"]
        MCP["geoai-mcp<br/>stdio MCP server"]
        WB["geoai serve<br/>localhost bridge for workbench.html"]
    end

    subgraph Harness
        ROUTER["ToolRouter<br/>BM25 + synonyms, top-K schemas"]
        REPAIR["validate_and_repair_call<br/>aliases, coercion, enum fixes"]
        CACHE["ToolResponseCache<br/>SQLite + LRU, TTL"]
    end

    REG["ToolRegistry<br/>138 tools + plugins"]
    STORE["LayerStore<br/>@layer handles"]
    TOOLS["Tool modules<br/>vector, terrain, raster, stats, live feeds, ..."]

    CLI --> REG
    CHAT --> ROUTER --> REPAIR --> REG
    WB --> ROUTER
    MCP --> REG
    REG --> CACHE --> TOOLS
    TOOLS <--> STORE
```

## The registry

`humboldt_geoai.tool_registry.create_registry()` builds a `ToolRegistry`. Each tool is a `ToolDefinition`: a name, a description, a JSON Schema for its parameters and a handler that takes an argument dictionary and returns a string (JSON or a markdown table). Parameter schemas are normalized at registration, so every parameter has a type and a description. Plugins listed in `GEOAI_PLUGIN_MODULES` register additional tools through `register_tools(registry)`; see [Write a tool in 15 lines](writing-a-tool.md).

The registry is the only place that knows which tools exist. `ToolRegistry.list_tools(search=, category=)` powers `geoai list-tools`, the MCP `tools/list` response and the generated reference ([TOOLS.md](../TOOLS.md), `assets/tools-catalog.json`).

## The layer store

`layer_store.LayerStore` keeps GeoJSON outputs under names. Tools that produce features store them and return a compact summary (bounding box, feature count, property schema) plus a handle such as `@tram_500m`; `@last` always points at the newest layer. Any tool that accepts GeoJSON also accepts a handle or a file path, resolved in `validation.load_geojson_input`. With `--workspace` (or `GEOAI_LAYER_DIR`) layers persist to disk between commands. `list_layers`, `inspect_layer`, `export_layer` and `clear_layers` manage them.

## The router and repair loop

With 138 tools, sending every schema on each model call costs about 24k tokens. `agent_harness.ToolRouter` scores tools against the user prompt (BM25 over names, descriptions and parameters, plus geospatial synonyms and boost rules from `data/harness_knowledge.json`) and exposes only the top K. The model can call `discover_tools(query)` mid-conversation to widen the set.

Before a call runs, `validate_and_repair_call` fixes what can be fixed safely (parameter aliases such as `lat` to `latitude`, `"500"` to `500`, enum case) and returns a repair hint for everything else. The same function backs `geoai run-tool` and the MCP server, so a bad call fails the same way everywhere.

`geoai eval` measures this layer. Routing is reported on the train prompts that `geoai optimize` tunes against, and separately on a held-out set that the optimizer never reads (`data/harness_heldout_prompts.json`). Quote the held-out numbers when you describe routing quality.

## Front ends

| Front end | Entry point | Notes |
|---|---|---|
| CLI | `geoai` (`geoai_cli.py`) | Direct tool calls, `--workspace` layer chaining, `eval`, `optimize`, `doctor`, `serve`, `mcp`. |
| Terminal chat | `humboldt` (`humboldt.py`) or `geoai chat` | OpenAI compatible tool calling through any provider preset in `llm_config.py`. |
| MCP server | `geoai-mcp` (`mcp_server.py`) | Zero dependency JSON-RPC over stdio, `core` profile by default. See [MCP clients and profiles](mcp.md). |
| Workbench bridge | `geoai serve` (`workbench_server.py`) | Localhost HTTP API for `workbench.html`, guarded by an origin allowlist and a bearer token. See [SECURITY.md](../SECURITY.md). |
| Gradio chat | `geoai-web` (`webchat.py`) | Optional `[web]` extra. |

## Package layout

```text
src/humboldt_geoai/     library, console scripts, data/ (harness JSON), plugins/
src/*.py                deprecated flat import shims, removed in 0.10
tests/                  pytest suite (network is blocked unless mocked)
scripts/                generate_tools_md.py, bump_version.py, smoke_install.py, ...
index.html, workbench.html, reference.html, guide.html, assets/   the GitHub Pages site
```

## Invariants worth keeping

- A tool returns an explicit error payload on upstream failure and never synthesizes data.
- No module configures logging or writes `os.environ` at import time (guarded by tests).
- Tools that write files go through `tool_common.safe_output_path`.
- Version and tool count are never typed by hand in docs; `scripts/generate_tools_md.py --check` enforces it.
