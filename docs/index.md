# Humboldt GeoAI documentation

Humboldt GeoAI (`humboldt-geoai`) is a set of 150 geospatial tools behind one registry, with a command line, an MCP server, a terminal chat agent and a browser workbench on top.

| I want to... | Read |
|---|---|
| Install it and run a first tool | [README quick start](../README.md#quick-start-3-steps) |
| See every tool, its parameters and an example | [TOOLS.md](../TOOLS.md) or the [interactive reference](https://humboldt.sounny.com/reference.html) |
| Understand how the pieces fit | [Architecture](architecture.md) |
| Use the tools from Claude, Cursor or VS Code | [MCP clients and profiles](mcp.md) |
| Add my own tool | [Write a tool in 15 lines](writing-a-tool.md) |
| Use the browser workbench | [Workbench guide](WORKBENCH_GUIDE.md) and the [illustrated guide](https://humboldt.sounny.com/guide.html) |
| Check that my environment works | `geoai doctor` ([see below](#troubleshooting)) |
| Understand the security model | [SECURITY.md](../SECURITY.md) |
| Cut a release or contribute | [CONTRIBUTING.md](../CONTRIBUTING.md) |
| See what changed | [CHANGELOG.md](../CHANGELOG.md) |
| Read the older ideas list | [ideas.md](ideas.md) |

## Design principles

1. **Honest failure.** A tool never invents data. When an upstream API is down, rate limited or returns nothing, the tool returns an explicit error payload, not a plausible looking fallback.
2. **Real data in tests and examples.** Fixtures under `examples/` are real datasets with attribution, and analytical tools are checked against hand computed or published reference values.
3. **One registry.** Every tool is registered once in `tool_registry.py` with a JSON Schema. The CLI, the chat agent, the MCP server and the workbench bridge all read from it, so they cannot drift apart.
4. **Layers, not blobs.** Tools that return GeoJSON store it as an `@layer` handle, so a model passes `@last` to the next tool instead of copying coordinates through its context window.
5. **Small context cost.** The router and the MCP `core` profile send a few relevant schemas instead of all 150.
6. **One source of truth for numbers.** The version lives in `pyproject.toml` and the tool count in the registry. `python scripts/generate_tools_md.py --check` fails when any doc or page states a stale value.

## Troubleshooting

```bash
geoai doctor            # Python version, dependencies, LLM settings, network probes, MCP self-test
geoai doctor --offline  # skip the network probes
geoai doctor --json     # machine readable
```

`geoai doctor` never prints API keys. It exits with status 1 only when a core dependency is missing, the tool registry cannot be built, or the MCP server fails its round trip. A failed network probe is a warning, because upstream services (Nominatim, Open-Meteo, USGS, Overpass) can be down or blocked on your network without anything being wrong locally. Please paste its output into bug reports.
