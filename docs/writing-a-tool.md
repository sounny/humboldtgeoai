# Write a tool in 15 lines

A tool is a function plus a JSON Schema, registered on the shared registry. Once registered it shows up in `geoai list-tools`, `geoai run-tool`, the chat agent and the MCP server, with no other wiring.

## 1. Write the plugin

Save this as `my_tools.py` anywhere on your `PYTHONPATH` (the current directory works):

```python
import json


def register_tools(registry):
    def hectares_to_acres(arguments):
        hectares = float(arguments["hectares"])
        return json.dumps({"hectares": hectares, "acres": round(hectares * 2.4710538, 4)})

    schema = {"type": "object", "required": ["hectares"],
              "properties": {"hectares": {"type": "number", "description": "Area in hectares"}}}
    registry.register_tool(name="hectares_to_acres", description="Convert an area in hectares to acres.",
                           parameters=schema, handler=hectares_to_acres)
```

## 2. Enable it and run it

```bash
export GEOAI_PLUGIN_MODULES=my_tools
geoai list-tools --search hectares
geoai run-tool hectares_to_acres --arg "hectares=2"
```

On Windows PowerShell use `$env:GEOAI_PLUGIN_MODULES = "my_tools"`. Several modules can be listed separated by commas. A module that fails to import is skipped with a log warning, so check `geoai list-tools` if your tool is missing.

The schema is checked before your handler runs, so a missing or misspelled parameter is reported with the tool's parameters and a hint, and your handler only sees valid input. Parameters are normalized at registration: a parameter without a `type` or `description` gets a default.

The bundled starter, [`src/humboldt_geoai/plugins/example_plugin.py`](../src/humboldt_geoai/plugins/example_plugin.py), returns a markdown table instead of JSON. Either is fine; JSON is easier for models to chain.

## 3. Conventions for tools worth sharing

- **Fail honestly.** If you call a web API and it fails, return an error payload such as `{"error": "..."}` with the reason. Never return made up values.
- **Accept layers.** For GeoJSON inputs call `humboldt_geoai.validation.load_geojson_input(arguments["geojson"])`, which resolves `@layer` handles, file paths and inline GeoJSON.
- **Return GeoJSON as a string.** If the handler returns a GeoJSON FeatureCollection as a JSON string, the registry stores it in the layer store automatically and, in compact mode (MCP and chat), hands back a handle with a bounding box and property summary instead of the full payload.
- **Raise on bad input.** An exception in a handler becomes an `Error running <tool>: ...` message for the caller, so you rarely need your own try block for validation.
- **Measure in meters.** Do metric work in a projected CRS (see `detect_optimal_utm`), not in degrees.
- **Write files safely.** Use `tool_common.safe_output_path` for any path an argument supplies.
- **Test against a known answer.** Compare with a hand computed or published value, and keep the network mocked (the test suite blocks non-loopback access).

## 4. Contribute it upstream

Add the module under `src/humboldt_geoai/`, register it in `tool_registry.py`, add it to the category tables in `tool_categories.py`, then run `python scripts/generate_tools_md.py` to regenerate [TOOLS.md](../TOOLS.md) and the web catalog. `make check` runs lint, the drift check and the tests.
