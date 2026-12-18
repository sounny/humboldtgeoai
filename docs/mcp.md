# Use Humboldt inside AI apps (MCP)

`geoai-mcp` is a zero dependency JSON-RPC 2.0 server over stdio. It exposes the same registry as the CLI, plus any plugins, with `@layer` chaining.

## Profiles

Listing every schema in `tools/list` costs about 92 KB (roughly 23k tokens), so the default profile is small.

| Profile | Lists | `tools/list` size | Select with |
|---|---|---|---|
| `core` (default) | 15 flagship tools + `search_tools` + `describe_tool` | about 9 KB | nothing, or `--profile core` |
| `full` | every tool + the 2 meta tools | about 100 KB | `--profile full` or `GEOAI_MCP_PROFILE=full` |
| toolsets | the toolsets you name: `core`, `io`, `vector`, `geodesy`, `stats`, `terrain`, `network`, `raster`, `live`, `offline`, `layers`, `other` | varies | `--toolsets core,terrain` or `GEOAI_MCP_TOOLSETS=core,terrain` |

Every tool stays callable by name through `tools/call` whatever the profile, and `search_tools` finds tools by keyword, so a client on `core` can still reach all of them. Tools carry annotations (`readOnlyHint`, `openWorldHint` for live network tools, `destructiveHint` for `clear_layers`), JSON results include `structuredContent`, failed calls return `isError: true` with a repair hint, and stored layers are readable as `layer://<name>` resources.

## Server entries

Always use an absolute path for `--workspace`: GUI apps start MCP servers from arbitrary working directories.

Default (`core`), when `geoai-mcp` is on your `PATH`:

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

Everything listed (`full`):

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

A chosen set of toolsets:

```json
{
  "mcpServers": {
    "humboldt-geoai": {
      "command": "geoai-mcp",
      "args": ["--toolsets", "core,terrain,raster", "--workspace", "/absolute/path/to/geoai_layers"]
    }
  }
}
```

If the console script is not on the `PATH` of the app, point at the interpreter of the environment where Humboldt is installed.

macOS and Linux:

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

Windows:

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

## Where each client reads it

| Client | File | Notes |
|---|---|---|
| Claude Desktop | `~/Library/Application Support/Claude/claude_desktop_config.json` (macOS), `%APPDATA%\Claude\claude_desktop_config.json` (Windows) | Top-level key `mcpServers`. Restart the app. |
| Cursor | `~/.cursor/mcp.json`, or `.cursor/mcp.json` in a project | Top-level key `mcpServers`. |
| VS Code | `.vscode/mcp.json` in the workspace | Use the key `servers` and add `"type": "stdio"` to the entry. |
| Antigravity | Manage MCP Servers in the settings | Paste the server entry. |

VS Code example:

```json
{
  "servers": {
    "humboldt-geoai": {
      "type": "stdio",
      "command": "geoai-mcp",
      "args": ["--workspace", "/absolute/path/to/geoai_layers"]
    }
  }
}
```

## Check it works

```bash
geoai doctor --offline   # includes an MCP initialize / tools/list / tool call round trip
geoai-mcp --version
```

Then ask your client: "List your Humboldt tools." On the `core` profile you should see 17 tools; ask for something outside it, for example "find tools for viewsheds", and the model will use `search_tools`.
