# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
- Entries start from this point.

### Changed
- Package structure: the library moved into the `humboldt_geoai` package under `src/` (data files in `humboldt_geoai/data`, plugins in `humboldt_geoai/plugins`), and the distribution was renamed from `geoaiagents` to `humboldt-geoai`. Console scripts (`geoai`, `humboldt`, `geoai-mcp`, `geoai-web`), tool names and the `pip install git+https://github.com/sounny/humboldtgeoai` URL are unchanged. Packages are discovered from `src/` instead of a hand-written `py-modules` list.
- Upgrade note: run `pip uninstall geoaiagents` before installing `humboldt-geoai`, because both install the same console scripts. The old extras form `pip install "geoaiagents[all] @ git+..."` is now `pip install "humboldt-geoai[all] @ git+..."`.
- Root clutter removed (`plan.md`, `submit.py`, `tox.ini`, `requirements-dev.txt`); `ideas.md` moved to `docs/`; the `Makefile` is the single task runner and `requirements.txt` is a documented mirror of `pyproject.toml`.

### Deprecated
- The flat import names (`import geocode`, `import tool_registry`, `import plugins.example_plugin`, ...) still work through shims in `src/` that alias the `humboldt_geoai` module and emit a `DeprecationWarning`. They are removed in 0.10; import `humboldt_geoai.<module>` instead.

### Fixed
- A non-editable install now ships every module and the harness JSON data files (`llm_utils` and the data files were missing), and `geoai eval` no longer crashes when the `examples/` fixtures are absent (the fixture based workflow and cache benchmarks are reported as skipped). CI runs an install smoke job (clean venv, `pip install .` and the pushed commit via `git+https://...`, then every console script).

### Security
- `geoai serve` bridge: exact-match CORS allowlist (no `*`), `Host` validation against DNS rebinding, `415` for non-JSON POST bodies, per-run bearer token on every endpoint except `GET /api/health`, Private Network Access header only for allowed origins, and a new `geoai serve --allow-origin` flag.
- `export_layer` and other file-writing tools are confined to the workspace (or current directory); suffix allowlist; `--allow-paths` / `GEOAI_ALLOW_PATHS=1` opt out. Added `tool_common.safe_output_path`.
- `load_kml` rejects DOCTYPE and entity declarations (XXE, entity expansion) and caps input size.
- `install_requirements.py` validates every requirements line (no option injection), confines the file to the working directory, and calls `pip install --`.
- `.env` is no longer tracked and is gitignored (`.env.example` is the template); gitleaks now blocks CI on findings, with a `.gitleaks.toml` config.
- MCP server (`mcp_server.py`, new `mcp_profiles.py`): `tools/list` defaults to the `core` profile (15 flagship tools plus `search_tools` and `describe_tool`, about 9 KB instead of 92 KB); `--profile full`, `--toolsets` and `GEOAI_MCP_PROFILE` / `GEOAI_MCP_TOOLSETS` list more, and every tool stays callable by name. Unknown tools, bad arguments and tool failures return `isError: true` with a repair hint; notifications never get a response. Tools carry annotations, JSON output adds `structuredContent`, and `@layer` handles are `layer://` resources. `tests/test_mcp_conformance.py` spawns the real server and enforces a 15 KB budget.
