# Humboldt GeoAI: working rules for coding agents

Humboldt GeoAI (distribution `humboldt-geoai`, import package `humboldt_geoai`) is a registry of 150 geospatial tools with four front ends: the `geoai` CLI, the `humboldt` terminal chat agent, the `geoai-mcp` stdio MCP server, and `geoai serve`, a localhost bridge for the browser workbench (`workbench.html`). Read [docs/architecture.md](docs/architecture.md) first; this file only holds the rules.

## Layout

- `src/humboldt_geoai/`: the library, console scripts, `data/` (harness JSON) and `plugins/`.
- `src/*.py` and `src/plugins/`: deprecated flat import shims, removed in 0.10. Do not add new ones; `tests/test_legacy_shims.py` lists the single exception.
- `tests/`: pytest suite. `scripts/`: release and docs tooling (generate, bump, smoke, drift checks).
- `index.html`, `workbench.html`, `reference.html`, `guide.html`, `assets/`: the GitHub Pages site, kept at the repository root.
- `docs/`: documentation index, architecture, MCP guide, tool tutorial. History lives in [CHANGELOG.md](CHANGELOG.md).

## Commands

```bash
pip install -e ".[dev,all]"
make check                                   # ruff, mypy, drift check, tests
python scripts/generate_tools_md.py          # regenerate TOOLS.md and assets/tools-catalog.{json,js}
python scripts/generate_tools_md.py --check  # what CI runs
python scripts/bump_version.py 0.10.0        # the only way to change the version
geoai doctor                                 # environment self-check
geoai eval                                   # routing, repair and cache benchmarks
```

## Rules

1. **Honest failure.** A tool never fabricates data. On an upstream error return an explicit error payload, not a fallback value.
2. **Tests use real or hand-computed values** and never reach the network (non-loopback access is blocked in `tests/conftest.py`; mock the call). No `skip` or `xfail` placeholders for debatable behavior.
3. **Version and tool count are never typed by hand** in docs or pages. `scripts/generate_tools_md.py --check` fails on a stale value; running it without `--check` fixes them.
4. **Adding a tool** means: implement it, register it in `tool_registry.py`, add it to `tool_categories.py` and the examples in `scripts/generate_tools_md.py`, add benchmark prompts to `data/harness_benchmark_prompts.json`, regenerate the docs, and add a test with a known answer.
5. **Held-out routing prompts are off limits to tuning.** `data/harness_heldout_prompts.json` is never read by `harness_optimizer.py`, never copied into `harness_knowledge.json`, and tool changes must not be justified by the held-out score alone.
6. **File writes** go through `tool_common.safe_output_path`. The bridge keeps its origin allowlist and bearer token (see [SECURITY.md](SECURITY.md)). Never commit `.env` or any key.
7. **Style is enforced by `ruff.toml` and mypy**, not by meta tests. Do not use `print` outside the CLI modules, do not configure logging or write `os.environ` at import time, and catch specific exceptions (the `except Exception` count is a ratchet that only goes down).
8. **No em dashes** in prose (README, docs, CHANGELOG, site copy).
9. **Keep command and tool names stable**: `geoai`, `humboldt`, `geoai-mcp`, `geoai-web` and every tool name are public API.

## Pull requests

Small, focused PRs; CI must be green (lint job, 3.10 to 3.12 tests, smoke install, codespell, gitleaks). Add an entry under `## [Unreleased]` in `CHANGELOG.md` for any user-visible change. Do not tag or publish a release without the owner; tags named `v*` trigger the release workflow.

## Notes for the next agent

- 2026-12-13, P6: docs, changelog, release workflow, held-out benchmark and `geoai doctor` landed. The dated agent log was moved into `CHANGELOG.md`; add new notes there, not here. Known gaps: 28 `xfail` placeholders remain for helpers that were never implemented, `except Exception` handlers are still numerous (ratchet in `tests/test_meta_except_handlers.py`), the held-out Top-1 is about 0.51, and PyPI publishing is not set up (it depends on the owner's distribution-name decision).

### 2026-12-17 - GSLR Supervised Learning Tools
- Integrated capabilities from *Geospatial Supervised Learning using R* (Maxwell, Farhadpour, and Solouki, https://www.wvview.org/gslr/index.html) as 11 new built-in tools in `src/humboldt_geoai/spectral_tools.py`, `src/humboldt_geoai/ml_tools.py`, and `src/humboldt_geoai/gslr_raster_tools.py`, each exposing `register_tools()` wired into `src/humboldt_geoai/tool_registry.py`.
- Coverage by chapter: band ratios, tasseled cap, and PCA (Ch. 2); convolution filters and terrain parameters (Ch. 2); lidar grid metrics (Ch. 5); zonal statistics for image objects (Ch. 7); accuracy assessment (Ch. 8); OLS regression (Ch. 9); random forest with out-of-bag accuracy and permutation importance (Ch. 10); k-fold cross-validation (Ch. 13-14); spatial block and leave-location-out cross-validation (Ch. 15).
- **Technical Notes**: Pure standard-library implementations (no numpy/scikit-learn dependency) to match the project's dependency footprint; all randomized methods take an explicit seed so results are reproducible.
- **Limitations**: The deep-learning chapters (torch-based CNN/UNet semantic segmentation), GAM/EBM interpretable models, and MaxEnt presence-only modeling are not implemented. Grid tools operate on small text grids rather than GeoTIFF files, and classifiers expect small in-memory CSV samples.

