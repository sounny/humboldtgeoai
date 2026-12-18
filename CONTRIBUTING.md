# Contributing

Thank you for your interest in contributing to GeoAI Agents! Here are some instructions to help you get started with the development environment.

## Setting up a Virtual Environment

It is recommended to use a virtual environment for development. You can set one up using the following commands:

```bash
# Create a virtual environment named 'venv'
python3 -m venv venv

# Activate the virtual environment
# On Linux/macOS:
source venv/bin/activate
# On Windows:
# venv\Scripts\activate
```

## Installing Dependencies

Once the virtual environment is activated, install the package in editable mode with the development and optional extras (the library lives in `src/humboldt_geoai`):

```bash
pip install -e ".[dev,all]"
```

`pyproject.toml` is the single source of truth for dependencies. `requirements.txt` only mirrors the core dependencies plus the `all` extra for `install_requirements.py` and `humboldt --auto-install`.

## Running Tests

Run the suite with `make test` (or `python -m pytest`). `pytest.ini` puts `src/` on the import path, and `make check` also runs ruff, mypy and the generated-docs drift check.

## Where Tests Live

All tests are located in the `tests/` directory at the root of the repository.

## Version and tool count

Both numbers have one source and must never be edited by hand in docs or web pages.

- The version lives only in `pyproject.toml`. At runtime `humboldt_geoai.geoai_version.get_version()` reads it from a source checkout and falls back to the installed package metadata. Change it with `python scripts/bump_version.py 0.9.0` (or `patch`, `minor`, `major`), which also regenerates the derived docs.
- The tool count comes from the live registry (`humboldt_geoai.tool_registry.create_registry()`). Static pages and READMEs that state it are rewritten by `python scripts/generate_tools_md.py` and verified by `python scripts/generate_tools_md.py --check`, which CI runs. The check fails with a file and line for every stale version, tool count or category count.
## Releasing

Releases are cut by the maintainer from `main`:

1. Move the `## [Unreleased]` entries in `CHANGELOG.md` under a new `## [X.Y.Z] - YYYY-MM-DD` heading (Keep a Changelog format).
2. Run `python scripts/bump_version.py X.Y.Z`, review the diff, and merge it through a pull request with green CI.
3. Tag the merge commit and push the tag: `git tag vX.Y.Z && git push origin vX.Y.Z`.

The `Release` workflow (`.github/workflows/release.yml`) then runs the test suite, checks that the tag matches `pyproject.toml`, builds the sdist and wheel, installs the wheel in a clean virtual environment, and creates a GitHub release with both files attached and the changelog section as notes (`python scripts/changelog_section.py vX.Y.Z` prints it). A tag without a changelog section fails the workflow. Nothing is uploaded to PyPI.

## Bug reports

Issue forms ask for the output of `geoai doctor`. Please run it before filing, and include it when you review a report.
