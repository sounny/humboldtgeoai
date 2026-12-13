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

Once the virtual environment is activated, you can install the necessary dependencies from `requirements.txt`:

```bash
pip install -r requirements.txt
```

You might also want to install `pytest` and `pytest-mock` if they are not included:

```bash
pip install pytest pytest-mock
```

## Running Tests

You can run the test suite using `pytest`. Before running the tests, ensure that the current directory is added to your `PYTHONPATH` so the modules can be found correctly:

```bash
export PYTHONPATH=$PYTHONPATH:$(pwd)
python3 -m pytest
```

## Where Tests Live

All tests are located in the `tests/` directory at the root of the repository.

## Version and tool count

Both numbers have one source and must never be edited by hand in docs or web pages.

- The version lives only in `pyproject.toml`. At runtime `geoai_version.get_version()` reads it from a source checkout and falls back to the installed package metadata. Change it with `python scripts/bump_version.py 0.9.0` (or `patch`, `minor`, `major`), which also regenerates the derived docs.
- The tool count comes from the live registry (`tool_registry.create_registry()`). Static pages and READMEs that state it are rewritten by `python scripts/generate_tools_md.py` and verified by `python scripts/generate_tools_md.py --check`, which CI runs. The check fails with a file and line for every stale version, tool count or category count.
