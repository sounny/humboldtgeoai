.PHONY: help install test lint docs-check smoke check

help:
	@echo "Available commands:"
	@echo "  make install     - Editable install with dev and all extras"
	@echo "  make test        - Run the test suite"
	@echo "  make lint        - Run ruff and mypy"
	@echo "  make docs-check  - Verify generated docs, version and tool counts are in sync"
	@echo "  make smoke       - Non-editable install into a clean venv and run every console script"
	@echo "  make check       - lint, docs-check and test"

install:
	pip install -e ".[dev,all]"

test:
	python -m pytest -q

lint:
	ruff check .
	mypy

docs-check:
	python scripts/generate_tools_md.py --check

smoke:
	python scripts/smoke_install.py

check: lint docs-check test
