"""Setuptools shim: ship the deprecated flat import modules in ``src/`` without listing them by hand."""

from pathlib import Path

from setuptools import setup

setup(py_modules=sorted(path.stem for path in (Path(__file__).resolve().parent / "src").glob("*.py")))
