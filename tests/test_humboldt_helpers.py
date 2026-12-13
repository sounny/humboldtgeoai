"""Unit tests for the small helpers in humboldt_geoai.humboldt."""

from unittest.mock import MagicMock, patch

from humboldt_geoai import humboldt


def test_is_package_installed_found():
    with patch("importlib.util.find_spec", return_value=MagicMock()):
        assert humboldt.is_package_installed("some_package") is True


def test_is_package_installed_not_found():
    with patch("importlib.util.find_spec", return_value=None):
        assert humboldt.is_package_installed("some_package") is False


def test_is_package_installed_error():
    with patch("importlib.util.find_spec", side_effect=ImportError):
        assert humboldt.is_package_installed("some_package") is False


def test_build_parser():
    parser = humboldt.build_parser()
    args = parser.parse_args(["--skip-deps", "--debug"])
    assert args.skip_deps is True
    assert args.debug is True
