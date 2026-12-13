"""Issue forms must ask for `geoai doctor` output, and that command must exist."""

from pathlib import Path

import pytest

from humboldt_geoai.geoai_cli import _build_parser

TEMPLATES = Path(__file__).resolve().parents[1] / ".github" / "ISSUE_TEMPLATE"


def test_bug_report_requires_doctor_output():
    text = (TEMPLATES / "bug_report.yml").read_text(encoding="utf-8")
    assert "geoai doctor" in text
    assert "\u2014" not in text
    assert not (TEMPLATES / "bug_report.md").exists()


def test_doctor_field_is_required_in_the_parsed_form():
    yaml = pytest.importorskip("yaml")
    form = yaml.safe_load((TEMPLATES / "bug_report.yml").read_text(encoding="utf-8"))
    fields = {item.get("id"): item for item in form["body"] if item.get("id")}
    assert fields["doctor"]["validations"]["required"] is True
    assert fields["doctor"]["type"] == "textarea"


def test_feature_request_and_config_exist():
    assert (TEMPLATES / "feature_request.yml").is_file()
    config = (TEMPLATES / "config.yml").read_text(encoding="utf-8")
    assert "blank_issues_enabled: false" in config
    assert "SECURITY.md" in config


def test_the_command_the_templates_mention_is_registered():
    parser = _build_parser()
    args = parser.parse_args(["doctor", "--offline"])
    assert args.command == "doctor"
