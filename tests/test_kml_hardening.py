"""load_kml must refuse DOCTYPE/ENTITY tricks and oversized input while still parsing normal KML."""

from __future__ import annotations

import pytest

from humboldt_geoai.file_loaders import load_kml

KML_NS = """<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2"><Document>
<Placemark><Point><coordinates>7.7511,48.5819,0</coordinates></Point></Placemark>
<!-- a comment that mentions DOCTYPE and ENTITY is harmless -->
</Document></kml>"""

KML_NO_NS = "<kml><Placemark><Point><coordinates>-0.5,0.25</coordinates></Point></Placemark></kml>"

EXTERNAL_ENTITY = """<?xml version="1.0"?>
<!DOCTYPE kml [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>
<kml><Placemark><name>&xxe;</name><Point><coordinates>1,2</coordinates></Point></Placemark></kml>"""

BILLION_LAUGHS = """<?xml version="1.0"?>
<!DOCTYPE kml [
<!ENTITY a "aaaaaaaaaa">
<!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">
<!ENTITY c "&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;">
<!ENTITY d "&c;&c;&c;&c;&c;&c;&c;&c;&c;&c;">
]>
<kml><Placemark><name>&d;</name><Point><coordinates>1,2</coordinates></Point></Placemark></kml>"""

PLAIN_DOCTYPE = '<?xml version="1.0"?><!DOCTYPE kml><kml><Placemark><Point><coordinates>1,2</coordinates></Point></Placemark></kml>'


def test_namespaced_kml_still_parses_despite_doctype_words_in_comment():
    out = load_kml(KML_NS)
    assert "48.5819" in out and "7.7511" in out
    assert not out.startswith("Error")


def test_kml_without_namespace_parses_negative_coordinates():
    out = load_kml(KML_NO_NS)
    assert "0.25" in out and "-0.5" in out


@pytest.mark.parametrize("payload", [EXTERNAL_ENTITY, BILLION_LAUGHS, PLAIN_DOCTYPE])
def test_dtd_and_entities_are_rejected(payload):
    out = load_kml(payload)
    assert out.startswith("Error parsing KML")
    assert "DOCTYPE" in out or "entity" in out.lower()
    assert "root:" not in out and "aaaaaaaaaa" not in out


def test_external_entity_never_leaks_file_contents(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP-SECRET-VALUE", encoding="utf-8")
    payload = EXTERNAL_ENTITY.replace("file:///etc/passwd", secret.as_uri())
    assert "TOP-SECRET-VALUE" not in load_kml(payload)


def test_oversized_kml_is_rejected_before_parsing():
    huge = "<kml>" + ("<!-- pad -->" * 1_000_000) + "</kml>"
    out = load_kml(huge)
    assert out.startswith("Error parsing KML")
    assert "too large" in out.lower()


def test_malformed_kml_still_reports_a_parse_error():
    assert load_kml("<kml><Placemark>").startswith("Error parsing KML")
