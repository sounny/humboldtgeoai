"""Static checks for the published site: sharing metadata, favicons, crawl files and copy rules."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SITE_ORIGIN = "https://humboldt.sounny.com"
PAGES = ["index.html", "workbench.html", "reference.html", "guide.html"]


def _read(name: str) -> str:
    return (REPO_ROOT / name).read_text(encoding="utf-8")


@pytest.mark.parametrize("page", PAGES)
def test_page_has_sharing_metadata(page: str) -> None:
    html = _read(page)
    for needle in (
        'property="og:title"',
        'property="og:description"',
        'property="og:image"',
        'property="og:url"',
        'name="twitter:card" content="summary_large_image"',
        'name="theme-color"',
        'rel="icon"',
        'rel="apple-touch-icon"',
    ):
        assert needle in html, f"{page} is missing {needle}"
    canonical = re.search(r'<link rel="canonical" href="([^"]+)"', html)
    assert canonical, f"{page} has no canonical link"
    expected = SITE_ORIGIN + "/" + ("" if page == "index.html" else page)
    assert canonical.group(1) == expected


@pytest.mark.parametrize("page", PAGES)
def test_page_has_h1_skip_link_and_main(page: str) -> None:
    html = _read(page)
    # reference.html renders one view at a time, so it carries several h1 templates but shows exactly one.
    assert re.search(r"<h1[\s>]", html)
    assert 'class="skip-link"' in html
    assert re.search(r"<main\b[^>]*\bid=", html)


@pytest.mark.parametrize("page", PAGES)
def test_page_copy_has_no_em_dash(page: str) -> None:
    html = _read(page)
    assert "\u2014" not in html
    assert "&mdash;" not in html


@pytest.mark.parametrize("page", PAGES)
def test_local_asset_references_exist(page: str) -> None:
    html = _read(page)
    refs = re.findall(r'(?:src|href)="((?:assets/|favicon)[^"#?]+)"', html)
    assert refs
    for ref in refs:
        assert (REPO_ROOT / ref).is_file(), f"{page} references missing file {ref}"


def test_social_preview_and_favicon_files() -> None:
    png = (REPO_ROOT / "assets" / "social-preview.png").read_bytes()
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert int.from_bytes(png[16:20], "big") == 1200
    assert int.from_bytes(png[20:24], "big") == 630
    assert (REPO_ROOT / "favicon.ico").read_bytes()[:4] == b"\x00\x00\x01\x00"


def test_robots_and_sitemap_list_every_page() -> None:
    robots = _read("robots.txt")
    assert f"Sitemap: {SITE_ORIGIN}/sitemap.xml" in robots
    sitemap = _read("sitemap.xml")
    for page in PAGES:
        loc = SITE_ORIGIN + "/" + ("" if page == "index.html" else page)
        assert f"<loc>{loc}</loc>" in sitemap


def test_workbench_does_not_probe_bridge_on_first_visit() -> None:
    html = _read("workbench.html")
    assert "humboldt_bridge_seen" in html
    assert re.search(r"if \(seenBridge\) pingLocalBridge\(false\);", html)
    assert "geoai serve" in html
