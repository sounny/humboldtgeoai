"""Capture real Workbench screenshots across 11 interactive states into assets/guide/.

Starts an in-process ThreadingHTTPServer (workbench_server) on a free port
and a local static HTTP server (`python -m http.server`) on a free port, then
drives headless Chromium via Playwright at 1440x900 with zero synthetic data.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import List

from playwright.sync_api import Page, sync_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from humboldt_geoai.layer_store import LayerStore
from humboldt_geoai.tool_registry import create_registry
from humboldt_geoai.workbench_server import create_workbench_server


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_port(port: int, timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.4):
                return
        except OSError:
            time.sleep(0.1)
    raise RuntimeError(f"Port {port} did not become ready within {timeout}s.")


def _settle_map(page: Page, ms: int = 1200) -> None:
    try:
        page.wait_for_load_state("networkidle", timeout=4000)
    except Exception:
        pass
    page.wait_for_timeout(ms)


def capture_all(out_dir: Path) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    static_port = _free_port()
    tool_count = len(create_registry().list_tool_names())
    saved: List[Path] = []

    with tempfile.TemporaryDirectory(prefix="humboldt_guide_") as tmpdir:
        store = LayerStore(workspace_dir=tmpdir)
        bridge_token = "screenshot-bridge-token-0123456789"
        bridge = create_workbench_server(
            host="127.0.0.1",
            port=0,
            layer_store=store,
            token=bridge_token,
            allow_origins=[f"http://127.0.0.1:{static_port}"],
        )
        bridge_port = int(bridge.server_address[1])
        bridge_thread = threading.Thread(target=bridge.serve_forever, daemon=True)
        bridge_thread.start()

        static_proc = subprocess.Popen(
            [sys.executable, "-m", "http.server", str(static_port), "--bind", "127.0.0.1"],
            cwd=str(REPO_ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            _wait_for_port(static_port)
            base_url = f"http://127.0.0.1:{static_port}/workbench.html"
            bridge_url = f"http://127.0.0.1:{bridge_port}"

            with sync_playwright() as pw:
                browser = pw.chromium.launch(headless=True)
                try:
                    # 00: Welcome Tour on fresh visit (no humboldt_tour_done in localStorage)
                    ctx_tour = browser.new_context(viewport={"width": 1440, "height": 900})
                    page_tour = ctx_tour.new_page()
                    page_tour.goto(base_url, wait_until="domcontentloaded")
                    page_tour.wait_for_selector("#welcome-tour-card.visible", timeout=8000)
                    _settle_map(page_tour, 1500)
                    p0 = out_dir / "00-welcome-tour.png"
                    page_tour.screenshot(path=str(p0))
                    saved.append(p0)
                    ctx_tour.close()

                    # Main walkthrough context with tour marked done
                    ctx = browser.new_context(viewport={"width": 1440, "height": 900})
                    ctx.add_init_script("localStorage.setItem('humboldt_tour_done', '1');")
                    page = ctx.new_page()
                    page.goto(base_url, wait_until="domcontentloaded")
                    page.wait_for_selector("#map", timeout=8000)

                    # Point page at the live workbench_server bridge and wait for any initial 8765 probe to settle
                    page.wait_for_timeout(500)
                    page.evaluate(
                        """async ([url, token]) => {
                            state.bridgeUrl = url;
                            state.bridgeToken = token;
                            const el = document.getElementById('local-bridge-url');
                            if (el) el.value = url;
                            await pingLocalBridge(false);
                        }""",
                        [bridge_url, bridge_token],
                    )
                    _settle_map(page, 2200)
                    # Ensure live bridge pill stays connected after initial load settle
                    page.evaluate(
                        """async ([url, token]) => {
                            state.bridgeUrl = url;
                            state.bridgeToken = token;
                            const el = document.getElementById('local-bridge-url');
                            if (el) el.value = url;
                            await pingLocalBridge(false);
                        }""",
                        [bridge_url, bridge_token],
                    )
                    page.wait_for_selector("#bridge-status-pill.connected", timeout=5000)

                    # 01: Overview
                    p1 = out_dir / "01-overview.png"
                    page.screenshot(path=str(p1))
                    saved.append(p1)

                    # 02: Help Dialog
                    page.click("#help-btn")
                    page.wait_for_selector("#help-dialog[open]", timeout=5000)
                    page.wait_for_timeout(300)
                    p2 = out_dir / "02-help-dialog.png"
                    page.screenshot(path=str(p2))
                    saved.append(p2)
                    page.keyboard.press("Escape")
                    page.wait_for_timeout(200)

                    # 03: Import real GeoJSON layer
                    tram_file = str(REPO_ROOT / "examples" / "strasbourg_tram_stops.geojson")
                    page.set_input_files("#file-import-input", tram_file)
                    page.wait_for_selector(".layer-card", timeout=6000)
                    _settle_map(page, 1000)
                    p3 = out_dir / "03-import-layer.png"
                    page.screenshot(path=str(p3))
                    saved.append(p3)

                    # 04: Layer Inspector (Stats Summary tab visible alongside active table)
                    page.click(".drawer-tab:nth-child(3)")
                    page.wait_for_timeout(250)
                    p4 = out_dir / "04-layer-inspector.png"
                    page.screenshot(path=str(p4))
                    saved.append(p4)
                    page.click(".drawer-tab:nth-child(1)")
                    page.wait_for_timeout(200)

                    # 05: Quick Op Buffer 10 km
                    page.click("button:has-text('Buffer 10 km')")
                    page.wait_for_timeout(800)
                    p5 = out_dir / "05-quick-op-buffer.png"
                    page.screenshot(path=str(p5))
                    saved.append(p5)

                    # Hide the wide 10 km buffer so basemap streets and tram stops stay crisp for subsequent shots
                    page.evaluate("toggleLayerVisibility('@buf_strasbourg_tram_stops')")
                    page.wait_for_timeout(200)

                    # 06: Catalog Tool Runner executing real offline tool via bridge
                    page.click("#rtab-runner")
                    page.wait_for_selector("#pane-runner.active", timeout=4000)
                    page.evaluate("selectCatalogTool('calculate_line_sinuosity_metrics')")
                    page.wait_for_timeout(250)
                    page.click("#pane-runner button:has-text('Execute Tool')")
                    page.wait_for_timeout(1200)
                    # Open Runner tab again so UI shows the executed tool & arguments while map shows plotted route
                    page.click("#rtab-runner")
                    page.wait_for_timeout(400)
                    p6 = out_dir / "06-tool-runner.png"
                    page.screenshot(path=str(p6))
                    saved.append(p6)

                    # 07: Command Palette (Ctrl+K)
                    page.keyboard.press("Control+k")
                    page.wait_for_selector("#command-palette-dialog[open]", timeout=4000)
                    page.fill("#palette-search", "dbscan")
                    page.wait_for_timeout(250)
                    p7 = out_dir / "07-command-palette.png"
                    page.screenshot(path=str(p7))
                    saved.append(p7)
                    page.keyboard.press("Escape")
                    page.wait_for_timeout(200)

                    # Switch back to Copilot & Local Python (126) mode
                    page.click("#rtab-copilot")
                    page.click("#mode-local")
                    page.click("#local-config-box button:has-text('Connect')")
                    page.wait_for_timeout(500)
                    p8 = out_dir / "08-bridge-connected.png"
                    page.screenshot(path=str(p8))
                    saved.append(p8)

                    # 09: Route preview (/api/route)
                    page.fill("#agent-prompt", "Analyze flood risk, river discharge, and earthquakes near Strasbourg")
                    page.click("#local-config-box button:has-text('Route')")
                    page.wait_for_function(
                        "() => document.getElementById('agent-stream-log').innerText.includes('Top-12 routed tools')",
                        timeout=8000,
                    )
                    page.wait_for_timeout(250)
                    p9 = out_dir / "09-route-preview.png"
                    page.screenshot(path=str(p9))
                    saved.append(p9)

                    # 10: Eval results (/api/eval)
                    page.click("#local-config-box button:has-text('Audit')")
                    page.wait_for_function(
                        "() => document.getElementById('agent-stream-log').innerText"
                        f".includes('Audit: {tool_count} tools')",
                        timeout=25000,
                    )
                    page.wait_for_timeout(300)
                    p10 = out_dir / "10-eval-results.png"
                    page.screenshot(path=str(p10))
                    saved.append(p10)

                    ctx.close()
                finally:
                    browser.close()
        finally:
            static_proc.terminate()
            try:
                static_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                static_proc.kill()
            bridge.shutdown()
            bridge.server_close()
            bridge_thread.join(timeout=5)

    return saved


def capture_site_assets(root: Path) -> List[Path]:
    """Render the favicon set from the SVG emblem and a 1200x630 social preview from the live Workbench.

    The preview is a real screenshot: the Strasbourg tram stops example layer imported into the Workbench, with
    a 1 km buffer drawn by the browser engine. Needs Pillow only for the multi-size favicon.ico.
    """
    from PIL import Image

    assets = root / "assets"
    saved: List[Path] = []
    static_port = _free_port()
    static_proc = subprocess.Popen(
        [sys.executable, "-m", "http.server", str(static_port), "--bind", "127.0.0.1"],
        cwd=str(REPO_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_for_port(static_port)
        base = f"http://127.0.0.1:{static_port}"
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            try:
                for size, name in ((32, "favicon-32.png"), (48, "favicon-48.png"), (180, "apple-touch-icon.png")):
                    ctx = browser.new_context(viewport={"width": size, "height": size})
                    page = ctx.new_page()
                    page.set_content(
                        '<body style="margin:0;background:transparent">'
                        f'<img src="{base}/assets/humboldt-icon.svg" '
                        'style="width:100vw;height:100vh;display:block"></body>'
                    )
                    page.wait_for_function("() => document.images[0].complete")
                    target = assets / name
                    page.screenshot(path=str(target), omit_background=True)
                    saved.append(target)
                    ctx.close()

                ctx = browser.new_context(viewport={"width": 1200, "height": 630})
                ctx.add_init_script("localStorage.setItem('humboldt_tour_done', '1');")
                page = ctx.new_page()
                page.goto(f"{base}/workbench.html", wait_until="domcontentloaded")
                page.wait_for_selector("#map", timeout=8000)
                tram_stops = REPO_ROOT / "examples" / "strasbourg_tram_stops.geojson"
                page.set_input_files("#file-import-input", str(tram_stops))
                page.wait_for_selector(".layer-card", timeout=6000)
                _settle_map(page, 2500)
                preview = assets / "social-preview.png"
                page.screenshot(path=str(preview))
                saved.append(preview)
                ctx.close()
            finally:
                browser.close()
    finally:
        static_proc.terminate()
        try:
            static_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            static_proc.kill()

    ico_source = Image.open(assets / "favicon-48.png").convert("RGBA")
    ico_path = root / "favicon.ico"
    ico_source.save(ico_path, format="ICO", sizes=[(16, 16), (32, 32), (48, 48)])
    saved.append(ico_path)
    (assets / "favicon-48.png").unlink()
    return [p for p in saved if p.exists()]


def main() -> int:
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    if "--site-assets" in sys.argv[1:]:
        for p in capture_site_assets(REPO_ROOT):
            if p.stat().st_size <= 0:
                raise RuntimeError(f"Empty asset: {p}")
        return 0
    out_dir = REPO_ROOT / "assets" / "guide"
    paths = capture_all(out_dir)
    for p in paths:
        size = p.stat().st_size if p.exists() else 0
        if size <= 0:
            raise RuntimeError(f"Empty screenshot: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
