"""Install the project the way a user would and exercise every console script.

The unit tests import the code from the source tree (editable install, or the repository root on
``sys.path``), so they cannot notice a module, data file or entry point that is missing from the built
distribution. This script installs a non-editable copy into a clean virtual environment, runs from an
empty directory so nothing can be imported from the checkout, and checks:

* ``geoai --version`` and ``geoai list-tools``
* ``humboldt --help``
* ``geoai-mcp``: initialize, tools/list and a tools/call round trip over stdio
* ``geoai eval --json``: the packaged routing knowledge and benchmark are readable
* ``geoai serve``: the local bridge answers ``/api/health``

Usage::

    python scripts/smoke_install.py                        # install this checkout
    python scripts/smoke_install.py --source git+https://github.com/sounny/humboldtgeoai@main
    python scripts/smoke_install.py --venv /tmp/existing-venv   # reuse a venv (skips creating one)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
MIN_TOOLS = 100
BRIDGE_PORT_RANGE_START = 18765


class SmokeFailure(RuntimeError):
    """Raised when a smoke check fails."""


def _bin(venv: Path, name: str) -> str:
    folder = "Scripts" if os.name == "nt" else "bin"
    suffix = ".exe" if os.name == "nt" else ""
    return str(venv / folder / f"{name}{suffix}")


def _clean_env() -> Dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "VIRTUAL_ENV", "GEOAI_PLUGIN_MODULES"}}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _run(cmd: List[str], cwd: Path, timeout: int = 600, input_text: Optional[str] = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd, cwd=str(cwd), env=_clean_env(), input=input_text, capture_output=True, text=True,
        encoding="utf-8", timeout=timeout, check=False,
    )


def _require(proc: subprocess.CompletedProcess, label: str) -> str:
    if proc.returncode != 0:
        raise SmokeFailure(f"{label} exited {proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
    return proc.stdout


def _check_version_and_tools(venv: Path, work: Path) -> str:
    version = _require(_run([_bin(venv, "geoai"), "--version"], work), "geoai --version").strip().split()[-1]
    listing = _require(_run([_bin(venv, "geoai"), "list-tools"], work), "geoai list-tools")
    count = len([line for line in listing.splitlines() if line.strip()])
    if count < MIN_TOOLS or "calculate_distance" not in listing:
        raise SmokeFailure(f"geoai list-tools printed {count} lines and looks incomplete:\n{listing[:400]}")
    print(f"ok  geoai --version ({version}) and list-tools ({count} lines)")
    return version


def _check_humboldt_help(venv: Path, work: Path) -> None:
    out = _require(_run([_bin(venv, "humboldt"), "--help"], work), "humboldt --help")
    if "usage" not in out.lower():
        raise SmokeFailure(f"humboldt --help printed no usage text:\n{out[:400]}")
    print("ok  humboldt --help")


def _check_mcp(venv: Path, work: Path, expected_version: str) -> None:
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "smoke", "version": "0"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "calculate_distance",
            "arguments": {"coordinates": "0,0,0,1"}}},
    ]
    proc = _run([_bin(venv, "geoai-mcp")], work, timeout=120, input_text="\n".join(json.dumps(r) for r in requests) + "\n")
    replies = {}
    for line in _require(proc, "geoai-mcp").splitlines():
        if line.strip():
            message = json.loads(line)
            replies[message.get("id")] = message
    if set(replies) != {1, 2, 3}:
        raise SmokeFailure(f"geoai-mcp replied to ids {sorted(map(str, replies))}, expected 1, 2 and 3 only")
    server_info = replies[1]["result"]["serverInfo"]
    if server_info.get("version") != expected_version:
        raise SmokeFailure(f"MCP serverInfo.version {server_info.get('version')!r} != installed version {expected_version!r}")
    tools = replies[2]["result"]["tools"]
    if not tools:
        raise SmokeFailure("geoai-mcp tools/list returned no tools")
    call = replies[3]["result"]
    if call.get("isError") or "111.20" not in json.dumps(call):
        raise SmokeFailure(f"calculate_distance round trip looks wrong: {json.dumps(call)[:400]}")
    print(f"ok  geoai-mcp initialize, tools/list ({len(tools)} listed) and tools/call")


def _check_eval(venv: Path, work: Path) -> None:
    out = _require(_run([_bin(venv, "geoai"), "eval", "--json"], work, timeout=900), "geoai eval --json")
    report = json.loads(out)
    routing = report["routing_eval"]
    if routing["benchmark_size"] < MIN_TOOLS or routing["top1_accuracy"] < 0.9:
        raise SmokeFailure(f"routing benchmark or knowledge file not packaged correctly: {json.dumps(routing)}")
    heldout = report.get("routing_heldout", {}).get("paraphrase", {})
    if heldout.get("benchmark_size", 0) < MIN_TOOLS:
        raise SmokeFailure(f"held-out routing benchmark not packaged correctly: {json.dumps(heldout)[:400]}")
    print(
        f"ok  geoai eval (train top1={routing['top1_accuracy']}, benchmark={routing['benchmark_size']}, "
        f"heldout top1={heldout['top1_accuracy']}, heldout={heldout['benchmark_size']})"
    )


def _check_bridge(venv: Path, work: Path) -> None:
    port = BRIDGE_PORT_RANGE_START + os.getpid() % 1000
    token = "smoke-bridge-token-0123456789"
    server = subprocess.Popen(
        [_bin(venv, "geoai"), "serve", "--port", str(port)],
        cwd=str(work), env={**_clean_env(), "GEOAI_BRIDGE_TOKEN": token}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
    )
    try:
        request = urllib.request.Request(f"http://127.0.0.1:{port}/api/health", headers={"Authorization": f"Bearer {token}"})
        deadline = time.time() + 30
        last_error: Optional[Exception] = None
        while time.time() < deadline:
            if server.poll() is not None:
                raise SmokeFailure(f"geoai serve exited early with code {server.returncode}:\n{server.stdout.read() if server.stdout else ''}")
            try:
                with urllib.request.urlopen(request, timeout=3) as response:
                    body: Dict[str, Any] = json.loads(response.read().decode("utf-8"))
                break
            except OSError as exc:
                last_error = exc
                time.sleep(0.5)
        else:
            raise SmokeFailure(f"geoai serve never answered /api/health: {last_error}")
        if body.get("status") != "ok" or body.get("tool_count", 0) < MIN_TOOLS:
            raise SmokeFailure(f"unexpected /api/health payload: {body}")
        print(f"ok  geoai serve /api/health on port {port}")
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()


def _create_venv(path: Path) -> None:
    proc = subprocess.run([sys.executable, "-m", "venv", str(path)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise SmokeFailure(f"could not create a virtual environment:\n{proc.stderr}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=str(REPO_ROOT), help="pip requirement to install (default: this checkout).")
    parser.add_argument("--venv", help="Existing virtual environment to install into (default: a fresh temporary one).")
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="humboldt-smoke-") as tmp:
        tmp_path = Path(tmp)
        work = tmp_path / "work"
        work.mkdir()
        venv = Path(args.venv) if args.venv else tmp_path / "venv"
        try:
            if not args.venv:
                _create_venv(venv)
            install = _run([_bin(venv, "python"), "-m", "pip", "install", "--quiet", "--no-cache-dir", args.source], work)
            _require(install, f"pip install {args.source}")
            print(f"ok  pip install {args.source}")
            version = _check_version_and_tools(venv, work)
            _check_humboldt_help(venv, work)
            _check_mcp(venv, work, version)
            _check_eval(venv, work)
            _check_bridge(venv, work)
        except SmokeFailure as exc:
            print(f"FAIL {exc}", file=sys.stderr)
            return 1
    print("smoke install passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
