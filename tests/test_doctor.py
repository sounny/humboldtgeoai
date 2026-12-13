"""`geoai doctor` reports the environment honestly and never leaks secrets."""

import json
import subprocess
import sys

import pytest

from humboldt_geoai import doctor
from humboldt_geoai.geoai_cli import main


@pytest.fixture(autouse=True)
def _no_dotenv(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for name in ("GEOAI_PROVIDER", "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL", "HUMBOLDT_MODEL"):
        monkeypatch.delenv(name, raising=False)
    yield


def _by_name(report):
    return {c["name"]: c for c in report["checks"]}


def test_offline_report_without_mcp_has_the_expected_groups():
    report = doctor.run_doctor(offline=True, skip_mcp=True)
    groups = {c["group"] for c in report["checks"]}
    assert {"environment", "core dependencies", "optional dependencies", "tools", "llm", "network", "mcp"} <= groups
    checks = _by_name(report)
    assert checks["python"]["status"] == "ok"
    assert checks["registry"]["detail"].startswith("138 tools")
    assert checks["reachability"]["status"] == "skip"
    assert checks["stdio self-test"]["status"] == "skip"
    assert report["ok"] is True
    assert sum(report["summary"].values()) == len(report["checks"])


def test_real_mcp_round_trip_passes():
    (check,) = doctor.check_mcp_round_trip()
    assert check.status == "ok", check.detail
    assert "tools/call passed" in check.detail


def test_mcp_failure_is_a_failure(monkeypatch):
    def broken(*_args, **_kwargs):
        return subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="boom")

    monkeypatch.setattr(doctor.subprocess, "run", broken)
    (check,) = doctor.check_mcp_round_trip()
    assert check.status == "fail"
    assert "boom" in check.detail


def test_network_probe_failures_are_warnings_not_failures():
    checks = doctor.check_network(1.0, probe=lambda url, timeout: (False, "timed out"))
    assert {c.status for c in checks} == {"warn"}
    assert len(checks) == len(doctor.NETWORK_PROBES)

    ok_checks = doctor.check_network(1.0, probe=lambda url, timeout: (True, "HTTP 200"))
    assert {c.status for c in ok_checks} == {"ok"}


def test_probe_reports_http_errors_and_connection_errors(monkeypatch):
    import urllib.error

    def raise_http(*_a, **_k):
        raise urllib.error.HTTPError("https://x", 503, "unavailable", {}, None)

    monkeypatch.setattr(doctor.urllib.request, "urlopen", raise_http)
    assert doctor._probe_url("https://x", 1.0) == (False, "HTTP 503")

    def raise_url(*_a, **_k):
        raise urllib.error.URLError("name resolution failed")

    monkeypatch.setattr(doctor.urllib.request, "urlopen", raise_url)
    ok, detail = doctor._probe_url("https://x", 1.0)
    assert ok is False
    assert "name resolution failed" in detail


def test_missing_core_dependency_fails_and_missing_optional_is_skipped(monkeypatch):
    real_import = doctor.importlib.import_module

    def fake_import(name, *args, **kwargs):
        if name in {"shapely", "rasterio"}:
            raise ImportError(f"No module named {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(doctor.importlib, "import_module", fake_import)
    checks = {c.name: c for c in doctor.check_dependencies()}
    assert checks["shapely"].status == "fail"
    assert checks["rasterio"].status == "skip"
    assert "humboldt-geoai[raster]" in checks["rasterio"].detail
    assert checks["numpy"].status == "ok"


def test_old_python_is_a_failure(monkeypatch):
    monkeypatch.setattr(doctor, "MIN_PYTHON", (99, 0))
    status = {c.name: c.status for c in doctor.check_python()}
    assert status["python"] == "fail"


def test_llm_check_never_prints_the_api_key(monkeypatch):
    monkeypatch.setenv("GEOAI_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-super-secret-value")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://user:hunter2@example.test/v1")
    (check,) = doctor.check_llm_config()
    blob = json.dumps(check.__dict__)
    assert "sk-super-secret-value" not in blob
    assert "hunter2" not in blob
    assert "api_key=set" in check.detail
    assert check.status == "ok"


def test_llm_check_warns_when_a_hosted_provider_has_no_key(monkeypatch):
    monkeypatch.setenv("GEOAI_PROVIDER", "openai")
    (check,) = doctor.check_llm_config()
    assert check.status == "warn"
    assert "api_key=not set" in check.detail


def test_cli_doctor_text_and_exit_code(capsys):
    assert main(["doctor", "--offline", "--skip-mcp"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("geoai doctor (")
    assert "Summary:" in out
    assert "[ok]" in out


def test_cli_doctor_json_and_failure_exit_code(monkeypatch, capsys):
    assert main(["doctor", "--offline", "--skip-mcp", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    monkeypatch.setattr(
        doctor,
        "check_registry",
        lambda: [doctor.Check("tools", "registry", "fail", "0 tools registered")],
    )
    assert main(["doctor", "--offline", "--skip-mcp", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_geoai_doctor_runs_as_a_subprocess():
    proc = subprocess.run(
        [sys.executable, "-m", "humboldt_geoai.geoai_cli", "doctor", "--offline"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "stdio self-test" in proc.stdout
    assert "[FAIL]" not in proc.stdout
