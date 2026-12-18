"""install_requirements must confine the file path and refuse pip option or URL injection."""

from __future__ import annotations

import pytest

from humboldt_geoai import install_requirements as ir


def _write(path, text):
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_valid_pep508_lines_are_kept(tmp_path):
    f = _write(tmp_path / "requirements.txt", "requests>=2.31\nnumpy==1.26.4 # pin\npyproj[extra]>=3; python_version>'3.8'\n")
    valid, rejected = ir.parse_requirements(f, base_dir=tmp_path)
    assert valid == ["requests>=2.31", "numpy==1.26.4", "pyproj[extra]>=3; python_version>'3.8'"]
    assert rejected == []


@pytest.mark.parametrize(
    "line",
    [
        "-r other.txt",
        "--index-url http://evil.example/simple",
        "--extra-index-url=http://evil.example",
        "-e .",
        "https://evil.example/pkg.tar.gz",
        "git+https://evil.example/repo.git#egg=pkg",
        "pkg @ https://evil.example/pkg.whl",
        "./local/path",
        "/abs/path/pkg.whl",
        "pkg --install-option=--prefix=/tmp",
        "requests; rm -rf /",
    ],
)
def test_injection_lines_are_rejected(tmp_path, line):
    f = _write(tmp_path / "requirements.txt", f"requests\n{line}\n")
    valid, rejected = ir.parse_requirements(f, base_dir=tmp_path)
    assert valid == ["requests"]
    assert [r[0] for r in rejected] == [line.split("#")[0].strip()]


def test_read_requirements_drops_rejected_lines(tmp_path):
    f = _write(tmp_path / "requirements.txt", "requests\n--index-url http://evil.example\n")
    assert ir.read_requirements(f) == ["requests"]


def test_path_traversal_outside_base_is_refused(tmp_path):
    outside = _write(tmp_path / "outside.txt", "requests\n")
    base = tmp_path / "project"
    base.mkdir()
    with pytest.raises(ir.UnsafeRequirementsPath):
        ir.parse_requirements(outside, base_dir=base)
    with pytest.raises(ir.UnsafeRequirementsPath):
        ir.parse_requirements("../outside.txt", base_dir=base)


def test_symlink_escape_is_refused(tmp_path):
    outside = _write(tmp_path / "outside.txt", "requests\n")
    base = tmp_path / "project"
    base.mkdir()
    (base / "requirements.txt").symlink_to(outside)
    with pytest.raises(ir.UnsafeRequirementsPath):
        ir.parse_requirements("requirements.txt", base_dir=base)


def test_allow_outside_opt_in(tmp_path):
    outside = _write(tmp_path / "outside.txt", "requests\n")
    base = tmp_path / "project"
    base.mkdir()
    valid, _ = ir.parse_requirements(outside, base_dir=base, allow_outside=True)
    assert valid == ["requests"]


def test_install_package_passes_double_dash_and_runs_only_validated_lines(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(ir.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    f = _write(tmp_path / "requirements.txt", "requests\n--index-url http://evil.example\n")
    ir.install_all_requirements(f, method="normal", base_dir=tmp_path)
    flat = [part for cmd in calls for part in cmd]
    assert calls and "--" in calls[0]
    assert "--index-url" not in flat and "http://evil.example" not in flat


def test_main_exits_nonzero_when_lines_were_rejected(tmp_path, monkeypatch):
    f = _write(tmp_path / "requirements.txt", "requests\n-r evil.txt\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ir.subprocess, "run", lambda cmd, **kw: None)
    monkeypatch.setattr("sys.argv", ["install_requirements.py", f, "--method", "normal"])
    with pytest.raises(SystemExit) as exc:
        ir.main()
    assert exc.value.code == 1


def test_shell_installer_never_forwards_option_lines():
    from pathlib import Path

    script = (Path(__file__).resolve().parent.parent / "install_requirements.sh").read_text(encoding="utf-8")
    assert 'pip install -- "$line"' in script
    assert "=~ ^[[:space:]]*-" in script


def test_humboldt_dependency_check_never_passes_option_lines_to_pip(tmp_path, monkeypatch):
    from humboldt_geoai import humboldt

    (tmp_path / "requirements.txt").write_text("--index-url http://evil.example\nsome-missing-pkg>=1\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(humboldt, "is_package_installed", lambda _name: False)
    calls = []
    monkeypatch.setattr(humboldt.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    humboldt.check_and_install_dependencies()
    assert calls == [[humboldt.sys.executable, "-m", "pip", "install", "--user", "--", "some-missing-pkg>=1"]]
