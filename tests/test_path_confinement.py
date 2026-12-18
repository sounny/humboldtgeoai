"""safe_output_path and export_layer must keep writes inside the workspace unless explicitly opened up."""

from __future__ import annotations

import json
import os

import pytest

from humboldt_geoai.layer_store import LayerStore, set_default_store
from humboldt_geoai import tool_common
from humboldt_geoai.tool_common import ALLOW_PATHS_ENV, PathConfinementError, paths_unrestricted, safe_output_path
from humboldt_geoai.tool_registry import create_registry

POINT_LAYER = {
    "type": "FeatureCollection",
    "features": [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [7.75, 48.58]}, "properties": {}}],
}


def test_relative_path_resolves_inside_base(tmp_path):
    target = safe_output_path("out/map.geojson", tmp_path)
    assert target == (tmp_path / "out" / "map.geojson").resolve()


def test_absolute_path_inside_base_is_accepted(tmp_path):
    inside = tmp_path / "a.geojson"
    assert safe_output_path(str(inside), tmp_path) == inside.resolve()


@pytest.mark.parametrize("bad", ["../escape.geojson", "sub/../../escape.geojson", "/etc/humboldt-test.geojson"])
def test_escapes_are_rejected(tmp_path, bad):
    with pytest.raises(PathConfinementError):
        safe_output_path(bad, tmp_path)


def test_symlink_escape_is_rejected(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    base = tmp_path / "ws"
    base.mkdir()
    (base / "link").symlink_to(outside, target_is_directory=True)
    with pytest.raises(PathConfinementError):
        safe_output_path("link/evil.geojson", base)


def test_empty_and_nul_paths_are_rejected(tmp_path):
    for bad in ("", "   ", "a\x00b.geojson"):
        with pytest.raises(PathConfinementError):
            safe_output_path(bad, tmp_path)


def test_allow_any_and_env_opt_out(tmp_path, monkeypatch):
    base = tmp_path / "ws"
    base.mkdir()
    outside = tmp_path / "elsewhere.geojson"
    assert safe_output_path(str(outside), base, allow_any=True) == outside.resolve()
    monkeypatch.setenv(ALLOW_PATHS_ENV, "1")
    assert safe_output_path(str(outside), base) == outside.resolve()


def _registry_with_workspace(tmp_path):
    store = LayerStore(workspace_dir=str(tmp_path / "ws"))
    set_default_store(store)
    store.save_layer(POINT_LAYER, name="pts", source_tool="test")
    return create_registry(), store


def test_export_layer_writes_inside_workspace(tmp_path):
    registry, store = _registry_with_workspace(tmp_path)
    res = json.loads(registry.invoke("export_layer", {"layer": "@pts", "output_path": "exports/pts.geojson"}))
    assert "error" not in res
    assert (store.workspace_dir / "exports" / "pts.geojson").is_file()


def test_export_layer_rejects_escape_and_writes_nothing(tmp_path):
    registry, _store = _registry_with_workspace(tmp_path)
    victim = tmp_path / "victim.geojson"
    for bad in (str(victim), "../victim.geojson"):
        res = json.loads(registry.invoke("export_layer", {"layer": "@pts", "output_path": bad}))
        assert "outside the allowed directory" in res["error"]
    assert not victim.exists()


def test_export_layer_rejects_symlink_escape(tmp_path):
    registry, store = _registry_with_workspace(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (store.workspace_dir / "link").symlink_to(outside, target_is_directory=True)
    res = json.loads(registry.invoke("export_layer", {"layer": "@pts", "output_path": "link/x.geojson"}))
    assert "error" in res
    assert not list(outside.iterdir())


def test_export_layer_never_writes_dotfiles_or_unknown_suffixes(tmp_path):
    registry, store = _registry_with_workspace(tmp_path)
    for bad in ("notes.sh", "id_rsa.pub", "run.bat"):
        res = json.loads(registry.invoke("export_layer", {"layer": "@pts", "output_path": bad, "format": "geojson"}))
        assert "Refusing to write" in res["error"], bad
        assert not (store.workspace_dir / bad).exists()
    for bare in (".bashrc", "authorized_keys"):
        res = json.loads(registry.invoke("export_layer", {"layer": "@pts", "output_path": bare, "format": "geojson"}))
        assert res["output_path"].endswith(f"{bare}.geojson")
        assert not (store.workspace_dir / bare).exists()


def test_export_layer_without_workspace_is_confined_to_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    get_store = set_default_store(LayerStore())
    get_store.save_layer(POINT_LAYER, name="pts", source_tool="test")
    registry = create_registry()
    ok = json.loads(registry.invoke("export_layer", {"layer": "@pts", "output_path": "here.geojson"}))
    assert "error" not in ok and (tmp_path / "here.geojson").is_file()
    escape = json.loads(registry.invoke("export_layer", {"layer": "@pts", "output_path": "../there.geojson"}))
    assert "error" in escape
    assert not (tmp_path.parent / "there.geojson").exists()


def test_export_layer_allow_paths_env_restores_old_behaviour(tmp_path, monkeypatch):
    registry, _store = _registry_with_workspace(tmp_path)
    monkeypatch.setenv(ALLOW_PATHS_ENV, "1")
    target = tmp_path / "free" / "pts.geojson"
    res = json.loads(registry.invoke("export_layer", {"layer": "@pts", "output_path": str(target)}))
    assert "error" not in res and target.is_file()
    assert os.path.realpath(res["output_path"]) == os.path.realpath(target)


def test_cli_allow_paths_flag_sets_the_opt_out(monkeypatch, tmp_path):
    from humboldt_geoai import geoai_cli

    monkeypatch.delenv(ALLOW_PATHS_ENV, raising=False)
    monkeypatch.setitem(tool_common._PATH_POLICY, "opt_out", False)
    monkeypatch.setattr("sys.argv", ["geoai", "--allow-paths", "list-tools"])
    assert geoai_cli.main() == 0
    assert paths_unrestricted() is True


def test_cli_serve_rejects_wildcard_allow_origin(monkeypatch):
    from humboldt_geoai import geoai_cli

    monkeypatch.setattr("sys.argv", ["geoai", "serve", "--port", "0", "--allow-origin", "*"])
    with pytest.raises(SystemExit) as exc:
        geoai_cli.main()
    assert exc.value.code == 2
