"""CLI behavior: unknown subcommands, stdin dash, run-tool validation, negative DMS, chat fail-fast."""

from __future__ import annotations

import io
import json
import sys

import pytest

from humboldt_geoai import geoai_cli


class _Stdin(io.StringIO):
    def __init__(self, text: str = "", *, tty: bool = False) -> None:
        super().__init__(text)
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


@pytest.fixture
def stdin(monkeypatch):
    def install(text: str = "", *, tty: bool = False) -> None:
        monkeypatch.setattr(sys, "stdin", _Stdin(text, tty=tty))

    install("", tty=True)
    return install


# ---------------------------------------------------------------- unknown subcommand


def test_unknown_subcommand_exits_2_with_did_you_mean(capsys):
    with pytest.raises(SystemExit) as exc:
        geoai_cli.main(["list-tool"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "Did you mean 'list-tools'?" in err


def test_unknown_subcommand_without_close_match_still_exits_2(capsys):
    with pytest.raises(SystemExit) as exc:
        geoai_cli.main(["frobnicate"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "invalid choice" in err and "Did you mean" not in err


# ---------------------------------------------------------------- stdin dash


def test_dash_reads_value_from_stdin(stdin, capsys):
    stdin("48.8566, 2.3522\n")
    assert geoai_cli.main(["dms", "-"]) == 0
    assert "48°51'23.76\" N" in capsys.readouterr().out


def test_dash_for_payload_and_args_json_reads_stdin(stdin, capsys):
    stdin("10, 20")
    assert geoai_cli.main(["run-tool", "convert_dd_to_dms", "--payload", "-"]) == 0
    assert "10°00'00.00\" N" in capsys.readouterr().out

    stdin(json.dumps({"coordinates": "10, 20"}))
    assert geoai_cli.main(["run-tool", "convert_dd_to_dms", "--args-json", "-"]) == 0
    assert "20°00'00.00\" E" in capsys.readouterr().out


def test_dash_for_args_file_reads_json_from_stdin(stdin, capsys):
    stdin(json.dumps({"coordinates": "10, 20"}))
    assert geoai_cli.main(["run-tool", "convert_dd_to_dms", "--args-file", "-"]) == 0
    assert "10°00'00.00\" N" in capsys.readouterr().out


def test_literal_value_is_not_read_from_stdin(stdin, capsys):
    stdin("99, 99")
    assert geoai_cli.main(["dms", "10, 20"]) == 0
    out = capsys.readouterr().out
    assert "10°00'00.00\" N" in out and "99" not in out


# ---------------------------------------------------------------- run-tool validation


def test_run_tool_unknown_parameter_exits_2_with_schema_and_hint(stdin, capsys):
    rc = geoai_cli.main(["run-tool", "calculate_distance", "--arg", "bogus=1"])
    assert rc == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "bogus" in captured.err
    assert '"coordinates"' in captured.err
    assert "Hint:" in captured.err


def test_run_tool_unknown_parameter_with_valid_ones_exits_2(stdin, capsys):
    rc = geoai_cli.main(
        ["run-tool", "calculate_distance", "--arg", "coordinates=48.85,2.35,51.5,-0.12", "--arg", "bogus=1"]
    )
    assert rc == 2
    assert "bogus" in capsys.readouterr().err


def test_run_tool_missing_required_parameter_exits_2_with_schema(stdin, capsys):
    rc = geoai_cli.main(["run-tool", "calculate_distance"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "coordinates" in err and "required" in err.lower()
    assert "Hint:" in err


def test_run_tool_wrong_type_exits_2(stdin, capsys):
    rc = geoai_cli.main([
            "run-tool",
            "buffer_geometry",
            "--arg",
            'geojson={"type":"Point","coordinates":[2.35,48.85]}',
            "--arg",
            "distance_meters=abc",
        ])
    assert rc == 2
    assert "distance_meters" in capsys.readouterr().err


def test_run_tool_valid_call_still_runs(stdin, capsys):
    rc = geoai_cli.main(["run-tool", "calculate_distance", "--arg", "coordinates=48.85,2.35,51.5,-0.12"])
    assert rc == 0
    assert "343.13" in capsys.readouterr().out


def test_run_tool_repairs_aliases_and_numeric_strings(stdin, capsys):
    rc = geoai_cli.main(
        [
            "run-tool",
            "buffer_geometry",
            "--arg",
            'geojson={"type":"Point","coordinates":[2.35,48.85]}',
            "--arg",
            "distance_meters=\"500\"",
        ]
    )
    assert rc == 0
    assert "FeatureCollection" in capsys.readouterr().out


def test_run_tool_unknown_tool_still_exits_2(stdin, capsys):
    assert geoai_cli.main(["run-tool", "no_such_tool"]) == 2
    assert "Unknown tool: no_such_tool" in capsys.readouterr().err


# ---------------------------------------------------------------- negative coordinates


@pytest.mark.parametrize(
    "argv",
    [
        ["dms", "--", "-33.9,151.2"],
        ["dms", "-33.9,151.2"],
        ["dms", "--coords", "-33.9,151.2"],
        ["dms", "--coords=-33.9,151.2"],
        ["dms", "-33.9, 151.2; -10,-20"],
    ],
)
def test_dms_accepts_negative_coordinates(argv, stdin, capsys):
    assert geoai_cli.main(argv) == 0
    out = capsys.readouterr().out
    assert "33°54'00.00\" S" in out and "151°12'00.00\" E" in out


def test_negative_coordinates_work_for_other_pair_commands(stdin, capsys):
    assert geoai_cli.main(["distance", "-33.9,151.2,-37.8,144.9"]) == 0
    assert "714.17" in capsys.readouterr().out


# ---------------------------------------------------------------- chat fail-fast


KEY_VARS = (
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENROUTER_API_KEY",
    "OLLAMA_API_KEY",
    "GEOAI_PROVIDER",
)


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    for name in KEY_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.mark.parametrize("provider", ["openai", "gemini", "openrouter"])
def test_chat_without_key_fails_fast_with_three_ways(provider, clean_env, stdin, capsys, monkeypatch):
    def forbid_input(_prompt=""):
        raise AssertionError("chat must fail before prompting")

    monkeypatch.setattr("builtins.input", forbid_input)
    assert geoai_cli.main(["chat", "--provider", provider]) == 2
    err = capsys.readouterr().err
    assert "No API key" in err
    assert "export " in err
    assert ".env" in err
    assert "--api-key" in err


def test_chat_remote_custom_base_url_without_key_fails_fast(clean_env, stdin, capsys):
    assert geoai_cli.main(["chat", "--base-url", "https://llm.example.com/v1"]) == 2
    assert "No API key" in capsys.readouterr().err


@pytest.mark.parametrize(
    "extra",
    [
        ["--provider", "ollama"],
        ["--provider", "foundry"],
        ["--base-url", "http://localhost:1234/v1"],
        ["--provider", "openai", "--api-key", "sk-test"],
    ],
)
def test_chat_with_local_provider_or_key_starts(extra, clean_env, stdin, capsys, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _prompt="": (_ for _ in ()).throw(EOFError()))
    assert geoai_cli.main(["chat", *extra]) == 0
    assert "Goodbye" in capsys.readouterr().out


def test_humboldt_repl_without_key_fails_fast(clean_env, monkeypatch, capsys):
    from humboldt_geoai import humboldt

    monkeypatch.setattr(sys, "argv", ["humboldt", "--provider", "openai"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": (_ for _ in ()).throw(AssertionError("prompted")))
    with pytest.raises(SystemExit) as exc:
        humboldt.main()
    assert exc.value.code == 2
    assert "No API key" in capsys.readouterr().err
