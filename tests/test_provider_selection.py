import os
import pytest
from unittest.mock import patch
import importlib

def test_provider_configured():
    """Test when primary provider (OPENAI_MODEL) is configured."""
    env_vars = {
        "OPENAI_MODEL": "gpt-4o",
        "HUMBOLDT_MODEL": "llama-3",
        "PATH": os.environ.get("PATH", "")
    }
    with patch.dict(os.environ, env_vars, clear=True):
        from humboldt_geoai import humboldt
        importlib.reload(humboldt)
        parser = humboldt.build_parser()
        args = parser.parse_args([])
        assert args.model == "gpt-4o"

def test_provider_fallback():
    """Test fallback to HUMBOLDT_MODEL when OPENAI_MODEL is unavailable."""
    env_vars = {
        "HUMBOLDT_MODEL": "llama-3",
        "PATH": os.environ.get("PATH", "")
    }
    with patch.dict(os.environ, env_vars, clear=True):
        from humboldt_geoai import humboldt
        importlib.reload(humboldt)
        parser = humboldt.build_parser()
        args = parser.parse_args([])
        assert args.model == "llama-3"

def test_provider_unavailable_defaults():
    """Test default fallback when no providers are configured."""
    env_vars = {
        "PATH": os.environ.get("PATH", "")
    }
    with patch.dict(os.environ, env_vars, clear=True):
        from humboldt_geoai import humboldt
        importlib.reload(humboldt)
        parser = humboldt.build_parser()
        args = parser.parse_args([])
        assert args.model == "Phi-4-mini-cpu-int4-rtn-block-32-acc-level-4-onnx"

def test_webchat_provider_configured():
    env_vars = {
        "OPENAI_MODEL": "gpt-4o",
        "HUMBOLDT_MODEL": "llama-3",
        "PATH": os.environ.get("PATH", "")
    }
    with patch.dict(os.environ, env_vars, clear=True):
        from humboldt_geoai import webchat
        importlib.reload(webchat)
        assert webchat.MODEL_NAME == "gpt-4o"

def test_webchat_provider_fallback():
    env_vars = {
        "HUMBOLDT_MODEL": "llama-3",
        "PATH": os.environ.get("PATH", "")
    }
    with patch.dict(os.environ, env_vars, clear=True):
        from humboldt_geoai import webchat
        importlib.reload(webchat)
        assert webchat.MODEL_NAME == "llama-3"

def test_webchat_provider_unavailable_defaults():
    env_vars = {
        "PATH": os.environ.get("PATH", ""),
        "OPENAI_BASE_URL": "http://localhost:5272/v1/",
    }
    with patch.dict(os.environ, env_vars, clear=True):
        from humboldt_geoai import webchat
        importlib.reload(webchat)
        assert webchat.MODEL_NAME == "Phi-4-mini-cpu-int4-rtn-block-32-acc-level-4-onnx"

def test_geoai_cli_provider_configured():
    env_vars = {
        "OPENAI_MODEL": "gpt-4o",
        "HUMBOLDT_MODEL": "llama-3",
        "PATH": os.environ.get("PATH", "")
    }
    with patch.dict(os.environ, env_vars, clear=True):
        from humboldt_geoai import geoai_cli
        importlib.reload(geoai_cli)
        parser = geoai_cli._build_parser()
        args = parser.parse_args(["chat"])
        assert args.model == "gpt-4o"

def test_geoai_cli_provider_fallback():
    env_vars = {
        "HUMBOLDT_MODEL": "llama-3",
        "PATH": os.environ.get("PATH", "")
    }
    with patch.dict(os.environ, env_vars, clear=True):
        from humboldt_geoai import geoai_cli
        importlib.reload(geoai_cli)
        parser = geoai_cli._build_parser()
        args = parser.parse_args(["chat"])
        assert args.model == "llama-3"

def test_geoai_cli_provider_unavailable_defaults():
    env_vars = {
        "PATH": os.environ.get("PATH", "")
    }
    with patch.dict(os.environ, env_vars, clear=True):
        from humboldt_geoai import geoai_cli
        importlib.reload(geoai_cli)
        parser = geoai_cli._build_parser()
        args = parser.parse_args(["chat"])
        assert args.model == "Phi-4-mini-cpu-int4-rtn-block-32-acc-level-4-onnx"


def test_geoai_cli_chat_defaults_keep_provider_autodetect(tmp_path, monkeypatch):
    """Advertised foundry defaults must not force provider 'custom' or override a provider preset model."""
    from humboldt_geoai import geoai_cli
    from humboldt_geoai.llm_config import PROVIDER_PRESETS, explicit_or_none, resolve_base_url, resolve_model

    monkeypatch.chdir(tmp_path)
    env_vars = {"GEMINI_API_KEY": "gem-key", "PATH": os.environ.get("PATH", "")}
    with patch.dict(os.environ, env_vars, clear=True):
        args = geoai_cli._build_parser().parse_args(["chat"])
        cfg = geoai_cli.resolve_llm_config(
            provider=args.provider,
            base_url=explicit_or_none(args.base_url, resolve_base_url()),
            api_key=explicit_or_none(args.api_key, geoai_cli.resolve_api_key()),
            model=explicit_or_none(args.model, resolve_model()),
        )
    assert cfg.provider == "gemini"
    assert cfg.model == PROVIDER_PRESETS["gemini"]["default_model"]


def test_foundry_base_url_uses_foundry_default_model(tmp_path, monkeypatch):
    from humboldt_geoai.llm_config import PROVIDER_PRESETS, resolve_llm_config

    monkeypatch.chdir(tmp_path)
    with patch.dict(os.environ, {"OPENAI_BASE_URL": PROVIDER_PRESETS["foundry"]["base_url"]}, clear=True):
        assert resolve_llm_config().model == PROVIDER_PRESETS["foundry"]["default_model"]


def test_webchat_invalid_tool_arguments_reported_as_error():
    from humboldt_geoai import webchat

    output = webchat._invoke_tool_call("geocode_locations", "{not json")
    assert output.startswith("Error running geocode_locations")
