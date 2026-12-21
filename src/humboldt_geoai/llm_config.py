"""Zero-dependency `.env` loader and multi-provider LLM configuration resolver."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional
from urllib.parse import urlparse


@dataclass(frozen=True)
class LLMConfig:
    """Resolved OpenAI-compatible endpoint, credentials, model, and provider name."""

    provider: str
    base_url: str
    api_key: str
    model: str


PROVIDER_PRESETS: Dict[str, Dict[str, str]] = {
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "env_key": "OPENAI_API_KEY",
        "default_model": "gpt-4o-mini",
    },
    "anthropic": {
        "base_url": "https://api.anthropic.com",
        "env_key": "ANTHROPIC_API_KEY",
        "default_model": "claude-sonnet-4-20250514",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "env_key": "GEMINI_API_KEY",
        "default_model": "gemini-2.5-flash",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "env_key": "OPENROUTER_API_KEY",
        "default_model": "meta-llama/llama-3.1-8b-instruct:free",
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "env_key": "OLLAMA_API_KEY",
        "default_api_key": "ollama",
        "default_model": "llama3.2",
    },
    "foundry": {
        "base_url": "http://localhost:5272/v1/",
        "env_key": "OPENAI_API_KEY",
        "default_api_key": "unused",
        "default_model": "Phi-4-mini-cpu-int4-rtn-block-32-acc-level-4-onnx",
    },
}


def load_dotenv(env_path: Optional[str] = None) -> int:
    """Load KEY=VALUE pairs from a `.env` file into `os.environ` without overwriting existing vars."""
    path = Path(env_path) if env_path else Path.cwd() / ".env"
    if not path.is_file():
        return 0
    loaded = 0
    try:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if not key:
                continue
            if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
                val = val[1:-1]
            if key not in os.environ:
                os.environ[key] = val
                loaded += 1
    except OSError:
        return 0
    return loaded


def resolve_llm_config(
    *,
    provider: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    load_env_file: bool = True,
) -> LLMConfig:
    """Resolve provider, base_url, api_key, and model from CLI flags, env vars, or presets."""
    if load_env_file:
        load_dotenv()

    prov = (provider or os.getenv("GEOAI_PROVIDER") or "auto").strip().lower()
    env_model = os.getenv("OPENAI_MODEL") or os.getenv("HUMBOLDT_MODEL")

    if prov != "auto" and prov in PROVIDER_PRESETS:
        preset = PROVIDER_PRESETS[prov]
        resolved_url = base_url or os.getenv("OPENAI_BASE_URL") or preset["base_url"]
        resolved_key = (
            api_key
            or os.getenv(preset["env_key"])
            or os.getenv("OPENAI_API_KEY")
            or preset.get("default_api_key", "unused")
        )
        resolved_model = model or env_model or preset["default_model"]
        return LLMConfig(
            provider=prov,
            base_url=resolved_url,
            api_key=resolved_key,
            model=resolved_model,
        )

    # Auto-detection order: explicit base_url -> OPENAI_BASE_URL -> OpenAI -> Gemini -> OpenRouter -> Ollama
    env_base_url = os.getenv("OPENAI_BASE_URL", "").strip()
    env_openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    env_gemini_key = os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("GOOGLE_API_KEY", "").strip()
    env_openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()

    if base_url or env_base_url:
        custom_url = base_url or env_base_url
        foundry = PROVIDER_PRESETS["foundry"]
        is_foundry = custom_url.rstrip("/") == foundry["base_url"].rstrip("/")
        return LLMConfig(
            provider="custom",
            base_url=custom_url,
            api_key=api_key or env_openai_key or "unused",
            model=model or env_model or (foundry["default_model"] if is_foundry else "gpt-4o-mini"),
        )

    if api_key or (env_openai_key and env_openai_key.lower() != "unused"):
        return LLMConfig(
            provider="openai",
            base_url=PROVIDER_PRESETS["openai"]["base_url"],
            api_key=api_key or env_openai_key,
            model=model or env_model or PROVIDER_PRESETS["openai"]["default_model"],
        )

    if env_gemini_key:
        return LLMConfig(
            provider="gemini",
            base_url=PROVIDER_PRESETS["gemini"]["base_url"],
            api_key=env_gemini_key,
            model=model or env_model or PROVIDER_PRESETS["gemini"]["default_model"],
        )

    if env_openrouter_key:
        return LLMConfig(
            provider="openrouter",
            base_url=PROVIDER_PRESETS["openrouter"]["base_url"],
            api_key=env_openrouter_key,
            model=model or env_model or PROVIDER_PRESETS["openrouter"]["default_model"],
        )

    return LLMConfig(
        provider="ollama",
        base_url=PROVIDER_PRESETS["ollama"]["base_url"],
        api_key=PROVIDER_PRESETS["ollama"]["default_api_key"],
        model=model or env_model or PROVIDER_PRESETS["ollama"]["default_model"],
    )


def resolve_model(model: Optional[str] = None) -> str:
    """Resolve the model name from an explicit value, env vars, or the local (foundry) default."""
    if model:
        return model
    load_dotenv()
    return (
        os.getenv("OPENAI_MODEL")
        or os.getenv("HUMBOLDT_MODEL")
        or PROVIDER_PRESETS["foundry"]["default_model"]
    )


def resolve_base_url(base_url: Optional[str] = None) -> str:
    """Resolve the OpenAI-compatible base URL from an explicit value, env vars, or the local default."""
    if base_url:
        return base_url
    load_dotenv()
    return os.getenv("OPENAI_BASE_URL") or PROVIDER_PRESETS["foundry"]["base_url"]


def resolve_api_key(api_key: Optional[str] = None) -> str:
    """Resolve the API key from an explicit value, env vars, or the local default."""
    if api_key:
        return api_key
    load_dotenv()
    return os.getenv("OPENAI_API_KEY") or PROVIDER_PRESETS["foundry"].get(
        "default_api_key", "unused"
    )


def explicit_or_none(value: Optional[str], default: str) -> Optional[str]:
    """Return None when an argparse value is just the advertised default, so provider autodetection still applies."""
    return None if value is None or value == default else value


_KEY_REQUIRED_PROVIDERS = ("openai", "gemini", "openrouter")
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}
_PLACEHOLDER_KEYS = {"", "unused"}


def missing_api_key_message(cfg: LLMConfig) -> Optional[str]:
    """Return a how-to-fix message when ``cfg`` needs an API key but has none, else None.

    Hosted providers (openai, gemini, openrouter) and custom remote endpoints need a real key;
    local providers (ollama, foundry) and custom loopback endpoints do not.
    """
    if (cfg.api_key or "").strip().lower() not in _PLACEHOLDER_KEYS:
        return None
    if cfg.provider in _KEY_REQUIRED_PROVIDERS:
        env_name = PROVIDER_PRESETS[cfg.provider]["env_key"]
    elif cfg.provider == "custom":
        host = (urlparse(cfg.base_url).hostname or "").lower()
        if host in _LOCAL_HOSTS:
            return None
        env_name = "OPENAI_API_KEY"
    else:
        return None
    return (
        f"No API key for provider '{cfg.provider}' ({cfg.base_url}).\n"
        "Set one in any of these ways:\n"
        f"  1. Environment variable:  export {env_name}=<your key>\n"
        f"  2. .env file:             copy .env.example to .env and set {env_name}=<your key>\n"
        "  3. Command-line flag:     --api-key <your key>\n"
        "No key? Run a local model instead: --provider ollama (or --provider foundry)."
    )
