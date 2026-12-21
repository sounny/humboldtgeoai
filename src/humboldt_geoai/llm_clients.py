"""Native multi-provider LLM clients (Anthropic, Gemini, Ollama) plus token/cost telemetry."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional, Tuple

import requests

__all__ = [
    "AnthropicClient",
    "GeminiNativeClient",
    "OllamaNativeClient",
    "create_llm_client",
    "extract_token_usage",
    "estimate_cost_usd",
]

_TIMEOUT_SEC = 60
_RETRY_LIMIT = 3
_RETRY_BASE_SEC = 0.75
_COOLDOWN_STATUSES = {429, 500, 502, 503, 504}
_HTTP_CLIENT_ERROR = 400
_ANTHROPIC_VERSION = "2023-06-01"
_TOKENS_PER_MILLION = 1_000_000.0

# Transparent USD per 1M tokens (input_rate, output_rate) for known published models.
_MODEL_PRICING_USD_PER_1M: Dict[str, Tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "claude-sonnet-4": (3.00, 15.00),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-5-haiku": (0.80, 4.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
}


def extract_token_usage(data: Any) -> Dict[str, int]:
    """Extract normalized prompt, completion, and total token counts from a provider response."""
    if not isinstance(data, dict):
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    usage = data.get("usage")
    if isinstance(usage, dict):
        prompt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        comp = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        total = int(usage.get("total_tokens") or (prompt + comp))
        return {"prompt_tokens": prompt, "completion_tokens": comp, "total_tokens": total}
    meta = data.get("usageMetadata")
    if isinstance(meta, dict):
        prompt = int(meta.get("promptTokenCount") or 0)
        comp = int(meta.get("candidatesTokenCount") or 0)
        total = int(meta.get("totalTokenCount") or (prompt + comp))
        return {"prompt_tokens": prompt, "completion_tokens": comp, "total_tokens": total}
    if "prompt_eval_count" in data or "eval_count" in data:
        prompt = int(data.get("prompt_eval_count") or 0)
        comp = int(data.get("eval_count") or 0)
        return {"prompt_tokens": prompt, "completion_tokens": comp, "total_tokens": prompt + comp}
    return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def estimate_cost_usd(
    model: str, prompt_tokens: int, completion_tokens: int
) -> Optional[float]:
    """Estimate USD cost for known models; return 0.0 for local models and None if unknown."""
    m = str(model or "").strip().lower()
    if any(local in m for local in ("ollama", "llama3", "phi-", "qwen", "mistral", "gemma")):
        if not any(cloud in m for cloud in ("openrouter", "api")):
            return 0.0
    for prefix, (in_rate, out_rate) in _MODEL_PRICING_USD_PER_1M.items():
        if m.startswith(prefix) or f"/{prefix}" in m:
            cost = (
                (max(0, prompt_tokens) * in_rate) + (max(0, completion_tokens) * out_rate)
            ) / _TOKENS_PER_MILLION
            return round(cost, 6)
    return None


def _post_with_retry(
    url: str, *, headers: Dict[str, str], payload: Dict[str, Any], timeout: int
) -> Dict[str, Any]:
    last_exc: Optional[Exception] = None
    for attempt in range(_RETRY_LIMIT):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if resp.status_code in _COOLDOWN_STATUSES and attempt + 1 < _RETRY_LIMIT:
                time.sleep(_RETRY_BASE_SEC * (2**attempt))
                continue
            if resp.status_code >= _HTTP_CLIENT_ERROR:
                raise RuntimeError(f"LLM HTTP {resp.status_code}: {resp.text[:300]}")
            return resp.json()
        except requests.RequestException as exc:
            last_exc = exc
            if attempt + 1 < _RETRY_LIMIT:
                time.sleep(_RETRY_BASE_SEC * (2**attempt))
                continue
    raise RuntimeError(f"LLM request failed after {_RETRY_LIMIT} attempts: {last_exc}")


def _safe_parse_json_obj(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            loaded = json.loads(raw)
            if isinstance(loaded, dict):
                return loaded
        except json.JSONDecodeError:
            return {}
    return {}


class AnthropicClient:
    """Native Anthropic Messages API client returning canonical OpenAI-shaped responses."""

    def __init__(
        self, base_url: str = "https://api.anthropic.com", api_key: str = "", timeout: int = _TIMEOUT_SEC
    ) -> None:
        cleaned = base_url.rstrip("/")
        if cleaned.endswith("/v1"):
            cleaned = cleaned[:-3]
        self.base_url = cleaned
        self.api_key = api_key
        self.timeout = timeout

    def _convert_messages(self, messages: List[Dict[str, Any]]) -> Tuple[str, List[Dict[str, Any]]]:
        system_parts: List[str] = []
        out: List[Dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role")
            if role == "system":
                system_parts.append(str(msg.get("content") or ""))
            elif role == "assistant":
                blocks: List[Dict[str, Any]] = []
                if msg.get("content"):
                    blocks.append({"type": "text", "text": str(msg["content"])})
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": str(tc.get("id") or "call_0"),
                            "name": str(fn.get("name") or ""),
                            "input": _safe_parse_json_obj(fn.get("arguments")),
                        }
                    )
                if blocks:
                    out.append({"role": "assistant", "content": blocks})
            elif role == "tool":
                out.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": str(msg.get("tool_call_id") or "call_0"),
                                "content": str(msg.get("content") or ""),
                            }
                        ],
                    }
                )
            else:
                out.append({"role": "user", "content": str(msg.get("content") or "")})
        return "\n".join(system_parts), out

    def create_completion(
        self, *, model: str, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """POST /v1/messages and normalize tool_use blocks and usage."""
        system_text, conv = self._convert_messages(messages)
        anthropic_tools = [
            {
                "name": t["function"]["name"],
                "description": t["function"].get("description", ""),
                "input_schema": t["function"].get("parameters", {"type": "object", "properties": {}}),
            }
            for t in tools
            if isinstance(t, dict) and "function" in t
        ]
        payload: Dict[str, Any] = {
            "model": model,
            "max_tokens": 4096,
            "messages": conv,
        }
        if system_text:
            payload["system"] = system_text
        if anthropic_tools:
            payload["tools"] = anthropic_tools

        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": _ANTHROPIC_VERSION,
        }
        raw = _post_with_retry(f"{self.base_url}/v1/messages", headers=headers, payload=payload, timeout=self.timeout)
        texts: List[str] = []
        tool_calls: List[Dict[str, Any]] = []
        for blk in raw.get("content") or []:
            if blk.get("type") == "text":
                texts.append(str(blk.get("text") or ""))
            elif blk.get("type") == "tool_use":
                tool_calls.append(
                    {
                        "id": str(blk.get("id") or f"call_{len(tool_calls)}"),
                        "type": "function",
                        "function": {
                            "name": str(blk.get("name") or ""),
                            "arguments": json.dumps(blk.get("input") or {}, ensure_ascii=False),
                        },
                    }
                )
        msg_obj: Dict[str, Any] = {"role": "assistant", "content": "\n".join(texts)}
        if tool_calls:
            msg_obj["tool_calls"] = tool_calls
        return {"choices": [{"message": msg_obj}], "usage": extract_token_usage(raw)}


class GeminiNativeClient:
    """Native Google Gemini generateContent client returning canonical OpenAI-shaped responses."""

    def __init__(
        self,
        base_url: str = "https://generativelanguage.googleapis.com",
        api_key: str = "",
        timeout: int = _TIMEOUT_SEC,
    ) -> None:
        cleaned = base_url.rstrip("/")
        for suffix in ("/v1beta/openai", "/v1beta"):
            if cleaned.endswith(suffix):
                cleaned = cleaned[: -len(suffix)]
        self.base_url = cleaned
        self.api_key = api_key
        self.timeout = timeout

    def _convert_messages(self, messages: List[Dict[str, Any]]) -> Tuple[str, List[Dict[str, Any]]]:
        system_parts: List[str] = []
        contents: List[Dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role")
            if role == "system":
                system_parts.append(str(msg.get("content") or ""))
            elif role == "assistant":
                parts: List[Dict[str, Any]] = []
                if msg.get("content"):
                    parts.append({"text": str(msg["content"])})
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    parts.append(
                        {
                            "functionCall": {
                                "name": str(fn.get("name") or ""),
                                "args": _safe_parse_json_obj(fn.get("arguments")),
                            }
                        }
                    )
                if parts:
                    contents.append({"role": "model", "parts": parts})
            elif role == "tool":
                contents.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": str(msg.get("name") or "tool"),
                                    "response": {"content": str(msg.get("content") or "")},
                                }
                            }
                        ],
                    }
                )
            else:
                contents.append({"role": "user", "parts": [{"text": str(msg.get("content") or "")}]})
        return "\n".join(system_parts), contents

    def create_completion(
        self, *, model: str, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """POST /v1beta/models/{model}:generateContent and normalize functionCall parts and usageMetadata."""
        system_text, contents = self._convert_messages(messages)
        decls = [
            {
                "name": t["function"]["name"],
                "description": t["function"].get("description", ""),
                "parameters": t["function"].get("parameters", {"type": "object", "properties": {}}),
            }
            for t in tools
            if isinstance(t, dict) and "function" in t
        ]
        payload: Dict[str, Any] = {"contents": contents}
        if system_text:
            payload["systemInstruction"] = {"parts": [{"text": system_text}]}
        if decls:
            payload["tools"] = [{"functionDeclarations": decls}]

        url = f"{self.base_url}/v1beta/models/{model}:generateContent"
        headers = {"Content-Type": "application/json", "x-goog-api-key": self.api_key}
        raw = _post_with_retry(url, headers=headers, payload=payload, timeout=self.timeout)
        candidates = raw.get("candidates") or []
        parts = (candidates[0].get("content") or {}).get("parts") or [] if candidates else []
        texts: List[str] = []
        tool_calls: List[Dict[str, Any]] = []
        for part in parts:
            if "text" in part:
                texts.append(str(part["text"]))
            elif isinstance(part.get("functionCall"), dict):
                fc = part["functionCall"]
                tool_calls.append(
                    {
                        "id": f"call_{len(tool_calls)}",
                        "type": "function",
                        "function": {
                            "name": str(fc.get("name") or ""),
                            "arguments": json.dumps(fc.get("args") or {}, ensure_ascii=False),
                        },
                    }
                )
        msg_obj: Dict[str, Any] = {"role": "assistant", "content": "\n".join(texts)}
        if tool_calls:
            msg_obj["tool_calls"] = tool_calls
        return {"choices": [{"message": msg_obj}], "usage": extract_token_usage(raw)}


class OllamaNativeClient:
    """Native Ollama /api/chat client returning canonical OpenAI-shaped responses."""

    def __init__(
        self, base_url: str = "http://localhost:11434", api_key: str = "", timeout: int = _TIMEOUT_SEC
    ) -> None:
        cleaned = base_url.rstrip("/")
        if cleaned.endswith("/v1"):
            cleaned = cleaned[:-3]
        self.base_url = cleaned
        self.api_key = api_key
        self.timeout = timeout

    def create_completion(
        self, *, model: str, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """POST /api/chat (stream=false) and normalize tool calls and eval token counts."""
        payload: Dict[str, Any] = {"model": model, "messages": messages, "stream": False}
        if tools:
            payload["tools"] = tools
        headers = {"Content-Type": "application/json"}
        if self.api_key and self.api_key != "ollama":
            headers["Authorization"] = f"Bearer {self.api_key}"
        raw = _post_with_retry(f"{self.base_url}/api/chat", headers=headers, payload=payload, timeout=self.timeout)
        msg = raw.get("message") if isinstance(raw.get("message"), dict) else {"role": "assistant", "content": ""}
        normalized_calls: List[Dict[str, Any]] = []
        for idx, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            args = fn.get("arguments")
            normalized_calls.append(
                {
                    "id": str(tc.get("id") or f"call_{idx}"),
                    "type": "function",
                    "function": {
                        "name": str(fn.get("name") or ""),
                        "arguments": args if isinstance(args, str) else json.dumps(args or {}, ensure_ascii=False),
                    },
                }
            )
        out_msg: Dict[str, Any] = {"role": "assistant", "content": str(msg.get("content") or "")}
        if normalized_calls:
            out_msg["tool_calls"] = normalized_calls
        return {"choices": [{"message": out_msg}], "usage": extract_token_usage(raw)}


def create_llm_client(
    *,
    provider: str,
    base_url: str,
    api_key: str,
    timeout: int = _TIMEOUT_SEC,
    default_client_cls: Optional[Any] = None,
) -> Any:
    """Instantiate the best LLM client adapter for the configured provider and endpoint."""
    from humboldt_geoai.agent_harness import OpenAICompatibleClient

    if default_client_cls is not None and default_client_cls is not OpenAICompatibleClient:
        return default_client_cls(base_url=base_url, api_key=api_key)

    prov = str(provider or "").strip().lower()
    url_lower = str(base_url or "").strip().lower()
    if prov == "anthropic" or "api.anthropic.com" in url_lower:
        return AnthropicClient(base_url=base_url, api_key=api_key, timeout=timeout)
    if prov == "gemini" and "/openai" not in url_lower:
        return GeminiNativeClient(base_url=base_url, api_key=api_key, timeout=timeout)
    if prov == "ollama" and not url_lower.rstrip("/").endswith("/v1"):
        return OllamaNativeClient(base_url=base_url, api_key=api_key, timeout=timeout)

    client_cls = default_client_cls or OpenAICompatibleClient
    return client_cls(base_url=base_url, api_key=api_key, timeout=timeout)
