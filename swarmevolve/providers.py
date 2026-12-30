"""
Multi-Provider Third-Party LLM Harness for SwarmEvolve.

Zero external SDK dependencies required for DeepSeek, OpenRouter, OpenAI, Groq, Ollama,
Together, or any OpenAI-compatible API! Uses Python stdlib `urllib.request` with async
concurrency throttling and exponential backoff on rate limits (429/5xx).
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, Optional, Protocol

from .evaluator import strip_thinking_tags


class LLMClient(Protocol):
    async def generate(
        self,
        prompt: str,
        model: str,
        temperature: float,
        max_output_tokens: int,
        top_p: float = 0.95,
    ) -> str: ...


@dataclass(frozen=True)
class ProviderPreset:
    base_url: str
    api_key_env: str
    default_model: str
    require_api_key: bool = True


PROVIDER_PRESETS: Dict[str, ProviderPreset] = {
    "deepseek": ProviderPreset(
        base_url="https://api.deepseek.com/v1",
        api_key_env="DEEPSEEK_API_KEY",
        default_model="deepseek-chat",
    ),
    "openrouter": ProviderPreset(
        base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        default_model="deepseek/deepseek-chat",
    ),
    "openai": ProviderPreset(
        base_url="https://api.openai.com/v1",
        api_key_env="OPENAI_API_KEY",
        default_model="gpt-4o-mini",
    ),
    "groq": ProviderPreset(
        base_url="https://api.groq.com/openai/v1",
        api_key_env="GROQ_API_KEY",
        default_model="llama-3.3-70b-versatile",
    ),
    "together": ProviderPreset(
        base_url="https://api.together.xyz/v1",
        api_key_env="TOGETHER_API_KEY",
        default_model="deepseek-ai/DeepSeek-V3",
    ),
    "ollama": ProviderPreset(
        base_url="http://localhost:11434/v1",
        api_key_env="OLLAMA_API_KEY",
        default_model="qwen3:8b",
        require_api_key=False,
    ),
    "gemini": ProviderPreset(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key_env="GEMINI_API_KEY",
        default_model="gemini-2.5-flash",
    ),
}


class OpenAICompatClient:
    """
    Zero-dependency async client for DeepSeek, OpenRouter, OpenAI, Groq, Ollama, Gemini
    (via OpenAI-compatible endpoint), or any custom OpenAI-compatible server.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        max_concurrency: int = 16,
        timeout_seconds: int = 120,
        max_retries: int = 3,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._sem = asyncio.Semaphore(max_concurrency)
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.extra_headers = extra_headers or {}

    def _post_sync(self, payload: dict) -> str:
        url = f"{self.base_url}/chat/completions"
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "SwarmEvolve-Harness/1.0",
            **self.extra_headers,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                msg = data["choices"][0]["message"]
                content = msg.get("content") or ""
                # Strip inline <think> tags if returned by reasoning models (e.g. DeepSeek-R1)
                return strip_thinking_tags(content)
            except urllib.error.HTTPError as exc:
                last_err = exc
                err_body = exc.read().decode("utf-8", errors="ignore")[:300]
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(min(2.0**attempt, 10.0))
                    continue
                raise RuntimeError(f"HTTP {exc.code} from {url}: {err_body}") from exc
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(min(2.0**attempt, 8.0))
                    continue
                raise
        raise RuntimeError(f"LLM request failed after retries: {last_err}")

    async def generate(
        self,
        prompt: str,
        model: str,
        temperature: float,
        max_output_tokens: int,
        top_p: float = 0.95,
    ) -> str:
        payload: dict = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_output_tokens,
        }
        # DeepSeek-reasoner ignores/disallows temperature & top_p in some API versions
        if "reasoner" not in model.lower():
            payload["temperature"] = temperature
            payload["top_p"] = top_p

        async with self._sem:
            return await asyncio.to_thread(self._post_sync, payload)


class MockLLMClient:
    """Deterministic offline LLM mock for unit testing and dry runs."""

    def __init__(self, candidate_code: str) -> None:
        self.candidate_code = candidate_code
        self.calls = 0

    async def generate(
        self,
        prompt: str,
        model: str,
        temperature: float,
        max_output_tokens: int,
        top_p: float = 0.95,
    ) -> str:
        self.calls += 1
        if "Tunable Numeric Literals" in prompt:
            return '[{"id": 0, "new_value": 12}]'
        if "Summarizer Agent" in prompt:
            return f"Direction: refine candidate #{self.calls}.\n```python\n{self.candidate_code}\n```"
        ideas = [
            "Use multi-start SLSQP with perturbed hexagonal lattice initialization.",
            "Replace random restarts with simulated annealing and adaptive step sizes.",
            "Exploit mirror symmetry across the diagonal to halve free variables.",
            "Add a final feasibility repair projection step for overlapping constraints.",
            "Use a smoother log-sum-exp penalty surrogate before exact constraint polish.",
            "Allocate time budget dynamically between coarse global search and local polish.",
        ]
        return ideas[self.calls % len(ideas)]


def create_llm_client(
    provider: str,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    max_concurrency: int = 16,
    mock_candidate_code: str = "",
) -> LLMClient:
    """Factory for DeepSeek, OpenRouter, OpenAI, Groq, Ollama, Gemini, custom, or Mock."""
    p = provider.lower().strip()
    if p == "mock":
        return MockLLMClient(candidate_code=mock_candidate_code)

    if p in PROVIDER_PRESETS:
        preset = PROVIDER_PRESETS[p]
        resolved_url = base_url or preset.base_url
        resolved_key = api_key or os.environ.get(preset.api_key_env, "")
        if not resolved_key and p == "gemini":
            resolved_key = os.environ.get("GOOGLE_API_KEY", "")
        if preset.require_api_key and not resolved_key:
            raise ValueError(
                f"API key missing for provider '{p}'. "
                f"Set environment variable `{preset.api_key_env}` (or pass --api-key)."
            )
        extra = {}
        if p == "openrouter":
            extra = {"HTTP-Referer": "https://github.com/swarmevolve", "X-Title": "SwarmEvolve"}
        return OpenAICompatClient(
            base_url=resolved_url,
            api_key=resolved_key,
            max_concurrency=max_concurrency,
            extra_headers=extra,
        )

    if p in ("openai-compat", "custom"):
        if not base_url:
            raise ValueError("Custom provider requires `--base-url`.")
        resolved_key = api_key or os.environ.get("LLM_API_KEY", "")
        return OpenAICompatClient(
            base_url=base_url,
            api_key=resolved_key,
            max_concurrency=max_concurrency,
        )

    supported = ", ".join(sorted(list(PROVIDER_PRESETS.keys()) + ["openai-compat", "mock"]))
    raise ValueError(f"Unknown provider '{provider}'. Supported: {supported}")
