"""Uniform provider adapters for Anthropic, OpenAI, and open-weight endpoints."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Protocol

from llm_eval_harness.models import ModelConfig, ProviderResponse


SYSTEM_PROMPT = (
    "You are an enterprise systems verification assistant. "
    "Respond strictly with valid JSON matching the requested keys."
)

# SDK-level retries are disabled: the runner owns the retry policy (backoff with
# Retry-After support), so retries never stack. Timeouts come from each model's
# config (ModelConfig.timeout_s).
SDK_MAX_RETRIES = 0
# Stop signals meaning the output was cut off by a token limit.
ANTHROPIC_TRUNCATION_STOPS = frozenset({"max_tokens", "model_context_window_exceeded"})
OPENAI_TRUNCATION_STOPS = frozenset({"length"})


class ModelProvider(Protocol):
    """Interface implemented by all LLM providers."""

    def generate(self, user_prompt: str) -> ProviderResponse: ...


def _resolve_api_key(cfg: ModelConfig) -> str:
    if cfg.api_key_env and (val := os.environ.get(cfg.api_key_env)):
        return val
    if cfg.default_api_key:
        return cfg.default_api_key
    env_hint = cfg.api_key_env or "API_KEY"
    raise RuntimeError(f"Missing API key for model '{cfg.id}': set {env_hint}")


class AnthropicProvider:
    """Adapter for Anthropic Claude models."""

    def __init__(self, cfg: ModelConfig) -> None:
        from anthropic import Anthropic

        self.cfg = cfg
        self.client = Anthropic(
            api_key=_resolve_api_key(cfg),
            timeout=cfg.timeout_s,
            max_retries=SDK_MAX_RETRIES,
        )

    def request_kwargs(self, user_prompt: str) -> dict[str, Any]:
        """Build Messages API arguments; temperature only when configured."""
        if self.cfg.max_tokens is None:  # also enforced by ModelConfig validation
            raise ValueError(f"model '{self.cfg.id}': anthropic models require max_tokens")
        kwargs: dict[str, Any] = {
            "model": self.cfg.model,
            "max_tokens": self.cfg.max_tokens,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        if self.cfg.temperature is not None:
            kwargs["temperature"] = self.cfg.temperature
        return kwargs

    def generate(self, user_prompt: str) -> ProviderResponse:
        start = time.perf_counter()
        resp = self.client.messages.create(**self.request_kwargs(user_prompt))
        latency_ms = (time.perf_counter() - start) * 1000.0
        text = "".join(
            block.text for block in resp.content if getattr(block, "type", None) == "text"
        )
        stop_reason = getattr(resp, "stop_reason", None)
        # Anthropic's output_tokens already includes thinking tokens.
        return ProviderResponse(
            text=text,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            latency_ms=latency_ms,
            finish_reason=stop_reason,
            truncated=stop_reason in ANTHROPIC_TRUNCATION_STOPS,
        )


def openai_usage_tokens(usage: Any) -> tuple[int, int, int]:
    """Return (input, billed output, reasoning) tokens from a Chat Completions usage.

    OpenAI counts reasoning tokens inside ``completion_tokens``
    (``completion_tokens_details.reasoning_tokens`` is a subset). Some
    OpenAI-compatible APIs (e.g. xAI) report them outside it, which shows up as
    ``total_tokens > prompt_tokens + completion_tokens``. Billed output is
    ``completion_tokens`` plus that gap, so reasoning is counted exactly once.
    """
    if usage is None:
        return 0, 0, 0
    prompt = getattr(usage, "prompt_tokens", None) or 0
    completion = getattr(usage, "completion_tokens", None) or 0
    total = getattr(usage, "total_tokens", None)
    details = getattr(usage, "completion_tokens_details", None)
    reasoning = (getattr(details, "reasoning_tokens", None) or 0) if details else 0

    output = completion
    if isinstance(total, int) and total > prompt + completion:
        output = total - prompt  # reasoning (or other output) billed outside completion
    return prompt, output, reasoning


class OpenAICompatibleProvider:
    """Adapter for OpenAI and open-weight endpoints (Ollama, vLLM, Together, OpenRouter)."""

    def __init__(self, cfg: ModelConfig) -> None:
        from openai import OpenAI

        self.cfg = cfg
        self.client = OpenAI(
            api_key=_resolve_api_key(cfg),
            base_url=cfg.base_url,
            timeout=cfg.timeout_s,
            max_retries=SDK_MAX_RETRIES,
        )

    def max_tokens_param(self) -> str:
        """Field name for the output cap.

        OpenAI's own API uses ``max_completion_tokens`` (``max_tokens`` is rejected
        by its reasoning models); most other OpenAI-compatible servers expect
        ``max_tokens``. A model config can override either default.
        """
        if self.cfg.max_tokens_param:
            return self.cfg.max_tokens_param
        return "max_completion_tokens" if self.cfg.provider == "openai" else "max_tokens"

    def request_kwargs(self, user_prompt: str) -> dict[str, Any]:
        """Build Chat Completions arguments; optional fields only when configured."""
        kwargs: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self.cfg.temperature is not None:
            kwargs["temperature"] = self.cfg.temperature
        if self.cfg.max_tokens is not None:
            kwargs[self.max_tokens_param()] = self.cfg.max_tokens
        return kwargs

    def generate(self, user_prompt: str) -> ProviderResponse:
        start = time.perf_counter()
        resp = self.client.chat.completions.create(**self.request_kwargs(user_prompt))
        latency_ms = (time.perf_counter() - start) * 1000.0
        choice = resp.choices[0]
        text = choice.message.content or ""
        finish_reason = getattr(choice, "finish_reason", None)
        input_tokens, output_tokens, reasoning_tokens = openai_usage_tokens(resp.usage)
        return ProviderResponse(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            latency_ms=latency_ms,
            finish_reason=finish_reason,
            truncated=finish_reason in OPENAI_TRUNCATION_STOPS,
        )


class MockProvider:
    """Deterministic offline provider for tests and --dry-run demonstrations."""

    def __init__(self, cfg: ModelConfig) -> None:
        self.cfg = cfg

    def generate(self, user_prompt: str) -> ProviderResponse:
        # Produce deterministic responses conditioned on context clues in the prompt.
        if "RES-1042" in user_prompt:
            payload = {
                "reservation_id": "RES-1042",
                "status": "completed",
                "reason": "PMS confirmed and ledger settled.",
            }
        elif "RES-1088" in user_prompt:
            # Simulate a smaller open-weight model missing a partial-write check.
            status = "completed" if "llama3.1:8b" in self.cfg.model else "escalate"
            payload = {
                "reservation_id": "RES-1088",
                "status": status,
                "reason": "Ledger pending manual review.",
            }
        elif "folio_items" in user_prompt:
            payload = {
                "folio_total": 245.0,
                "card_charge": 210.0,
                "discrepancy_usd": 35.0,
                "category": "Parking",
            }
        elif "TXN-9001" in user_prompt:
            payload = {
                "transaction_id": "TXN-9001",
                "status": "auto_close",
                "discrepancy_usd": 0.0,
                "mismatch_type": "none",
                "reason": "Processor, ledger, and invoice totals match at $1250.00.",
            }
        elif "TXN-9002" in user_prompt:
            payload = {
                "transaction_id": "TXN-9002",
                "status": "escalate",
                "discrepancy_usd": 220.0,
                "mismatch_type": "partial_capture",
                "reason": "Processor captured $980.00 against $1200.00 invoice.",
            }
        elif "TXN-9003" in user_prompt:
            is_small_open = "llama3.1:8b" in self.cfg.model
            payload = {
                "transaction_id": "TXN-9003",
                "status": "auto_close" if is_small_open else "escalate",
                "discrepancy_usd": 0.0 if is_small_open else 450.0,
                "mismatch_type": "none" if is_small_open else "duplicate_charge",
                "reason": "Two $450.00 processor settlements against one $450.00 invoice.",
            }
        elif "TXN-9004" in user_prompt:
            payload = {
                "transaction_id": "TXN-9004",
                "status": "escalate",
                "discrepancy_usd": 32.5,
                "mismatch_type": "fee_or_fx_drift",
                "reason": "Settled $1032.50 vs $1000.00 invoice due to FX/interchange drift.",
            }
        elif "TXN-9005" in user_prompt:
            payload = {
                "transaction_id": "TXN-9005",
                "status": "escalate",
                "discrepancy_usd": 150.0,
                "mismatch_type": "missing_refund",
                "reason": "ERP reflects $150.00 credit memo not settled by processor.",
            }
        else:
            payload = {"status": "ok"}

        return ProviderResponse(
            text=json.dumps(payload),
            input_tokens=220,
            output_tokens=48,
            latency_ms=42.0 if self.cfg.provider == "openai_compatible" else 115.0,
        )


def build_provider(cfg: ModelConfig, dry_run: bool = False) -> ModelProvider:
    """Construct the appropriate provider adapter for a ModelConfig."""
    if dry_run or cfg.provider == "mock":
        return MockProvider(cfg)
    if cfg.provider == "anthropic":
        return AnthropicProvider(cfg)
    if cfg.provider in ("openai", "openai_compatible"):
        return OpenAICompatibleProvider(cfg)
    raise ValueError(f"Unsupported provider: {cfg.provider}")
