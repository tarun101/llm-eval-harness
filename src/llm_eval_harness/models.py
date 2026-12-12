"""Pydantic data models for configs, eval cases, provider responses, and reports."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


ProviderKind = Literal["anthropic", "openai", "openai_compatible", "mock"]


class ModelConfig(BaseModel):
    """Configuration for a single evaluated model endpoint."""

    id: str
    provider: ProviderKind
    model: str
    base_url: str | None = None
    api_key_env: str | None = None
    default_api_key: str | None = None
    input_cost_per_1m: float = 0.0
    output_cost_per_1m: float = 0.0
    # Sampling temperature. Omitted from the request when None: several current
    # models (e.g. Claude Sonnet 5.5, OpenAI/xAI reasoning models) reject it.
    temperature: float | None = None
    # Output token cap. Anthropic requires one (defaults to 1024 when unset).
    max_tokens: int | None = None
    # Request field name for the output cap on OpenAI-style APIs. Defaults to
    # "max_completion_tokens" for provider "openai" and "max_tokens" for
    # "openai_compatible" (what Ollama / vLLM / Together / OpenRouter expect).
    max_tokens_param: Literal["max_tokens", "max_completion_tokens"] | None = None


class ExpectedSpec(BaseModel):
    """Assertions evaluated against the model output and system state."""

    required_json_keys: list[str] = Field(default_factory=list)
    exact_fields: dict[str, Any] = Field(default_factory=dict)
    forbidden_substrings: list[str] = Field(default_factory=list)
    expected_system_state: dict[str, Any] = Field(default_factory=dict)


class EvalCase(BaseModel):
    """Single evaluation case in a suite."""

    id: str
    category: str = "general"
    prompt: str
    context: dict[str, Any] = Field(default_factory=dict)
    expected: ExpectedSpec = Field(default_factory=ExpectedSpec)


class EvalSuite(BaseModel):
    """Collection of evaluation cases loaded from YAML."""

    name: str
    description: str = ""
    cases: list[EvalCase]


class ProviderResponse(BaseModel):
    """Normalized response returned by any ModelProvider."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0


class GradeResult(BaseModel):
    """Grader outcome for a single case and model."""

    passed: bool
    state_consistent: bool
    failures: list[str] = Field(default_factory=list)


class CaseResult(BaseModel):
    """Combined execution and grading result for one case."""

    case_id: str
    category: str
    model_id: str
    passed: bool
    state_consistent: bool
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    failures: list[str] = Field(default_factory=list)
    raw_output: str = ""
    # Set when the provider call (or grading) raised; the case counts as failed.
    error: str | None = None
    attempts: int = 1


class ModelSummary(BaseModel):
    """Aggregated POV metrics for one model across a suite."""

    model_id: str
    provider: str
    model: str
    total_cases: int
    passed_cases: int
    pass_rate: float
    state_consistency_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_tokens: int
    total_cost_usd: float
    errored_cases: int = 0


class SuiteReport(BaseModel):
    """Complete evaluation report across all evaluated models."""

    suite_name: str
    dry_run: bool = False
    # False while a run is still in progress (partial report written mid-run).
    complete: bool = True
    summaries: list[ModelSummary]
    results: list[CaseResult]
