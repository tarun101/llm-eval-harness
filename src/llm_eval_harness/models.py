"""Pydantic data models for configs, eval cases, provider responses, and reports."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


ProviderKind = Literal["anthropic", "openai", "openai_compatible", "mock"]
ExtractionMethod = Literal["strict", "fenced", "scanned"]
# fatal: auth/permission/model-not-found (rest of that model's cases skipped);
# transient: retries exhausted; truncated: output hit the token cap;
# grading: grader raised after a successful call; provider: other API error;
# skipped: not run because the model hit a fatal error earlier.
ErrorType = Literal["fatal", "transient", "truncated", "grading", "provider", "skipped"]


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
    # Output token cap. Required for Anthropic models (no silent default).
    max_tokens: int | None = Field(default=None, gt=0)
    # Request field name for the output cap on OpenAI-style APIs. Defaults to
    # "max_completion_tokens" for provider "openai" and "max_tokens" for
    # "openai_compatible" (what Ollama / vLLM / Together / OpenRouter expect).
    max_tokens_param: Literal["max_tokens", "max_completion_tokens"] | None = None
    # Per-request timeout in seconds. Raise it for reasoning and local models.
    timeout_s: float = Field(default=120.0, gt=0)

    @model_validator(mode="after")
    def _anthropic_requires_max_tokens(self) -> "ModelConfig":
        if self.provider == "anthropic" and self.max_tokens is None:
            raise ValueError(f"model '{self.id}': anthropic models require max_tokens")
        return self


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
    # Billed output tokens, including any reasoning tokens (counted once).
    output_tokens: int = 0
    # Reasoning tokens included in output_tokens, when the API reports them.
    reasoning_tokens: int = 0
    latency_ms: float = 0.0
    # Provider stop signal: Anthropic stop_reason / OpenAI finish_reason.
    finish_reason: str | None = None
    # True when the output was cut off by the token cap.
    truncated: bool = False


class GradeResult(BaseModel):
    """Grader outcome for a single case and model."""

    passed: bool
    state_consistent: bool
    failures: list[str] = Field(default_factory=list)
    # How the JSON object was located; None when extraction failed.
    extraction: ExtractionMethod | None = None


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
    reasoning_tokens: int = 0
    finish_reason: str | None = None
    extraction: ExtractionMethod | None = None
    # Set when the case could not be graded normally; the case counts as failed.
    error: str | None = None
    error_type: ErrorType | None = None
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
    # Set when an auth/permission/model-not-found error stopped this model early.
    fatal_error: str | None = None


class SuiteReport(BaseModel):
    """Complete evaluation report across all evaluated models."""

    suite_name: str
    dry_run: bool = False
    # False while a run is still in progress (partial report written mid-run).
    complete: bool = True
    summaries: list[ModelSummary]
    results: list[CaseResult]
