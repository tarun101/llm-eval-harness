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


class SuiteReport(BaseModel):
    """Complete evaluation report across all evaluated models."""

    suite_name: str
    dry_run: bool = False
    summaries: list[ModelSummary]
    results: list[CaseResult]
