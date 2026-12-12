"""Suite execution engine and metric aggregation."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Iterable
from pathlib import Path
import yaml

from llm_eval_harness.graders import grade_case
from llm_eval_harness.models import (
    CaseResult,
    EvalCase,
    EvalSuite,
    ModelConfig,
    ModelSummary,
    SuiteReport,
)
from llm_eval_harness.providers import ModelProvider, build_provider


# HTTP statuses worth one retry: timeout, conflict, rate limit, server/overload.
TRANSIENT_STATUS_CODES = frozenset({408, 409, 429, 500, 502, 503, 504, 529})
# SDK exception class names (Anthropic and OpenAI share these) for network failures.
TRANSIENT_ERROR_NAMES = frozenset({"APIConnectionError", "APITimeoutError"})
MAX_ATTEMPTS = 2  # first try + 1 retry on transient errors
RETRY_BACKOFF_S = 2.0


class UnknownModelError(ValueError):
    """Raised when requested model IDs are not present in the config."""

    def __init__(self, unknown: list[str], available: list[str]) -> None:
        self.unknown = unknown
        self.available = available
        super().__init__(
            f"Unknown model ID(s): {', '.join(unknown)}. "
            f"Configured IDs: {', '.join(available)}"
        )


def select_models(models: list[ModelConfig], requested: Iterable[str]) -> list[ModelConfig]:
    """Return configured models matching ``requested`` IDs, in config order.

    Raises UnknownModelError listing every requested ID that is not configured,
    so a typo fails fast instead of silently shrinking the run.
    """
    wanted = [m.strip() for m in requested if m and m.strip()]
    if not wanted:
        return list(models)
    configured = [m.id for m in models]
    unknown = sorted({w for w in wanted if w not in configured})
    if unknown:
        raise UnknownModelError(unknown, configured)
    wanted_set = set(wanted)
    return [m for m in models if m.id in wanted_set]


def is_transient_error(exc: BaseException) -> bool:
    """True for errors a single retry may fix (network, timeout, 429, 5xx)."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    if any(cls.__name__ in TRANSIENT_ERROR_NAMES for cls in type(exc).__mro__):
        return True
    status = getattr(exc, "status_code", None)
    return isinstance(status, int) and (status in TRANSIENT_STATUS_CODES or status >= 500)


def _format_error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def load_models(path: Path) -> list[ModelConfig]:
    """Load model definitions from a YAML config file."""
    data = yaml.safe_load(path.read_text())
    return [ModelConfig.model_validate(item) for item in data.get("models", [])]


def load_suite(path: Path) -> EvalSuite:
    """Load an evaluation suite from a YAML file."""
    data = yaml.safe_load(path.read_text())
    return EvalSuite.model_validate(data)


def format_case_prompt(case: EvalCase) -> str:
    """Render prompt and structured context for model execution."""
    if not case.context:
        return case.prompt
    ctx_json = json.dumps(case.context, indent=2)
    return f"{case.prompt.strip()}\n\nContext:\n```json\n{ctx_json}\n```"


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(pct * len(ordered)) - 1))
    return round(ordered[idx], 2)


def _compute_cost(cfg: ModelConfig, input_tokens: int, output_tokens: int) -> float:
    in_cost = (input_tokens / 1_000_000.0) * cfg.input_cost_per_1m
    out_cost = (output_tokens / 1_000_000.0) * cfg.output_cost_per_1m
    return round(in_cost + out_cost, 6)


def _error_result(
    case: EvalCase, cfg: ModelConfig, exc: BaseException, attempts: int
) -> CaseResult:
    error = _format_error(exc)
    return CaseResult(
        case_id=case.id,
        category=case.category,
        model_id=cfg.id,
        passed=False,
        state_consistent=False,
        latency_ms=0.0,
        input_tokens=0,
        output_tokens=0,
        cost_usd=0.0,
        failures=[f"provider error: {error}"],
        error=error,
        attempts=attempts,
    )


def run_case(
    provider: ModelProvider,
    case: EvalCase,
    cfg: ModelConfig,
    *,
    max_attempts: int = MAX_ATTEMPTS,
    backoff_s: float = RETRY_BACKOFF_S,
) -> CaseResult:
    """Run and grade one case; never raises for provider or grading errors.

    Transient provider errors are retried (``max_attempts`` total tries); any
    error that remains is recorded on the returned CaseResult.
    """
    prompt = format_case_prompt(case)
    attempts = 0
    while True:
        attempts += 1
        try:
            resp = provider.generate(prompt)
            break
        except Exception as exc:  # noqa: BLE001 - recorded on the case result
            if attempts < max_attempts and is_transient_error(exc):
                if backoff_s > 0:
                    time.sleep(backoff_s)
                continue
            return _error_result(case, cfg, exc, attempts)

    try:
        grade = grade_case(case, resp.text)
    except Exception as exc:  # noqa: BLE001 - grader bug shouldn't kill the run
        result = _error_result(case, cfg, exc, attempts)
        result.failures = [f"grading error: {result.error}"]
        result.raw_output = resp.text
        return result

    return CaseResult(
        case_id=case.id,
        category=case.category,
        model_id=cfg.id,
        passed=grade.passed,
        state_consistent=grade.state_consistent,
        latency_ms=round(resp.latency_ms, 2),
        input_tokens=resp.input_tokens,
        output_tokens=resp.output_tokens,
        cost_usd=_compute_cost(cfg, resp.input_tokens, resp.output_tokens),
        failures=grade.failures,
        raw_output=resp.text,
        attempts=attempts,
    )


def summarize_model(cfg: ModelConfig, model_results: list[CaseResult]) -> ModelSummary:
    """Aggregate one model's case results. Errored cases count as failed and
    are excluded from latency percentiles."""
    total = len(model_results)
    passed = sum(1 for r in model_results if r.passed)
    consistent = sum(1 for r in model_results if r.state_consistent)
    latencies = [r.latency_ms for r in model_results if r.error is None]
    return ModelSummary(
        model_id=cfg.id,
        provider=cfg.provider,
        model=cfg.model,
        total_cases=total,
        passed_cases=passed,
        pass_rate=round((passed / total) * 100.0, 1) if total else 0.0,
        state_consistency_rate=round((consistent / total) * 100.0, 1) if total else 0.0,
        p50_latency_ms=_percentile(latencies, 0.50),
        p95_latency_ms=_percentile(latencies, 0.95),
        total_tokens=sum(r.input_tokens + r.output_tokens for r in model_results),
        total_cost_usd=round(sum(r.cost_usd for r in model_results), 6),
        errored_cases=sum(1 for r in model_results if r.error is not None),
    )


def run_suite(
    suite: EvalSuite,
    models: list[ModelConfig],
    dry_run: bool = False,
    on_progress: Callable[[SuiteReport], None] | None = None,
    *,
    max_attempts: int = MAX_ATTEMPTS,
    retry_backoff_s: float = RETRY_BACKOFF_S,
) -> SuiteReport:
    """Execute an evaluation suite across all selected models.

    Per-case provider errors are recorded on that case's result rather than
    aborting the run. ``on_progress`` (if given) receives a partial report
    (``complete=False``) after every case, so callers can persist results
    incrementally.
    """
    all_results: list[CaseResult] = []
    summaries: list[ModelSummary] = []

    def snapshot(current: ModelSummary | None, complete: bool) -> SuiteReport:
        return SuiteReport(
            suite_name=suite.name,
            dry_run=dry_run,
            complete=complete,
            summaries=summaries + ([current] if current else []),
            results=list(all_results),
        )

    for cfg in models:
        model_results: list[CaseResult] = []
        try:
            provider: ModelProvider | None = build_provider(cfg, dry_run=dry_run)
            setup_error: Exception | None = None
        except Exception as exc:  # noqa: BLE001 - e.g. missing API key / SDK
            provider, setup_error = None, exc

        for case in suite.cases:
            if provider is None:
                assert setup_error is not None
                res = _error_result(case, cfg, setup_error, attempts=0)
            else:
                res = run_case(
                    provider, case, cfg, max_attempts=max_attempts, backoff_s=retry_backoff_s
                )
            model_results.append(res)
            all_results.append(res)
            if on_progress is not None:
                on_progress(snapshot(summarize_model(cfg, model_results), complete=False))

        summaries.append(summarize_model(cfg, model_results))

    return snapshot(None, complete=True)
