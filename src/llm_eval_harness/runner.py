"""Suite execution engine and metric aggregation."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
import yaml

from llm_eval_harness.graders import grade_case
from llm_eval_harness.models import (
    CaseResult,
    ErrorType,
    EvalCase,
    EvalSuite,
    ModelConfig,
    ModelSummary,
    ProviderResponse,
    SuiteReport,
)
from llm_eval_harness.providers import ModelProvider, build_provider


# HTTP statuses worth retrying: timeout, conflict, rate limit, server/overload.
TRANSIENT_STATUS_CODES = frozenset({408, 409, 429, 500, 502, 503, 504, 529})
# SDK exception class names (Anthropic and OpenAI share these) for network failures.
TRANSIENT_ERROR_NAMES = frozenset({"APIConnectionError", "APITimeoutError"})
# Errors that will repeat on every case: bad key, no access, unknown model.
FATAL_STATUS_CODES = frozenset({401, 403, 404})
FATAL_ERROR_NAMES = frozenset({"AuthenticationError", "PermissionDeniedError", "NotFoundError"})

MAX_ATTEMPTS = 2  # first try + 1 retry on transient errors (CLI: --retries)
RETRY_BACKOFF_S = 2.0  # base delay; doubles on each further retry
MAX_BACKOFF_S = 60.0  # cap for both computed backoff and Retry-After


class UnknownModelError(ValueError):
    """Raised when requested model IDs are not present in the config."""

    def __init__(self, unknown: list[str], available: list[str]) -> None:
        self.unknown = unknown
        self.available = available
        super().__init__(
            f"Unknown model ID(s): {', '.join(unknown)}. "
            f"Configured IDs: {', '.join(available)}"
        )


class ProviderSetupError(RuntimeError):
    """A model's provider could not be built (missing key, SDK, bad config).

    Raised before any case runs, so a broken setup costs no API calls.
    """

    def __init__(self, model_id: str, cause: BaseException) -> None:
        self.model_id = model_id
        self.cause = cause
        super().__init__(f"could not set up model '{model_id}': {_format_error(cause)}")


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


def _class_names(exc: BaseException) -> set[str]:
    return {cls.__name__ for cls in type(exc).__mro__}


def is_fatal_error(exc: BaseException) -> bool:
    """True for errors that will fail every case for this model (401/403/404)."""
    if _class_names(exc) & FATAL_ERROR_NAMES:
        return True
    status = getattr(exc, "status_code", None)
    return isinstance(status, int) and status in FATAL_STATUS_CODES


def is_transient_error(exc: BaseException) -> bool:
    """True for errors a retry may fix (network, timeout, 429, 5xx)."""
    if is_fatal_error(exc):
        return False
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    if _class_names(exc) & TRANSIENT_ERROR_NAMES:
        return True
    status = getattr(exc, "status_code", None)
    return isinstance(status, int) and (status in TRANSIENT_STATUS_CODES or status >= 500)


def retry_after_seconds(exc: BaseException) -> float | None:
    """Delay requested by the server via ``retry-after-ms`` / ``Retry-After``.

    Accepts delta-seconds or an HTTP date. Returns None when absent or invalid.
    """
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if not headers:
        return None
    try:
        lowered = {str(k).lower(): str(v) for k, v in headers.items()}
    except AttributeError:
        return None
    if (ms := lowered.get("retry-after-ms")) is not None:
        try:
            return max(0.0, float(ms) / 1000.0)
        except ValueError:
            pass
    value = lowered.get("retry-after")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())


def backoff_delay(
    exc: BaseException,
    retry_index: int,
    base_s: float = RETRY_BACKOFF_S,
    max_s: float = MAX_BACKOFF_S,
) -> float:
    """Seconds to wait before retry number ``retry_index`` (0-based).

    Honours the server's Retry-After when given; otherwise exponential backoff
    ``base_s * 2**retry_index``. Both are capped at ``max_s``.
    """
    requested = retry_after_seconds(exc)
    delay = requested if requested is not None else base_s * (2**retry_index)
    return min(max_s, max(0.0, delay))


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
    case: EvalCase,
    cfg: ModelConfig,
    *,
    error: str,
    error_type: ErrorType,
    failure: str,
    attempts: int,
    resp: ProviderResponse | None = None,
) -> CaseResult:
    """An errored case. When a paid response exists, its metrics are kept."""
    return CaseResult(
        case_id=case.id,
        category=case.category,
        model_id=cfg.id,
        passed=False,
        state_consistent=False,
        latency_ms=round(resp.latency_ms, 2) if resp else 0.0,
        input_tokens=resp.input_tokens if resp else 0,
        output_tokens=resp.output_tokens if resp else 0,
        reasoning_tokens=resp.reasoning_tokens if resp else 0,
        cost_usd=_compute_cost(cfg, resp.input_tokens, resp.output_tokens) if resp else 0.0,
        finish_reason=resp.finish_reason if resp else None,
        failures=[failure],
        raw_output=resp.text if resp else "",
        error=error,
        error_type=error_type,
        attempts=attempts,
    )


def run_case(
    provider: ModelProvider,
    case: EvalCase,
    cfg: ModelConfig,
    *,
    max_attempts: int = MAX_ATTEMPTS,
    backoff_s: float = RETRY_BACKOFF_S,
    max_backoff_s: float = MAX_BACKOFF_S,
    sleep: Callable[[float], None] = time.sleep,
) -> CaseResult:
    """Run and grade one case; never raises for provider or grading errors.

    Transient errors are retried (``max_attempts`` total tries) after
    ``backoff_delay``. Fatal errors (401/403/404), other API errors, output
    truncated at the token cap, and grader exceptions become an errored
    CaseResult (``error_type`` says which).
    """
    prompt = format_case_prompt(case)
    attempts = 0
    while True:
        attempts += 1
        try:
            resp = provider.generate(prompt)
            break
        except Exception as exc:  # noqa: BLE001 - recorded on the case result
            transient = is_transient_error(exc)
            if transient and attempts < max_attempts:
                sleep(backoff_delay(exc, attempts - 1, backoff_s, max_backoff_s))
                continue
            error_type: ErrorType = (
                "fatal" if is_fatal_error(exc) else "transient" if transient else "provider"
            )
            error = _format_error(exc)
            return _error_result(
                case, cfg, error=error, error_type=error_type,
                failure=f"provider error: {error}", attempts=attempts,
            )

    if resp.truncated:
        error = (
            f"OutputTruncated: stopped at the token cap "
            f"(finish_reason={resp.finish_reason}, max_tokens={cfg.max_tokens})"
        )
        return _error_result(
            case, cfg, error=error, error_type="truncated",
            failure=f"provider error: {error}", attempts=attempts, resp=resp,
        )

    try:
        grade = grade_case(case, resp.text)
    except Exception as exc:  # noqa: BLE001 - grader bug shouldn't kill the run
        error = _format_error(exc)
        return _error_result(
            case, cfg, error=error, error_type="grading",
            failure=f"grading error: {error}", attempts=attempts, resp=resp,
        )

    return CaseResult(
        case_id=case.id,
        category=case.category,
        model_id=cfg.id,
        passed=grade.passed,
        state_consistent=grade.state_consistent,
        latency_ms=round(resp.latency_ms, 2),
        input_tokens=resp.input_tokens,
        output_tokens=resp.output_tokens,
        reasoning_tokens=resp.reasoning_tokens,
        cost_usd=_compute_cost(cfg, resp.input_tokens, resp.output_tokens),
        finish_reason=resp.finish_reason,
        extraction=grade.extraction,
        failures=grade.failures,
        raw_output=resp.text,
        attempts=attempts,
    )


def summarize_model(
    cfg: ModelConfig, model_results: list[CaseResult], fatal_error: str | None = None
) -> ModelSummary:
    """Aggregate one model's case results. Errored cases count as failed and
    are excluded from latency percentiles (their tokens and cost still count)."""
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
        fatal_error=fatal_error,
    )


def run_suite(
    suite: EvalSuite,
    models: list[ModelConfig],
    dry_run: bool = False,
    on_progress: Callable[[SuiteReport], None] | None = None,
    *,
    max_attempts: int = MAX_ATTEMPTS,
    retry_backoff_s: float = RETRY_BACKOFF_S,
    max_backoff_s: float = MAX_BACKOFF_S,
    sleep: Callable[[float], None] = time.sleep,
) -> SuiteReport:
    """Execute an evaluation suite across all selected models.

    Every provider is built before any case runs; a failure raises
    ProviderSetupError with no API calls made. During the run, per-case errors
    are recorded on that case's result. A fatal error (401/403/404) stops that
    model: its remaining cases are marked ``skipped`` without calling the API.
    ``on_progress`` (if given) receives a partial report (``complete=False``)
    after every case, so callers can persist results incrementally.
    """
    providers: dict[str, ModelProvider] = {}
    for cfg in models:
        try:
            providers[cfg.id] = build_provider(cfg, dry_run=dry_run)
        except Exception as exc:  # noqa: BLE001 - e.g. missing API key / SDK
            raise ProviderSetupError(cfg.id, exc) from exc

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
        provider = providers[cfg.id]
        model_results: list[CaseResult] = []
        fatal_error: str | None = None

        for case in suite.cases:
            if fatal_error is not None:
                res = _error_result(
                    case, cfg, error=f"skipped after fatal error: {fatal_error}",
                    error_type="skipped", failure="skipped: model failed with a fatal error",
                    attempts=0,
                )
            else:
                res = run_case(
                    provider, case, cfg, max_attempts=max_attempts,
                    backoff_s=retry_backoff_s, max_backoff_s=max_backoff_s, sleep=sleep,
                )
                if res.error_type == "fatal":
                    fatal_error = res.error
            model_results.append(res)
            all_results.append(res)
            if on_progress is not None:
                on_progress(
                    snapshot(summarize_model(cfg, model_results, fatal_error), complete=False)
                )

        summaries.append(summarize_model(cfg, model_results, fatal_error))

    return snapshot(None, complete=True)
