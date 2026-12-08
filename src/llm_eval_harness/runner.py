"""Suite execution engine and metric aggregation."""

from __future__ import annotations

import json
import math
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
from llm_eval_harness.providers import build_provider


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


def run_suite(
    suite: EvalSuite,
    models: list[ModelConfig],
    dry_run: bool = False,
) -> SuiteReport:
    """Execute an evaluation suite across all selected models."""
    all_results: list[CaseResult] = []
    summaries: list[ModelSummary] = []

    for cfg in models:
        provider = build_provider(cfg, dry_run=dry_run)
        model_results: list[CaseResult] = []

        for case in suite.cases:
            prompt = format_case_prompt(case)
            resp = provider.generate(prompt)
            grade = grade_case(case, resp.text)
            cost = _compute_cost(cfg, resp.input_tokens, resp.output_tokens)
            res = CaseResult(
                case_id=case.id,
                category=case.category,
                model_id=cfg.id,
                passed=grade.passed,
                state_consistent=grade.state_consistent,
                latency_ms=round(resp.latency_ms, 2),
                input_tokens=resp.input_tokens,
                output_tokens=resp.output_tokens,
                cost_usd=cost,
                failures=grade.failures,
                raw_output=resp.text,
            )
            model_results.append(res)
            all_results.append(res)

        total = len(model_results)
        passed = sum(1 for r in model_results if r.passed)
        consistent = sum(1 for r in model_results if r.state_consistent)
        latencies = [r.latency_ms for r in model_results]

        summaries.append(
            ModelSummary(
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
            )
        )

    return SuiteReport(
        suite_name=suite.name,
        dry_run=dry_run,
        summaries=summaries,
        results=all_results,
    )
