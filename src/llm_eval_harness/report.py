"""Markdown and JSON POV scorecard rendering."""

from __future__ import annotations

from llm_eval_harness.models import SuiteReport


def render_markdown(report: SuiteReport) -> str:
    """Render a side-by-side Markdown POV comparison table."""
    mode = "DRY-RUN" if report.dry_run else "LIVE"
    if not report.complete:
        mode += ", PARTIAL"
    lines = [
        f"# Evaluation Scorecard: `{report.suite_name}` ({mode})",
        "",
        "| Model ID | Provider | Model | Pass Rate | State Consistency | p50 (ms) | p95 (ms) | Tokens | Cost (USD) | Errors |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for s in report.summaries:
        lines.append(
            f"| {s.model_id} | {s.provider} | `{s.model}` | "
            f"{s.passed_cases}/{s.total_cases} ({s.pass_rate:.1f}%) | "
            f"{s.state_consistency_rate:.1f}% | "
            f"{s.p50_latency_ms:.1f} | {s.p95_latency_ms:.1f} | "
            f"{s.total_tokens} | ${s.total_cost_usd:.4f} | {s.errored_cases} |"
        )

    fatal = [s for s in report.summaries if s.fatal_error]
    if fatal:
        lines.extend(["", "## Stopped Models", ""])
        for s in fatal:
            lines.append(f"- **{s.model_id}**: {s.fatal_error} (remaining cases skipped)")

    failures = [r for r in report.results if not r.passed]
    if failures:
        lines.extend(["", "## Failures", ""])
        for r in failures:
            joined = "; ".join(r.failures)
            lines.append(f"- **{r.model_id}** / `{r.case_id}`: {joined}")

    return "\n".join(lines) + "\n"
