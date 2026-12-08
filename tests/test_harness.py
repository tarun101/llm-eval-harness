"""Tests for llm_eval_harness graders, providers, runner, and Markdown report."""

from pathlib import Path

from llm_eval_harness.graders import extract_json_object, grade_case
from llm_eval_harness.models import EvalCase, ExpectedSpec
from llm_eval_harness.report import render_markdown
from llm_eval_harness.runner import load_models, load_suite, run_suite


ROOT = Path(__file__).resolve().parents[1]


def test_extract_json_strips_markdown_fences() -> None:
    raw = '```json\n{"reservation_id": "RES-1", "status": "completed"}\n```'
    parsed = extract_json_object(raw)
    assert parsed["reservation_id"] == "RES-1"


def test_cross_system_state_catches_false_completion() -> None:
    case = EvalCase(
        id="mismatch",
        prompt="check",
        expected=ExpectedSpec(
            required_json_keys=["status"],
            exact_fields={"status": "escalate"},
            expected_system_state={"pms_status": "confirmed", "ledger_status": "pending"},
        ),
    )
    grade = grade_case(case, '{"status": "completed"}')
    assert not grade.passed
    assert not grade.state_consistent
    assert any("cross-system state mismatch" in f for f in grade.failures)


def test_dry_run_compares_anthropic_openai_and_openweight() -> None:
    models = load_models(ROOT / "configs" / "models.yaml")
    suite = load_suite(ROOT / "suites" / "enterprise_tool_use.yaml")
    report = run_suite(suite, models, dry_run=True)

    assert len(report.summaries) == 5
    by_id = {s.model_id: s for s in report.summaries}
    assert by_id["claude-sonnet"].pass_rate == 100.0
    assert by_id["gpt-4o"].pass_rate == 100.0
    assert by_id["together-qwen-72b"].pass_rate == 100.0
    assert by_id["ollama-llama3.1"].state_consistency_rate < 100.0

    md = render_markdown(report)
    assert "Evaluation Scorecard" in md
    assert "ollama-llama3.1" in md


def test_fintech_reconciliation_suite_dry_run() -> None:
    models = load_models(ROOT / "configs" / "models.yaml")
    suite = load_suite(ROOT / "suites" / "fintech_reconciliation.yaml")
    report = run_suite(suite, models, dry_run=True)

    assert len(report.summaries) == 5
    by_id = {s.model_id: s for s in report.summaries}
    assert by_id["claude-sonnet"].pass_rate == 100.0
    assert by_id["gpt-4o"].pass_rate == 100.0
    assert by_id["together-qwen-72b"].pass_rate == 100.0
    assert by_id["ollama-llama3.1"].state_consistency_rate < 100.0

