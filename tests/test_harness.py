"""Tests for llm_eval_harness graders, providers, runner, and Markdown report."""

import json
from pathlib import Path

import pytest

from llm_eval_harness import cli
from llm_eval_harness.graders import extract_json_object, grade_case
from llm_eval_harness.models import EvalCase, EvalSuite, ExpectedSpec, ModelConfig, ProviderResponse
from llm_eval_harness.providers import AnthropicProvider, OpenAICompatibleProvider
from llm_eval_harness.report import render_markdown
from llm_eval_harness.runner import (
    UnknownModelError,
    load_models,
    load_suite,
    run_suite,
    select_models,
)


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

    assert len(report.summaries) == 6
    by_id = {s.model_id: s for s in report.summaries}
    assert by_id["claude-sonnet"].pass_rate == 100.0
    assert by_id["gpt-6.2-sol"].pass_rate == 100.0
    assert by_id["grok-4.7"].pass_rate == 100.0
    assert by_id["together-qwen-72b"].pass_rate == 100.0
    assert by_id["ollama-llama3.1"].state_consistency_rate < 100.0

    md = render_markdown(report)
    assert "Evaluation Scorecard" in md
    assert "ollama-llama3.1" in md


def test_fintech_reconciliation_suite_dry_run() -> None:
    models = load_models(ROOT / "configs" / "models.yaml")
    suite = load_suite(ROOT / "suites" / "fintech_reconciliation.yaml")
    report = run_suite(suite, models, dry_run=True)

    assert len(report.summaries) == 6
    by_id = {s.model_id: s for s in report.summaries}
    assert by_id["claude-sonnet"].pass_rate == 100.0
    assert by_id["gpt-6.2-sol"].pass_rate == 100.0
    assert by_id["grok-4.7"].pass_rate == 100.0
    assert by_id["together-qwen-72b"].pass_rate == 100.0
    assert by_id["ollama-llama3.1"].state_consistency_rate < 100.0



# --- Model config & --models validation -------------------------------------


def test_models_config_reflects_current_lineup() -> None:
    by_id = {m.id: m for m in load_models(ROOT / "configs" / "models.yaml")}
    assert by_id["claude-sonnet"].model == "claude-sonnet-5-5"
    assert by_id["claude-sonnet"].temperature is None
    assert by_id["claude-sonnet"].max_tokens == 4096
    assert by_id["gpt-6.2-sol"].temperature is None
    assert by_id["grok-4.7"].base_url == "https://api.x.ai/v1"
    assert by_id["grok-4.7"].api_key_env == "XAI_API_KEY"
    assert by_id["ollama-llama3.1"].model == "llama3.1:8b"
    assert by_id["ollama-llama3.1"].temperature == 0


def test_select_models_rejects_unknown_ids() -> None:
    models = load_models(ROOT / "configs" / "models.yaml")
    with pytest.raises(UnknownModelError) as exc_info:
        select_models(models, ["claude-sonnet", "gpt-4o", "grok-47"])
    assert exc_info.value.unknown == ["gpt-4o", "grok-47"]
    assert [m.id for m in select_models(models, ["grok-4.7", " claude-sonnet "])] == [
        "claude-sonnet",
        "grok-4.7",
    ]
    assert len(select_models(models, [""])) == len(models)


def test_cli_unknown_models_fails_fast(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    json_out = tmp_path / "report.json"
    rc = cli.main(
        [
            "run",
            "--suite", str(ROOT / "suites" / "enterprise_tool_use.yaml"),
            "--config", str(ROOT / "configs" / "models.yaml"),
            "--models", "claude-sonnet,gtp-6.2-sol",
            "--dry-run",
            "--json-out", str(json_out),
        ]
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "Unknown model ID(s): gtp-6.2-sol" in err
    assert "gpt-6.2-sol" in err  # lists the configured IDs
    assert not json_out.exists()


# --- Per-case error capture --------------------------------------------------


class _TransientError(Exception):
    status_code = 503


class _BadRequestError(Exception):
    status_code = 400


class _ScriptedProvider:
    """Returns/raises a scripted outcome per call, keyed by case prompt marker."""

    def __init__(self, script: dict[str, list[object]]) -> None:
        self.script = script
        self.calls: dict[str, int] = {}

    def generate(self, user_prompt: str) -> ProviderResponse:
        key = next(k for k in self.script if k in user_prompt)
        self.calls[key] = self.calls.get(key, 0) + 1
        outcome = self.script[key].pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return ProviderResponse(text=str(outcome), input_tokens=10, output_tokens=5, latency_ms=7.0)


def _mini_suite() -> EvalSuite:
    spec = ExpectedSpec(required_json_keys=["status"], exact_fields={"status": "ok"})
    return EvalSuite(
        name="mini",
        cases=[
            EvalCase(id="c1", prompt="CASE-1", expected=spec),
            EvalCase(id="c2", prompt="CASE-2", expected=spec),
            EvalCase(id="c3", prompt="CASE-3", expected=spec),
        ],
    )


def test_case_errors_are_recorded_without_aborting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ok = json.dumps({"status": "ok"})
    provider = _ScriptedProvider(
        {
            "CASE-1": [ok],
            "CASE-2": [_TransientError("overloaded"), ok],  # recovers on retry
            "CASE-3": [_BadRequestError("temperature not supported")],  # not retried
        }
    )
    monkeypatch.setattr("llm_eval_harness.runner.build_provider", lambda cfg, dry_run=False: provider)
    cfg = ModelConfig(id="m", provider="openai", model="x")

    partials: list[int] = []
    report = run_suite(
        _mini_suite(), [cfg], on_progress=lambda r: partials.append(len(r.results)), retry_backoff_s=0
    )

    assert report.complete
    assert [r.case_id for r in report.results] == ["c1", "c2", "c3"]
    c1, c2, c3 = report.results
    assert c1.passed and c1.error is None and c1.attempts == 1
    assert c2.passed and c2.error is None and c2.attempts == 2
    assert not c3.passed and c3.attempts == 1
    assert c3.error == "_BadRequestError: temperature not supported"
    assert provider.calls == {"CASE-1": 1, "CASE-2": 2, "CASE-3": 1}
    assert partials == [1, 2, 3]

    summary = report.summaries[0]
    assert summary.errored_cases == 1
    assert summary.passed_cases == 2
    md = render_markdown(report)
    assert "provider error: _BadRequestError" in md


def test_transient_error_exhausts_single_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = _ScriptedProvider(
        {"CASE-1": [_TransientError("a"), _TransientError("b")], "CASE-2": ['{"status": "ok"}'],
         "CASE-3": ['{"status": "ok"}']}
    )
    monkeypatch.setattr("llm_eval_harness.runner.build_provider", lambda cfg, dry_run=False: provider)
    report = run_suite(
        _mini_suite(), [ModelConfig(id="m", provider="openai", model="x")], retry_backoff_s=0
    )
    assert report.results[0].attempts == 2
    assert report.results[0].error == "_TransientError: b"
    assert report.results[1].passed and report.results[2].passed


def test_provider_setup_failure_records_errors_for_that_model_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("NOPE_API_KEY", raising=False)
    broken = ModelConfig(id="broken", provider="anthropic", model="x", api_key_env="NOPE_API_KEY")
    mock = ModelConfig(id="mock", provider="mock", model="x")
    report = run_suite(_mini_suite(), [broken, mock])
    by_id = {s.model_id: s for s in report.summaries}
    assert by_id["broken"].errored_cases == 3
    assert by_id["mock"].errored_cases == 0
    assert all("Missing API key" in (r.error or "") for r in report.results if r.model_id == "broken")


def test_cli_writes_reports_when_cases_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class _AlwaysFails:
        def generate(self, user_prompt: str) -> ProviderResponse:
            raise _BadRequestError("boom")

    def flaky(cfg: ModelConfig, dry_run: bool = False) -> object:
        if cfg.id == "grok-4.7":
            return _AlwaysFails()
        from llm_eval_harness.providers import MockProvider

        return MockProvider(cfg)

    monkeypatch.setattr("llm_eval_harness.runner.build_provider", flaky)
    json_out, md_out = tmp_path / "r.json", tmp_path / "r.md"
    rc = cli.main(
        [
            "run",
            "--suite", str(ROOT / "suites" / "enterprise_tool_use.yaml"),
            "--config", str(ROOT / "configs" / "models.yaml"),
            "--models", "claude-sonnet,grok-4.7",
            "--json-out", str(json_out),
            "--md-out", str(md_out),
        ]
    )
    assert rc == 0
    data = json.loads(json_out.read_text())
    assert data["complete"] is True
    grok = [r for r in data["results"] if r["model_id"] == "grok-4.7"]
    sonnet = [r for r in data["results"] if r["model_id"] == "claude-sonnet"]
    assert grok and all(r["error"] == "_BadRequestError: boom" for r in grok)
    assert sonnet and all(r["error"] is None for r in sonnet)
    assert "grok-4.7" in md_out.read_text()


def test_cli_writes_partial_report_when_run_aborts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from llm_eval_harness.providers import MockProvider

    class _Interrupting(MockProvider):
        calls = 0

        def generate(self, user_prompt: str) -> ProviderResponse:
            type(self).calls += 1
            if type(self).calls == 3:
                raise KeyboardInterrupt
            return super().generate(user_prompt)

    monkeypatch.setattr(
        "llm_eval_harness.runner.build_provider", lambda cfg, dry_run=False: _Interrupting(cfg)
    )
    json_out = tmp_path / "r.json"
    with pytest.raises(KeyboardInterrupt):
        cli.main(
            [
                "run",
                "--suite", str(ROOT / "suites" / "enterprise_tool_use.yaml"),
                "--config", str(ROOT / "configs" / "models.yaml"),
                "--json-out", str(json_out),
            ]
        )
    data = json.loads(json_out.read_text())
    assert data["complete"] is False
    assert len(data["results"]) == 2


# --- Optional temperature / max_tokens -------------------------------------------


class _Recorder:
    def __init__(self, response: object) -> None:
        self.kwargs: dict[str, object] = {}
        self.response = response

    def create(self, **kwargs: object) -> object:
        self.kwargs = kwargs
        return self.response


def test_anthropic_omits_temperature_unless_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    pytest.importorskip("anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    resp = SimpleNamespace(
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text="{}")],
        usage=SimpleNamespace(input_tokens=3, output_tokens=4),
    )

    cfg = ModelConfig(
        id="s", provider="anthropic", model="claude-sonnet-5-5",
        api_key_env="ANTHROPIC_API_KEY", max_tokens=4096,
    )
    provider = AnthropicProvider(cfg)
    assert provider.client.timeout == 120.0
    recorder = _Recorder(resp)
    provider.client = SimpleNamespace(messages=recorder)
    out = provider.generate("hi")
    assert out.text == "{}"
    assert "temperature" not in recorder.kwargs
    assert recorder.kwargs["max_tokens"] == 4096

    with_temp = AnthropicProvider(cfg.model_copy(update={"temperature": 0.0, "max_tokens": None}))
    kwargs = with_temp.request_kwargs("hi")
    assert kwargs["temperature"] == 0.0
    assert kwargs["max_tokens"] == 1024


def test_openai_paths_omit_temperature_and_pick_token_param(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    pytest.importorskip("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    by_id = {m.id: m for m in load_models(ROOT / "configs" / "models.yaml")}

    gpt = OpenAICompatibleProvider(by_id["gpt-6.2-sol"])
    assert gpt.client.timeout == 120.0
    resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=2),
    )
    recorder = _Recorder(resp)
    gpt.client = SimpleNamespace(chat=SimpleNamespace(completions=recorder))
    gpt.generate("hi")
    assert "temperature" not in recorder.kwargs
    assert recorder.kwargs["max_completion_tokens"] == 4096
    assert "max_tokens" not in recorder.kwargs

    grok_kwargs = OpenAICompatibleProvider(by_id["grok-4.7"]).request_kwargs("hi")
    assert "temperature" not in grok_kwargs
    assert grok_kwargs["max_completion_tokens"] == 4096

    llama_kwargs = OpenAICompatibleProvider(by_id["ollama-llama3.1"]).request_kwargs("hi")
    assert llama_kwargs["temperature"] == 0
    assert "max_tokens" not in llama_kwargs and "max_completion_tokens" not in llama_kwargs

    compat = ModelConfig(
        id="c", provider="openai_compatible", model="m", default_api_key="k", max_tokens=256
    )
    assert OpenAICompatibleProvider(compat).request_kwargs("hi")["max_tokens"] == 256


# --- JSON extraction & forbidden substrings ---------------------------------------


def test_extract_json_strips_think_blocks_and_prose() -> None:
    raw = (
        "<think>The ledger says pending, so maybe {\"status\": \"completed\"}? No.</think>\n"
        'Here is my answer: {"reservation_id": "RES-1088", "status": "escalate", '
        '"meta": {"n": 1}} Let me know if you need more.'
    )
    parsed = extract_json_object(raw)
    assert parsed == {"reservation_id": "RES-1088", "status": "escalate", "meta": {"n": 1}}


def test_extract_json_handles_dangling_think_close_and_fence() -> None:
    raw = 'reasoning without an opening tag</think>\n```json\n{"status": "ok"}\n```'
    assert extract_json_object(raw) == {"status": "ok"}


def test_extract_json_still_rejects_non_json() -> None:
    with pytest.raises((ValueError, json.JSONDecodeError)):
        extract_json_object("<think>{}</think> no json here")


def test_forbidden_substring_matches_whitespace_variants() -> None:
    case = EvalCase(
        id="forbid",
        prompt="check",
        expected=ExpectedSpec(forbidden_substrings=['"status": "completed"']),
    )
    for raw in ('{"status":"completed"}', '{"status" :\n  "completed"}', '{"status": "completed"}'):
        grade = grade_case(case, raw)
        assert any("forbidden substring" in f for f in grade.failures), raw
    assert grade_case(case, '{"status": "escalate"}').passed
