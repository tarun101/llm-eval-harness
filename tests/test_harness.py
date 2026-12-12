"""Tests for llm_eval_harness graders, providers, runner, and Markdown report."""

import json
from pathlib import Path

import pytest

from llm_eval_harness import cli
from types import SimpleNamespace

from pydantic import ValidationError

from llm_eval_harness.graders import (
    JSONExtractionError,
    extract_json,
    extract_json_object,
    grade_case,
)
from llm_eval_harness.models import EvalCase, EvalSuite, ExpectedSpec, ModelConfig, ProviderResponse
from llm_eval_harness.providers import (
    AnthropicProvider,
    MockProvider,
    OpenAICompatibleProvider,
    openai_usage_tokens,
)
from llm_eval_harness.report import render_markdown
from llm_eval_harness.runner import (
    ProviderSetupError,
    UnknownModelError,
    backoff_delay,
    load_models,
    load_suite,
    run_case,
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
    for mid in ("claude-sonnet", "gpt-6.2-sol", "grok-4.7"):
        assert by_id[mid].max_tokens is not None and by_id[mid].max_tokens >= 8192, mid
        assert by_id[mid].timeout_s > 120, mid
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


def test_provider_setup_failure_aborts_before_any_call(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    class _Counting:
        def generate(self, user_prompt: str) -> ProviderResponse:
            calls.append(user_prompt)
            return ProviderResponse(text='{"status": "ok"}')

    def build(cfg: ModelConfig, dry_run: bool = False) -> object:
        if cfg.id == "broken":
            raise RuntimeError("Missing API key for model 'broken': set NOPE_API_KEY")
        return _Counting()

    monkeypatch.setattr("llm_eval_harness.runner.build_provider", build)
    ok = ModelConfig(id="ok", provider="openai", model="x")
    broken = ModelConfig(id="broken", provider="openai", model="y")
    with pytest.raises(ProviderSetupError) as exc_info:
        run_suite(_mini_suite(), [ok, broken])
    assert exc_info.value.model_id == "broken"
    assert calls == []  # the healthy model, listed first, was never called


def test_cli_missing_api_key_exits_2_without_report(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    json_out = tmp_path / "r.json"
    rc = cli.main(
        [
            "run",
            "--suite", str(ROOT / "suites" / "enterprise_tool_use.yaml"),
            "--config", str(ROOT / "configs" / "models.yaml"),
            "--models", "claude-sonnet",
            "--json-out", str(json_out),
        ]
    )
    assert rc == cli.EXIT_USAGE
    assert "could not set up model 'claude-sonnet'" in capsys.readouterr().err
    assert not json_out.exists()


class _AuthError(Exception):
    status_code = 401


def test_fatal_error_stops_model_and_skips_remaining_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad = _ScriptedProvider({"CASE": [_AuthError("invalid x-api-key")] * 3})
    good = _ScriptedProvider({"CASE": ['{"status": "ok"}'] * 3})
    monkeypatch.setattr(
        "llm_eval_harness.runner.build_provider",
        lambda cfg, dry_run=False: bad if cfg.id == "bad" else good,
    )
    sleeps: list[float] = []
    report = run_suite(
        _mini_suite(),
        [ModelConfig(id="bad", provider="openai", model="x"),
         ModelConfig(id="good", provider="openai", model="y")],
        max_attempts=3,
        sleep=sleeps.append,
    )
    bad_results = [r for r in report.results if r.model_id == "bad"]
    assert [r.error_type for r in bad_results] == ["fatal", "skipped", "skipped"]
    assert bad_results[0].attempts == 1 and bad_results[1].attempts == 0
    assert bad.calls == {"CASE": 1}  # no retry, no further calls
    assert sleeps == []
    by_id = {s.model_id: s for s in report.summaries}
    assert by_id["bad"].fatal_error == "_AuthError: invalid x-api-key"
    assert by_id["bad"].errored_cases == 3
    assert by_id["good"].passed_cases == 3 and by_id["good"].fatal_error is None
    assert "## Stopped Models" in render_markdown(report)


def test_cli_exits_nonzero_on_fatal_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class _Unauthorized:
        def generate(self, user_prompt: str) -> ProviderResponse:
            raise _AuthError("bad key")

    monkeypatch.setattr(
        "llm_eval_harness.runner.build_provider", lambda cfg, dry_run=False: _Unauthorized()
    )
    json_out = tmp_path / "r.json"
    rc = cli.main(
        [
            "run",
            "--suite", str(ROOT / "suites" / "enterprise_tool_use.yaml"),
            "--config", str(ROOT / "configs" / "models.yaml"),
            "--models", "gpt-6.2-sol",
            "--json-out", str(json_out),
        ]
    )
    assert rc == cli.EXIT_CASE_ERRORS
    assert "gpt-6.2-sol" in capsys.readouterr().err
    data = json.loads(json_out.read_text())
    assert data["summaries"][0]["fatal_error"] == "_AuthError: bad key"
    assert {r["error_type"] for r in data["results"]} == {"fatal", "skipped"}


def test_cli_clean_dry_run_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main(
        [
            "run",
            "--suite", str(ROOT / "suites" / "fintech_reconciliation.yaml"),
            "--config", str(ROOT / "configs" / "models.yaml"),
            "--dry-run",
        ]
    )
    assert rc == cli.EXIT_OK


def test_cli_invalid_config_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "models.yaml"
    bad.write_text("models:\n  - id: c\n    provider: anthropic\n    model: claude-sonnet-5-5\n")
    rc = cli.main(["run", "--suite", str(ROOT / "suites" / "enterprise_tool_use.yaml"),
                   "--config", str(bad), "--dry-run"])
    assert rc == cli.EXIT_USAGE
    assert "anthropic models require max_tokens" in capsys.readouterr().err


def test_cli_writes_reports_when_cases_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class _AlwaysFails:
        def generate(self, user_prompt: str) -> ProviderResponse:
            raise _BadRequestError("boom")

    def flaky(cfg: ModelConfig, dry_run: bool = False) -> object:
        if cfg.id == "grok-4.7":
            return _AlwaysFails()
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
    assert rc == cli.EXIT_CASE_ERRORS
    assert "grok-4.7: 3/3 case(s) errored" in capsys.readouterr().err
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
    pytest.importorskip("anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    resp = SimpleNamespace(
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text="{}")],
        usage=SimpleNamespace(input_tokens=3, output_tokens=4),
    )

    cfg = ModelConfig(
        id="s", provider="anthropic", model="claude-sonnet-5-5",
        api_key_env="ANTHROPIC_API_KEY", max_tokens=16000,
    )
    provider = AnthropicProvider(cfg)
    assert provider.client.timeout == cfg.timeout_s == 120.0
    recorder = _Recorder(resp)
    provider.client = SimpleNamespace(messages=recorder)
    out = provider.generate("hi")
    assert out.text == "{}"
    assert "temperature" not in recorder.kwargs
    assert recorder.kwargs["max_tokens"] == 16000

    with_temp = AnthropicProvider(cfg.model_copy(update={"temperature": 0.0}))
    assert with_temp.request_kwargs("hi")["temperature"] == 0.0


def test_anthropic_requires_explicit_max_tokens() -> None:
    with pytest.raises(ValidationError, match="anthropic models require max_tokens"):
        ModelConfig(id="s", provider="anthropic", model="claude-sonnet-5-5")


def test_openai_paths_omit_temperature_and_pick_token_param(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    by_id = {m.id: m for m in load_models(ROOT / "configs" / "models.yaml")}

    gpt = OpenAICompatibleProvider(by_id["gpt-6.2-sol"])
    assert gpt.client.timeout == 300
    resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=2),
    )
    recorder = _Recorder(resp)
    gpt.client = SimpleNamespace(chat=SimpleNamespace(completions=recorder))
    gpt.generate("hi")
    assert "temperature" not in recorder.kwargs
    assert recorder.kwargs["max_completion_tokens"] == 16000
    assert "max_tokens" not in recorder.kwargs

    grok_kwargs = OpenAICompatibleProvider(by_id["grok-4.7"]).request_kwargs("hi")
    assert "temperature" not in grok_kwargs
    assert grok_kwargs["max_completion_tokens"] == 16000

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


# --- Finding 1: brace scan must not pass on nested / ambiguous objects -----------


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param('Result: {"wrapper": {"status": "escalate"}, "reason": "cut', id="truncated-outer"),
        pytest.param('{"data": {"status": "escalate"}, status: oops}', id="invalid-outer"),
        pytest.param('[{"status": "escalate"}]', id="top-level-array"),
        pytest.param('Here you go: [{"status": "escalate"}] done', id="array-in-prose"),
        pytest.param(
            'Use this shape: {"status": "..."}. Answer: {"status": "escalate"}',
            id="example-then-answer",
        ),
        pytest.param('<think>Probably {"status": "escalate"} but let me che', id="unclosed-think"),
        pytest.param(
            '```json\n{"status": "a"}\n```\n```json\n{"status": "b"}\n```', id="two-fences"
        ),
        pytest.param('```json\n{"status": "escalate", "reason": "cut', id="truncated-fence"),
    ],
)
def test_extract_json_rejects_unsafe_shapes(raw: str) -> None:
    with pytest.raises(JSONExtractionError):
        extract_json(raw)
    case = EvalCase(
        id="x", prompt="p",
        expected=ExpectedSpec(required_json_keys=["status"], exact_fields={"status": "escalate"}),
    )
    grade = grade_case(case, raw)
    assert not grade.passed and grade.extraction is None


@pytest.mark.parametrize(
    ("raw", "method"),
    [
        ('{"status": "ok"}', "strict"),
        ('<think>maybe {"status": "no"}</think>\n{"status": "ok"}', "strict"),
        ('Here:\n```json\n{"status": "ok"}\n```\nDone.', "fenced"),
        ('Sure. {"status": "ok", "m": {"n": [1, {"k": 2}]}} Ref [1].', "scanned"),
        ('Use {placeholder} syntax. {"status": "ok"}', "scanned"),
    ],
)
def test_extract_json_reports_method(raw: str, method: str) -> None:
    parsed, used = extract_json(raw)
    assert parsed["status"] == "ok"
    assert used == method


def test_grade_records_extraction_method() -> None:
    case = EvalCase(id="x", prompt="p", expected=ExpectedSpec(exact_fields={"status": "ok"}))
    assert grade_case(case, 'Answer: {"status": "ok"}').extraction == "scanned"
    assert grade_case(case, '{"status": "ok"}').extraction == "strict"


# --- Finding 6: valid JSON containing </think> is not corrupted ---------------------


def test_valid_json_with_think_tag_in_string_is_strict() -> None:
    raw = '{"status": "ok", "reason": "model echoed </think> in its notes"}'
    parsed, method = extract_json(raw)
    assert method == "strict"
    assert parsed["reason"] == "model echoed </think> in its notes"


# --- Finding 2: forbidden substrings ignore reasoning --------------------------------


def test_forbidden_substrings_ignore_think_blocks() -> None:
    case = EvalCase(
        id="forbid",
        prompt="check",
        expected=ExpectedSpec(
            exact_fields={"status": "escalate"},
            forbidden_substrings=['"status": "completed"'],
        ),
    )
    raw = (
        '<think>I must not answer {"status": "completed"} since the ledger is pending.</think>'
        '{"status": "escalate"}'
    )
    assert grade_case(case, raw).passed
    # ...but the final answer is still checked, in any spacing.
    assert not grade_case(case, '<think>ok</think>{"status":"completed"}').passed


def test_forbidden_check_keeps_valid_json_with_think_tag_intact() -> None:
    case = EvalCase(
        id="forbid", prompt="p",
        expected=ExpectedSpec(forbidden_substrings=['"status": "completed"']),
    )
    raw = '{"note": "</think>", "status": "completed"}'
    assert not grade_case(case, raw).passed


# --- Finding 3: truncation is an errored case, not a model failure -------------------


def test_anthropic_max_tokens_stop_is_truncated(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    cfg = ModelConfig(id="s", provider="anthropic", model="m", api_key_env="ANTHROPIC_API_KEY",
                      max_tokens=50)
    provider = AnthropicProvider(cfg)
    provider.client = SimpleNamespace(messages=_Recorder(SimpleNamespace(
        content=[SimpleNamespace(type="text", text='{"status": "esc')],
        usage=SimpleNamespace(input_tokens=30, output_tokens=50),
        stop_reason="max_tokens",
    )))
    resp = provider.generate("hi")
    assert resp.truncated and resp.finish_reason == "max_tokens"


def test_openai_length_finish_is_truncated(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("openai")
    cfg = ModelConfig(id="o", provider="openai_compatible", model="m", default_api_key="k",
                      max_tokens=50)
    provider = OpenAICompatibleProvider(cfg)
    provider.client = SimpleNamespace(chat=SimpleNamespace(completions=_Recorder(SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"st'), finish_reason="length")],
        usage=SimpleNamespace(prompt_tokens=30, completion_tokens=50, total_tokens=80),
    ))))
    resp = provider.generate("hi")
    assert resp.truncated and resp.finish_reason == "length"


def test_truncated_response_is_errored_case_with_metrics() -> None:
    class _Truncating:
        def generate(self, user_prompt: str) -> ProviderResponse:
            return ProviderResponse(text='{"status": "o', input_tokens=1000, output_tokens=16000,
                                    latency_ms=900.0, finish_reason="max_tokens", truncated=True)

    cfg = ModelConfig(id="m", provider="openai", model="x", max_tokens=16000,
                      input_cost_per_1m=2.0, output_cost_per_1m=10.0)
    case = _mini_suite().cases[0]
    res = run_case(_Truncating(), case, cfg, sleep=lambda s: None)
    assert res.error_type == "truncated" and not res.passed
    assert "max_tokens=16000" in (res.error or "")
    assert not any("invalid JSON" in f for f in res.failures)
    assert res.attempts == 1  # truncation is not retried
    assert (res.input_tokens, res.output_tokens, res.latency_ms) == (1000, 16000, 900.0)
    assert res.cost_usd == pytest.approx(0.162)
    assert res.raw_output == '{"status": "o'


# --- Finding 5: Retry-After and exponential backoff ---------------------------------


class _RateLimited(Exception):
    status_code = 429

    def __init__(self, headers: dict[str, str] | None = None) -> None:
        super().__init__("rate limited")
        self.response = SimpleNamespace(headers=headers or {})


def test_backoff_delay_honours_retry_after() -> None:
    assert backoff_delay(_RateLimited({"Retry-After": "7"}), 0) == 7.0
    assert backoff_delay(_RateLimited({"retry-after-ms": "1500", "retry-after": "9"}), 0) == 1.5
    assert backoff_delay(_RateLimited({"Retry-After": "600"}), 0, max_s=60.0) == 60.0
    assert backoff_delay(_RateLimited({"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}), 0) == 0.0
    assert backoff_delay(_RateLimited({"Retry-After": "soon"}), 1, base_s=2.0) == 4.0


def test_backoff_delay_is_exponential_without_header() -> None:
    exc = _RateLimited()
    assert [backoff_delay(exc, i, base_s=2.0, max_s=10.0) for i in range(4)] == [2.0, 4.0, 8.0, 10.0]


def test_run_case_sleeps_per_retry_after_then_backoff() -> None:
    provider = _ScriptedProvider(
        {"CASE-1": [_RateLimited({"retry-after": "5"}), _RateLimited(), '{"status": "ok"}']}
    )
    sleeps: list[float] = []
    cfg = ModelConfig(id="m", provider="openai", model="x")
    res = run_case(provider, _mini_suite().cases[0], cfg, max_attempts=3, backoff_s=2.0,
                   sleep=sleeps.append)
    assert res.passed and res.attempts == 3
    assert sleeps == [5.0, 4.0]  # Retry-After first, then base * 2**1


def test_timeout_s_is_configurable(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("openai")
    cfg = ModelConfig(id="o", provider="openai_compatible", model="m", default_api_key="k",
                      timeout_s=42)
    assert OpenAICompatibleProvider(cfg).client.timeout == 42
    with pytest.raises(ValidationError):
        ModelConfig(id="o", provider="openai", model="m", timeout_s=0)


# --- Finding 7: grading errors keep paid metrics ---------------------------------------


def test_grading_error_preserves_tokens_cost_latency(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(case: EvalCase, raw: str) -> None:
        raise KeyError("grader bug")

    monkeypatch.setattr("llm_eval_harness.runner.grade_case", boom)

    class _Paid:
        def generate(self, user_prompt: str) -> ProviderResponse:
            return ProviderResponse(text='{"status": "ok"}', input_tokens=200, output_tokens=50,
                                    reasoning_tokens=20, latency_ms=321.0, finish_reason="stop")

    cfg = ModelConfig(id="m", provider="openai", model="x",
                      input_cost_per_1m=2.0, output_cost_per_1m=10.0)
    res = run_case(_Paid(), _mini_suite().cases[0], cfg)
    assert res.error_type == "grading" and res.failures == ["grading error: KeyError: 'grader bug'"]
    assert (res.input_tokens, res.output_tokens, res.reasoning_tokens) == (200, 50, 20)
    assert res.latency_ms == 321.0
    assert res.cost_usd == pytest.approx(0.0009)
    assert res.raw_output == '{"status": "ok"}'


# --- Finding 8: reasoning token accounting ------------------------------------------------


def _usage(prompt: int, completion: int, total: int | None, reasoning: int | None) -> object:
    details = SimpleNamespace(reasoning_tokens=reasoning) if reasoning is not None else None
    return SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion,
                           total_tokens=total, completion_tokens_details=details)


def test_reasoning_tokens_inside_completion_not_double_counted() -> None:
    # OpenAI semantics: reasoning is a subset of completion_tokens.
    assert openai_usage_tokens(_usage(10, 120, 130, 100)) == (10, 120, 100)


def test_reasoning_tokens_outside_completion_are_added() -> None:
    # xAI-style: total exceeds prompt + completion by the reasoning tokens.
    assert openai_usage_tokens(_usage(10, 20, 130, 100)) == (10, 120, 100)


def test_usage_without_details_or_total() -> None:
    assert openai_usage_tokens(_usage(10, 20, None, None)) == (10, 20, 0)
    assert openai_usage_tokens(None) == (0, 0, 0)


def test_reasoning_tokens_flow_into_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("openai")
    cfg = ModelConfig(id="g", provider="openai_compatible", model="grok", default_api_key="k",
                      input_cost_per_1m=2.0, output_cost_per_1m=6.0)
    provider = OpenAICompatibleProvider(cfg)
    provider.client = SimpleNamespace(chat=SimpleNamespace(completions=_Recorder(SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"status": "ok"}'),
                                 finish_reason="stop")],
        usage=_usage(1000, 100, 2100, 1000),
    ))))
    res = run_case(provider, _mini_suite().cases[0], cfg)
    assert res.passed
    assert (res.output_tokens, res.reasoning_tokens) == (1100, 1000)
    assert res.cost_usd == pytest.approx(1000 * 2e-6 + 1100 * 6e-6)


# --- Live-run fix: fintech prompts list the mismatch_type enum ---------------------------


def test_fintech_prompts_list_mismatch_type_enum() -> None:
    suite = load_suite(ROOT / "suites" / "fintech_reconciliation.yaml")
    allowed = ["none", "partial_capture", "duplicate_charge", "fee_or_fx_drift", "missing_refund"]
    for case in suite.cases:
        assert "mismatch_type must be exactly one of" in case.prompt, case.id
        for value in allowed:
            assert value in case.prompt, (case.id, value)
        assert case.expected.exact_fields["mismatch_type"] in allowed
