# llm-eval-harness

Enterprise POV evaluation harness comparing **Anthropic**, **OpenAI**, and **open-weight models** (via Ollama, vLLM, Together, Fireworks, or OpenRouter) on structured output, policy gating, and cross-system state consistency.

## Why This Exists

Customer POVs fail when teams only compare prose quality. Production enterprise agents fail on silent partial writes, schema drift, and unverified tool completions. This harness scores models side by side on:

1. **Structured JSON compliance** (required keys, exact field & numeric checks)
2. **Cross-system state certification** (verifying the model's claimed status agrees with simulated backend records, inspired by relational completion certification)
3. **POV economics** (p50/p95 latency, token usage, and cost per 1K runs across frontier and open-weight models)

## Live Results (December 12, 2026)

Full report: [`results/2026-12-12-live-benchmark.md`](results/2026-12-12-live-benchmark.md). `claude-sonnet` ran on the Anthropic API from Linux; `ollama-llama3.1` ran on local Ollama `0.40.22` on an Apple Silicon MacBook Pro. `gpt-6.2-sol` and `grok-4.7` are configured and covered by offline tests but **have not been run live yet**.

**Enterprise Tool Use** (`suites/enterprise_tool_use.yaml`, PR #1 code at `d73477e`; suite unchanged at `0eb7226`)

| Model ID | Provider | Model | Pass Rate | State Consistency | p50 (ms) | p95 (ms) | Tokens | Cost (USD) | Errors |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `claude-sonnet` | anthropic | `claude-sonnet-5-5` | 3/3 (100.0%) | 100.0% | 1814.9 | 4497.2 | 1542 | $0.0101 | 0 |
| `ollama-llama3.1` | openai_compatible | `llama3.1:8b` | 3/3 (100.0%) | 100.0% | 589.9 | 597.7 | 592 | $0.0000 | 0 |

**Fintech Settlement Reconciliation** (`suites/fintech_reconciliation.yaml`, `main` at `0eb7226`)

| Model ID | Provider | Model | Pass Rate | State Consistency | p50 (ms) | p95 (ms) | Tokens | Cost (USD) | Errors |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `claude-sonnet` | anthropic | `claude-sonnet-5-5` | 5/5 (100.0%) | 100.0% | 1431.3 | 2667.5 | 2924 | $0.0147 | 0 |
| `ollama-llama3.1` | openai_compatible | `llama3.1:8b` | 3/5 (60.0%) | 100.0% | 1114.4 | 2878.4 | 1716 | $0.0000 | 0 |

Before PR #1 enumerated the allowed `mismatch_type` values in the fintech prompts, both models scored 1/5 (20%) on fintech because of free-form labels (plus `llama3.1:8b`'s arithmetic miss on `duplicate-authorization`). With the values enumerated, `claude-sonnet-5-5` reached 5/5 and `llama3.1:8b` 3/5. `llama3.1:8b` still misses `duplicate-authorization` (`discrepancy_usd` 900.0 vs. 450.0, labeled `partial_capture` instead of `duplicate_charge`) and `missing-credit-memo` (labeled `partial_capture` instead of `missing_refund`).

## Architecture

```text
suites/*.yaml ──▶ EvalRunner ──┬── AnthropicProvider (Claude)
configs/models.yaml            ├── OpenAIProvider (GPT / o-series)
                               └── OpenAICompatibleProvider (Ollama / vLLM / Together / OpenRouter)
                                       │
                                       ▼
                                   Graders (Schema + Exact + Cross-System State)
                                       │
                                       ▼
                               Markdown POV Scorecard + JSON Report
```

## Quickstart

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"

# Run tests offline
pytest

# Dry-run POV comparison across all configured models (no API keys needed)
eval-harness run --suite suites/enterprise_tool_use.yaml --dry-run
eval-harness run --suite suites/fintech_reconciliation.yaml --dry-run

# Run live against Anthropic and local Ollama (the pair benchmarked on 2026-12-12)
export ANTHROPIC_API_KEY=...
ollama pull llama3.1:8b
eval-harness run --suite suites/fintech_reconciliation.yaml --models claude-sonnet,ollama-llama3.1

# OpenAI and xAI models are configured but have not been run live yet
export OPENAI_API_KEY=...
export XAI_API_KEY=...
eval-harness run --suite suites/fintech_reconciliation.yaml --models gpt-6.2-sol,grok-4.7
```

`--models` must name configured IDs; an unknown ID fails fast with the list of valid ones.

### Request settings and error handling

- `temperature` is sent only when a model config sets it. Leave it out for models that reject it: Claude Sonnet 5.5 returns 400. The `gpt-6.2-sol` and `grok-4.7` configs also omit it as a precaution for reasoning models; whether those APIs reject it has not been confirmed live.
- `max_tokens` caps output and is required for Anthropic models. It is sent as `max_tokens` to Anthropic, `max_completion_tokens` to OpenAI, and `max_tokens` to other OpenAI-compatible servers; override the field name per model with `max_tokens_param`. Reasoning models spend part of the cap thinking, so the bundled configs use 16000.
- `timeout_s` sets the per-request timeout (default 120s; the reasoning and local models use 300s).
- Transient errors (timeout, connection, 429, 5xx) are retried `--retries` times (default 1), waiting for the server's `Retry-After` when sent and otherwise backing off exponentially (2s, 4s, ...; capped at 60s).
- Errors are recorded on the case (`error` and `error_type` in the JSON, an `Errors` column in Markdown) instead of stopping the run. An output cut off at the token cap is an error (`truncated`), not a model failure. An auth, permission, or unknown-model error (401/403/404) stops that model and skips its remaining cases (`fatal` / `skipped`). Errored cases keep any tokens and cost already paid for.
- Every model's provider is built before any case runs, so a missing API key or SDK stops the run before any API call.
- `--json-out` / `--md-out` are rewritten after every case, so an interrupted run leaves a partial report (`"complete": false`).

### Grading

The grader looks for exactly one JSON object in the answer: the whole output (`strict`), a single fenced block (`fenced`), or a single object at bracket depth 0 in surrounding prose (`scanned`); the method is recorded as `extraction` on each case. `<think>` reasoning is ignored, top-level arrays and more than one candidate object fail, and `forbidden_substrings` are checked against the answer only, with whitespace normalized.

### Exit codes

`0`: every case ran and was graded. `1`: at least one case errored. `2`: usage, config, or provider setup error (no API calls made).

## Adding Open-Weight Models

Any OpenAI-compatible server works out of the box in `configs/models.yaml`:

- **Local (Ollama / vLLM / LM Studio):** set `provider: openai_compatible` and `base_url: http://localhost:11434/v1`
- **Hosted (Together / Fireworks / Groq / OpenRouter):** set `provider: openai_compatible`, `base_url`, and `api_key_env`
