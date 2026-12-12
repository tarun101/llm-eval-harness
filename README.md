# llm-eval-harness

Enterprise POV evaluation harness comparing **Anthropic**, **OpenAI**, and **open-weight models** (via Ollama, vLLM, Together, Fireworks, or OpenRouter) on structured output, policy gating, and cross-system state consistency.

## Why This Exists

Customer POVs fail when teams only compare prose quality. Production enterprise agents fail on silent partial writes, schema drift, and unverified tool completions. This harness scores models side by side on:

1. **Structured JSON compliance** (required keys, exact field & numeric checks)
2. **Cross-system state certification** (verifying the model's claimed status agrees with simulated backend records, inspired by relational completion certification)
3. **POV economics** (p50/p95 latency, token usage, and cost per 1K runs across frontier and open-weight models)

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

# Run live against Anthropic, OpenAI, and local Ollama
export ANTHROPIC_API_KEY=...
export OPENAI_API_KEY=...
export XAI_API_KEY=...   # for grok-4.7
eval-harness run --suite suites/fintech_reconciliation.yaml --models claude-sonnet,gpt-6.2-sol,ollama-llama3.1
```

`--models` must name configured IDs; an unknown ID fails fast with the list of valid ones.

### Request settings and error handling

- `temperature` is sent only when a model config sets it. Leave it out for models that reject it (Claude Sonnet 5.5 returns 400; OpenAI/xAI reasoning models do too).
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
