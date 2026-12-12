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
- `max_tokens` caps output. It is sent as `max_tokens` to Anthropic, `max_completion_tokens` to OpenAI, and `max_tokens` to other OpenAI-compatible servers; override the field name per model with `max_tokens_param`.
- Provider calls time out after 120s. A transient error (timeout, connection, 429, 5xx) is retried once; anything still failing is recorded on that case (`error` in the JSON, an `Errors` column in Markdown) and the run continues.
- `--json-out` / `--md-out` are rewritten after every case, so an interrupted run leaves a partial report (`"complete": false`).

## Adding Open-Weight Models

Any OpenAI-compatible server works out of the box in `configs/models.yaml`:

- **Local (Ollama / vLLM / LM Studio):** set `provider: openai_compatible` and `base_url: http://localhost:11434/v1`
- **Hosted (Together / Fireworks / Groq / OpenRouter):** set `provider: openai_compatible`, `base_url`, and `api_key_env`
