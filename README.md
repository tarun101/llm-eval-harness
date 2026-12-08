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
eval-harness run --suite suites/fintech_reconciliation.yaml --models claude-sonnet,gpt-4o,ollama-llama3.1
```

## Adding Open-Weight Models

Any OpenAI-compatible server works out of the box in `configs/models.yaml`:

- **Local (Ollama / vLLM / LM Studio):** set `provider: openai_compatible` and `base_url: http://localhost:11434/v1`
- **Hosted (Together / Fireworks / Groq / OpenRouter):** set `provider: openai_compatible`, `base_url`, and `api_key_env`
