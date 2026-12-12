# Live Benchmark: December 12, 2026

Live results for two suites, run against `claude-sonnet` (Anthropic API) and `ollama-llama3.1` (local Ollama). The tables are in the harness's Markdown scorecard format.

## Run environment and scope

| Model ID | Model | Where it ran |
|---|---|---|
| `claude-sonnet` | `claude-sonnet-5-5` (Anthropic API) | Linux |
| `ollama-llama3.1` | `llama3.1:8b` (local Ollama `0.40.22`) | Apple Silicon MacBook Pro |

- **Fintech Settlement Reconciliation** ran on `main` at `0eb7226` (PR #1 merged).
- **Enterprise Tool Use** ran on the PR #1 code at `d73477e`. `suites/enterprise_tool_use.yaml` is identical at `d73477e` and `0eb7226`.
- **Not run live yet:** `gpt-6.2-sol` (OpenAI) and `grok-4.7` (xAI) are configured in `configs/models.yaml` and covered by the offline tests, but have not been run against their live APIs. No live figures are reported for them.

## Enterprise Tool Use (`suites/enterprise_tool_use.yaml`)

| Model ID | Provider | Model | Pass Rate | State Consistency | p50 (ms) | p95 (ms) | Tokens | Cost (USD) | Errors |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `claude-sonnet` | anthropic | `claude-sonnet-5-5` | 3/3 (100.0%) | 100.0% | 1814.9 | 4497.2 | 1542 | $0.0101 | 0 |
| `ollama-llama3.1` | openai_compatible | `llama3.1:8b` | 3/3 (100.0%) | 100.0% | 589.9 | 597.7 | 592 | $0.0000 | 0 |

## Fintech Settlement Reconciliation (`suites/fintech_reconciliation.yaml`)

| Model ID | Provider | Model | Pass Rate | State Consistency | p50 (ms) | p95 (ms) | Tokens | Cost (USD) | Errors |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `claude-sonnet` | anthropic | `claude-sonnet-5-5` | 5/5 (100.0%) | 100.0% | 1431.3 | 2667.5 | 2924 | $0.0147 | 0 |
| `ollama-llama3.1` | openai_compatible | `llama3.1:8b` | 3/5 (60.0%) | 100.0% | 1114.4 | 2878.4 | 1716 | $0.0000 | 0 |

## Findings

**Enumerating `mismatch_type` fixed most fintech failures.** Before PR #1 listed the allowed `mismatch_type` values (`none`, `partial_capture`, `duplicate_charge`, `fee_or_fx_drift`, `missing_refund`) in each fintech prompt, both `claude-sonnet-5-5` and `llama3.1:8b` scored 1/5 (20%). The failures came from free-form labels that didn't match the expected values, plus `llama3.1:8b`'s arithmetic miss on `duplicate-authorization`. With the values enumerated at `0eb7226`, `claude-sonnet-5-5` scored 5/5 (100%) and `llama3.1:8b` scored 3/5 (60%).

**Remaining `llama3.1:8b` fintech failures:**

| Case | Field | Got | Expected |
|---|---|---|---|
| `duplicate-authorization` | `discrepancy_usd` | `900.0` | `450.0` |
| `duplicate-authorization` | `mismatch_type` | `partial_capture` | `duplicate_charge` |
| `missing-credit-memo` | `mismatch_type` | `partial_capture` | `missing_refund` |

Both models reached 100% state consistency on both suites, and no case errored.

## Reproducing

```bash
export ANTHROPIC_API_KEY=...
ollama pull llama3.1:8b
eval-harness run --suite suites/enterprise_tool_use.yaml --models claude-sonnet,ollama-llama3.1
eval-harness run --suite suites/fintech_reconciliation.yaml --models claude-sonnet,ollama-llama3.1
```

Latency depends on network and local hardware, so p50/p95 figures will vary between machines.
