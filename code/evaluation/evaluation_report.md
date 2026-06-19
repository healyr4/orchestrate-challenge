# Evaluation Report

> Numbers below are populated from a real run: `code/evaluation/artifacts/metrics.json`
> (accuracy / F1 / confusion) and `code/.telemetry/eval_telemetry.jsonl` (calls / tokens /
> latency / cost). Until a run on a billed Anthropic API key is done, values read **TBD**.

## Method

- One structured VLM call per claim (`claude-opus-4-8`, fixed for sample and test). The model
  extracts per-image observations and independently assesses each explicit claimant subclaim.
- The **same** response per claim is serialized two ways and scored against the labels:
  - **vlm_only** — direct from the model (ESM shortcut, unvalidated supporting IDs, naive
    valid_image, model-only risk flags).
  - **rules** — the deterministic layer (independent evidence-requirement matching, supporting-ID
    validation, set-level valid_image, history/reuse/injection risk flags).
- Metrics: per-field exact-match accuracy, risk-flag micro-F1, and a claim-status confusion
  matrix. Errors are itemised in `error_analysis.csv` (expected vs raw-VLM vs final-rules value,
  the applied rule, and image ids).

## Results on `sample_claims.csv` (n = 20)

| Field | vlm_only | rules |
|---|---|---|
| claim_status | TBD | TBD |
| evidence_standard_met | TBD | TBD |
| valid_image | TBD | TBD |
| issue_type | TBD | TBD |
| object_part | TBD | TBD |
| severity | TBD | TBD |
| risk_flags (F1) | TBD | TBD |

Claim-status confusion matrix (rules): **TBD** (see `metrics.json`).

### What the deterministic rules add (vlm_only → rules)
- TBD — summarise the deltas (expected: evidence_standard_met via requirement matching,
  risk-flag recall from history/reuse/injection, supporting-ID validity, valid_image semantics).

### Error analysis
- TBD — top recurring miss patterns from `error_analysis.csv` and any prompt/rule follow-ups.

## Operational analysis

Source: `code/.telemetry/eval_telemetry.jsonl` (sample) and `run_telemetry.jsonl` (test).

| Metric | Sample (20) | Test (44) |
|---|---|---|
| Model calls (API / cached) | TBD | TBD |
| Input tokens (incl. cache read/write) | TBD | TBD |
| Output tokens | TBD | TBD |
| Images processed | TBD | TBD |
| Mean / total latency (s) | TBD | TBD |
| Estimated cost (USD) | TBD | TBD |

Pricing assumptions: `claude-opus-4-8` at $5 / $25 per 1M input / output tokens; cache writes at
the 5-minute rate, cache reads at ~0.1× input (see `orchestrate/config.PRICING_USD_PER_MTOK`).

### TPM / RPM, caching, retry, batching
- **Caching:** the static system prompt is sent with `cache_control: ephemeral` (cached across
  claims); an on-disk response cache keyed by all result-affecting inputs makes re-runs free and
  deterministic. Verify cache hits via the `cache_read_input_tokens` column in telemetry.
- **Retry:** transient failures only (429/529, 5xx, connection/timeout) with bounded jittered
  exponential backoff; 4xx / auth / validation are not retried. One claim's failure yields a safe
  fallback row, never aborting the batch.
- **Rate limits:** processing is sequential (well within typical TPM/RPM for 20–44 claims). For
  larger sets, the Message Batches API (50% cost) or bounded concurrency would be the next step.
- **Image cost:** images dominate input tokens; counts and per-call usage are in the telemetry
  snapshot.
