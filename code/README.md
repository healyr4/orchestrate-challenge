# Multi-Modal Evidence Review — `code/`

Verifies damage claims (car / laptop / package) by judging submitted images against claimant
assertions and minimum evidence requirements. User history is applied only as downstream risk
context and never influences the visual verdict.

## Architecture (one VLM call per claim, deterministic Python aggregation)

```
claims.csv ─┐
            ▼
   pipeline.process_claim
     ├─ images.py        load + base64 + SHA-256 + perceptual hash (fail-soft, EXIF-normalized)
     ├─ prompts.py       static cacheable system prompt + per-claim user content (NO history)
     ├─ vlm.py           ONE structured messages.parse call → ClaimAnalysis
     │                   (full-input response cache, transient-only retry, usage metadata)
     ├─ aggregate.py     "rules" config: subclaim aggregation, independent evidence_standard_met
     │                   via evidence_requirements, set-level valid_image, risk-flag merge
     └─ serialize_vlm_only.py   "vlm_only" contrast config (minimal processing)
            ▼
        output.csv  (exactly 14 columns, atomic write, validated)
```

The model extracts per-image observations and independently assesses each explicit claimant
subclaim. Final claim-status aggregation, evidence-requirement evaluation, risk-flag merging,
validation, and CSV serialization are deterministic Python. See `DECISIONS.md` for the design
decisions and trade-offs.

## Setup

```bash
cd code
../.venv/bin/python -m pip install -e ".[dev]"   # installs deps from pyproject.toml
cp .env.example .env                              # then put your key in code/.env (git-ignored)
```

A **separately-billed Anthropic Console API key** is required for real runs (a Claude Max
subscription does not provide API credits). The key is read from `ANTHROPIC_API_KEY` (env or
`code/.env`) and is never printed, logged, or committed. Default model: `claude-opus-4-8`
(override with `ORCHESTRATE_MODEL`).

## Run

Produce predictions for the test set:

```bash
# from the repo root
python code/main.py                       # dataset/claims.csv -> ./output.csv
python code/main.py --limit 5             # quick subset
python code/main.py --no-cache            # ignore the on-disk response cache
```

Evaluate on the labelled sample (scores BOTH configurations on the same VLM responses):

```bash
python code/evaluation/main.py            # writes metrics + artifacts under code/evaluation/artifacts/
```

Outputs:
- `output.csv` — final predictions (repo root by default; `--output` to change).
- `code/evaluation/artifacts/` — `metrics.json`, `rules_predictions.csv`,
  `vlm_only_predictions.csv`, `error_analysis.csv`, and per-case `<case>.json` (raw structured
  response + both serializer outputs + rule traces; no chain-of-thought).
- `code/.telemetry/` — per-call token/latency/cost JSONL snapshots.

## Two-configuration evaluation

Both configs consume the **same** cached VLM response per claim:
- **vlm_only** — serialize directly from the model (ESM shortcut, unvalidated supporting IDs,
  naive valid_image, model-only risk flags).
- **rules** — the full deterministic layer (independent evidence-requirement matching, supporting-
  ID validation, set-level valid_image, history/reuse/injection risk flags).

`evaluation/main.py` reports per-field accuracy, risk-flag F1, and a claim-status confusion matrix
for each, isolating what the deterministic rules add.

## Testing

```bash
cd code && ../.venv/bin/python -m pytest -q
```

All tests are offline (the VLM client is mocked); no API key or network is needed.

## Operational analysis

See `evaluation/evaluation_report.md` (filled from `metrics.json` + the telemetry snapshots
after a real run): model calls, token usage, images processed, estimated cost, latency, and
TPM/RPM / caching / retry considerations.
