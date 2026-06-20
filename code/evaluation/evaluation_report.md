# Evaluation Report

All numbers below are measured from real runs. This report separates three things that must not be
conflated:

1. **Labelled sample evaluation** — accuracy of the locked v3 solution on the 20 labelled sample claims.
2. **Final unseen production run** — operational metrics of the single published 44-claim run.
3. **Unseen-output distributions** — inspected **only after** inference, for integrity sanity; **not**
   used for any tuning or prediction change.

## Frozen facts (final submission)

| Fact | Value |
|---|---|
| Final solution commit | `cdc25dc` (fix: normalize unsupported and oversized images) |
| Hardening commit | `7ab42b8` (harden: fail closed and validate final output) |
| Locked v3 prompt commit | `3c0dc32` (tune: tighten identity and compatible-damage reasoning) |
| Final output rows | 44 |
| Final `output.csv` SHA-256 | `c6d530806abfe59db71e6739662e721fad39f38a7a68e61dbd52dc0c342bb808` |
| Strict publication validation | PASS |
| Final successful run | 36 cache hits, 8 live API calls |
| Errors / retries / warnings | 0 / 0 / 0 |
| Billed input / output / cache-write tokens | 34,123 / 3,762 / 6,405 |
| Live API latency | 57.75 s total, 7.22 s mean (over the 8 live calls) |
| Estimated final successful rerun cost | `$0.327114` |
| Final cache count | 111 |
| Temporary output remaining | none |

---

## 1. Labelled sample evaluation (locked v3, n = 20)

### Method
- One structured VLM call per claim (`claude-opus-4-8`, fixed for sample and test). The model extracts
  per-image observations and independently assesses each explicit claimant subclaim.
- The **same** cached response per claim is serialized two ways and scored against the labels:
  - **vlm_only** — directly from the model (ESM shortcut, unvalidated supporting IDs, naive
    valid_image, model-only risk flags).
  - **rules** — the deterministic layer (independent evidence-requirement matching, supporting-ID
    validation, set-level valid_image, history/reuse/injection risk flags). **This is the production
    serialization.**
- Metrics: per-field exact-match accuracy, risk-flag micro-P/R/F1 and exact-match, and a claim-status
  confusion matrix. Per-claim errors are itemised in `artifacts/error_analysis.csv`.

### Results — `rules` (production) config

| Field | Correct / 20 |
|---|---|
| claim_status | 15 |
| evidence_standard_met | 16 |
| issue_type | 9 |
| object_part | 19 |
| severity | 10 |
| valid_image | 19 |
| **Total scored fields** | **88 / 120** |

Risk flags: **exact-match 0.60**; micro **precision 0.724 / recall 0.724 / F1 0.724**.

Version progression (rules scored-field totals): v1 82/120 → v2 85/120 → **v3 88/120**; risk exact-match
0.55 → 0.50 → **0.60**. The v3 changes are general prompt rules (stronger affirmative-identity threshold;
compatible-damage / narrowed `severity_mismatch`) plus the v2 set (identity-vs-contradiction semantics,
duplicate-subclaim consolidation, missing-contents conservatism, multilingual handling, severity
calibration, and the deterministic manual-review change). See `DECISIONS.md` for rationale, retained
gains, and the limitations deliberately not pursued (to avoid sample overfitting).

### Sample-run operational metrics (v3, 20 claims)
20 live API calls; input 39,188 / output 7,428 / cache-write 6,405 tokens; latency 117.1 s total,
5.86 s mean; estimated cost ≈ $0.483.

---

## 2. Final unseen production run (operational)

Command (unchanged production CLI, cache enabled): `python code/main.py`

| Metric | Value |
|---|---|
| Exit code | 0 |
| Output rows / columns | 44 rows; 14 columns in exact `OUTPUT_COLUMNS` order |
| Cache hits / live API calls | 36 / 8 |
| Errors / retries / partial-image warnings | 0 / 0 / 0 |
| Billed input / output / cache-write tokens | 34,123 / 3,762 / 6,405 |
| Live API latency | 57.75 s total, 7.22 s mean |
| Estimated cost | $0.327114 |
| Final cache count | 111 |
| `output.csv` SHA-256 | `c6d530806abfe59db71e6739662e721fad39f38a7a68e61dbd52dc0c342bb808` |
| `.tmp` remaining | none |
| Strict publication validation | PASS |

Only **8 of 44** claims required live calls: those containing images whose transmitted payload changed
under the image-normalization fix (AVIF→JPEG, or oversized-PNG→resized-JPEG), so their cache identity
legitimately changed. The other 36 claims were served from the local response cache.

### Throughput (computed from live calls only)
Cached calls are served locally and consume **no** provider capacity, so they are excluded from RPM/TPM.

- **RPM** = 8 live requests ÷ 57.75 s × 60 = **8.31 requests/min**.
- **TPM** = 44,290 billed tokens ÷ 57.75 s × 60 = **46,016 tokens/min**
  (numerator = 34,123 input + 3,762 output + 6,405 cache-write = 44,290 tokens; denominator = 57.75 s).

Processing is sequential; for larger batches the Message Batches API (≈50% cost) or bounded concurrency
would be the next step.

### Cost accounting (kept separate)
- **Final successful rerun:** `$0.327114` (measured from `run_telemetry.jsonl`).
- **Labelled-sample experimentation:** ≈ `$1.41` total across the v1/v2/v3 sample runs
  (≈ $0.45 + $0.478 + $0.483).
- **Failed unseen attempts:** **not reconstructed precisely.** `run_telemetry.jsonl` is a per-run
  snapshot that was overwritten by the final successful run, so the two earlier exit-1 attempts cannot
  be costed exactly from preserved telemetry. Qualitatively, the first attempt billed the initial test
  responses for the claims that succeeded; most of those responses were subsequently reused from cache
  in the final run rather than re-billed.

### Robustness incident — case_046 (non-retryable 400) and the infrastructure-only repair
- On the first unseen run, `case_046` returned a **non-retryable `BadRequestError` (HTTP 400)**.
- Root cause was an **input/transmission** problem, not model logic: `images/test/case_046/img_2.jpg`
  was a **mislabeled `.jpg` that is actually an AVIF file** (3000×4512). AVIF is not an accepted media
  type, and the loader previously **transcoded unsupported inputs to a lossless PNG**, ballooning the
  payload to ~11.9 MB base64 — over the provider's ~10 MB per-image limit.
- **Fail-closed publication worked correctly:** the run exited non-zero, removed any stale file, and
  **did not publish a partial `output.csv`**.
- **Repair (infrastructure only; no prompt/rule/prediction change):** normalization now performs
  actual-format detection, EXIF orientation correction, RGB conversion with transparency flattened onto
  a neutral background, bounded resizing (≤2576 px long edge, ≤4784 vision tokens), and high-quality
  JPEG encoding under a safety cap below the provider limit. Pass-through is preserved byte-for-byte for
  supported, within-limit images. The response-cache key uses the transmitted-payload identity
  (original-bytes SHA for pass-through, payload SHA + preprocessing version for transformed images),
  while the original-file SHA still drives cross-claim reuse detection.
- **Audit of all 82 test images:** **10 transformed** (8 AVIF + 2 oversized PNG); **0 remained outside
  transmission constraints**; `case_046/img_2` now transmits as a 1546×2325 JPEG (~666 KB base64).

---

## 3. Unseen-output distributions (post-hoc integrity check — NOT used for tuning)

These distributions were inspected **only after** the final inference completed, purely to confirm
output integrity. **No prediction was changed as a result.** Strict validation independently confirmed
no invalid enums, booleans, list tokens, or foreign supporting-image IDs, and that every row stays
aligned with its input claim.

- **claim_status:** not_enough_information 20, supported 12, contradicted 12
- **evidence_standard_met:** true 39, false 5
- **valid_image:** true 41, false 3
- **severity:** unknown 23, none 8, medium 7, high 5, low 1
- **issue_type:** unknown 24, none 8, dent 3, crushed_packaging 3, glass_shatter 2, broken_part 2,
  water_damage 1, stain 1
- **risk_flags (frequency):** manual_review_required 33, damage_not_visible 24, user_history_risk 24,
  low_light_or_glare 7, non_original_image 7, text_instruction_present 5, wrong_object 4,
  claim_mismatch 4, blurry_image 2, cropped_or_obstructed 1, wrong_angle 1
- **supporting-image count per row:** 0→20, 1→17, 2→6, 3→1

Consistency signal: the 20 zero-supporting rows exactly equal the 20 `not_enough_information` rows
(NEI ⇒ no supporting evidence cited), matching the labelled-data relationship.

---

## Method, caching, retry, and failure policy
- **Model fixed at `claude-opus-4-8`** for sample and test (overridable via `ORCHESTRATE_MODEL`; not used
  to differentiate sample vs test). Sampling parameters are intentionally omitted because Opus 4.8 rejects
  non-default `temperature`/`top_p`/`top_k`; observed run-to-run perception variation is noted but its
  precise cause is not claimed to be the missing temperature.
- **Caching:** the static system prompt is sent with `cache_control: ephemeral`; an on-disk response cache
  is keyed by every result-affecting input (ordered transmitted-payload image hashes, claim text, object,
  applicable requirements, model id, rendered prompt text, JSON schema, inference signature, and the
  prompt/schema/image-preprocessing versions).
- **Retry:** transient failures only (429/529, 5xx, connection/timeout) with bounded jittered exponential
  backoff; 4xx / auth / validation are never retried.
- **Fail-closed publication:** any claim with an API error, exhausted retries, missing/malformed parsed
  output, or all-referenced-images failing to load aborts publication — the command exits non-zero,
  removes any stale output, and writes nothing. Output is installed atomically only after full validation
  (14 columns/order, one row per claim, claim alignment, enums, booleans, semicolon lists, supporting-ID
  membership).
- **Telemetry** records scalars only (no prompts/images/keys); cost is per-model and reported
  *unavailable* for unknown models rather than mispriced.

## Known limitations
- Contradicted-class recall is the weakest field; the model under-calls some `damage_absent`/identity
  contradictions toward NEI, and part of the sample movement in that boundary is visual-perception
  variance (see `DECISIONS.md`).
- `case_002`-style identity-NEI cases do not emit a `wrong_object` risk flag (an `insufficient` verdict
  carries no contradiction reason); the deterministic remedy was deliberately deferred.
- Conversation prompt-injection detection is primarily English/heuristic; image-borne note injection is
  caught by the model's `contains_text_instruction`.

## Reproduced artifacts
The exact published outputs are preserved (no secrets) under `evaluation/final_run_artifacts/`:
- `output.csv` — SHA-256 `c6d530806abfe59db71e6739662e721fad39f38a7a68e61dbd52dc0c342bb808`
- `run_telemetry.jsonl` — SHA-256 `29a10868e4d6cefd9a07deab353f2f4d6a831bd2df744c036f02e6819139268b`
