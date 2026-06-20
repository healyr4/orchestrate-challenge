# Architectural Decisions

Concise record of meaningful design decisions, rejected alternatives, evidence, trade-offs,
and known limitations. Not a changelog and not a duplicate of the mandatory chat log.

## Overall architecture
- **One structured VLM call per claim, then deterministic Python aggregation.** The model
  extracts and independently assesses every explicit subclaim plus per-image signals; all
  status/risk/serialization logic lives in plain Python. Rejected a multi-agent framework
  as unjustified complexity for a single-pass review task.
- **Two evaluation configurations share the same VLM responses:** `vlm_only` (serialize
  directly from the model) vs `rules` (the full deterministic layer). Required ≥2-config
  comparison; isolates the value added by the deterministic rules.
- **Model fixed at `claude-opus-4-8` for both sample and test** (no switching), overridable
  via `ORCHESTRATE_MODEL`. Per-call telemetry (model, in/out/cache tokens, latency, est USD)
  is recorded; unknown models report cost *unavailable* rather than silently using Opus prices.

## Structured output (schema.py)
- **`StrictModel(extra="forbid")`** → generated JSON schema has `additionalProperties:false`
  (required by Anthropic structured outputs); all fields required (matches the strict spec).
- **No `min_length`/`max_length` constraints.** They are stripped server-side and validated
  client-side, so they would raise on otherwise-valid (e.g. multilingual) output. Non-empty
  `images`/`subclaims` is enforced in the pipeline instead, with a safe fallback.
- **VLM never emits final `claim_status` or `evidence_standard_met`** — those are deterministic.
- **`contradiction_reasons` explains the `contradict` verdict; it is never a separate verdict.**
  Chosen over free-form qualifier lists / a `detail_match` field (rejected: non-deterministic,
  redundant with `verdict`/`severity`, and would create contradictory states to arbitrate).
  Enum-constrained so right-vs-left, quantity, severity, wrong-issue, absent-damage are still
  captured structurally.
- **`identity_consistency` per image** captures "same type, different specific unit" (which
  `visible_object`/`non_original` do not). Only `inconsistent` is a signal; `not_assessable`
  is never treated as inconsistent; different angles are not inconsistency.
- Rejected per-image `visible_parts`/`damage_visible`/`evidence_observation` (redundant/token
  cost); derived top-level object fields removed (derive from per-image `visible_object`).

## Evidence standard (requirements.py)
- **`evidence_standard_met` is independently reasoned via explicit `evidence_requirements.csv`
  matching**, not `status != not_enough_information` (that relationship is used only as a
  validation warning). Multi-part aggregation: ESM true iff every subclaim meets its rule.
- **Decisive contradictory evidence meets the standard.** A clearly-visible wrong object/part
  is decision-usable even though the claimed part isn't framed (matches labelled samples).
- **`REQ_PACKAGE_CONTENTS` requires an opened/contents view** — a clearly-visible closed box
  does not satisfy a missing/damaged-contents claim.
- **Unknown requirement ids raise `ValueError`** (fail loud; never treated as a default rule).
- `REQ_CAR_IDENTITY_OR_SIDE` is selected by an explicit `requires_identity_or_orientation`
  signal (from claim parsing / a side-or-orientation subclaim), not left unreachable.

## valid_image & authenticity (images.py + aggregation)
- **`valid_image` is set-level and independent of `claim_status`/`evidence_standard_met`.**
  One suspect image does not invalidate the set if an independent usable original remains.
- **SHA-256 + perceptual hash are signals, not proof.** Corpus reuse is raised conservatively
  (cross-case / cross-user near-identical only) and the matching distance is kept in diagnostics.
- **Never infer manipulation from missing EXIF.** EXIF is used only to transpose orientation
  before hashing, so rotated captures do not produce misleading perceptual hashes.

## Robustness & safety
- **Fail-soft image loading:** a path escape, missing/unreadable file, or corrupt image yields
  an unusable `ImageData` diagnostic (with reason; SHA-256 retained when bytes were read) — one
  bad image never terminates the claim or the batch.
- **Path confinement:** `resolve_image_path` rejects `../` traversal and absolute paths outside
  the dataset directory.
- **cwd-independent:** all paths derive from `__file__`; CLI args can override dataset/output.
- **Atomic output write** with 44-row / 14-column validation before replacing the destination
  (to be implemented in dataio/main).

## Caching
- On-disk response cache key will hash every result-affecting input: ordered image hashes,
  claim text, claim object, applicable requirements, history context sent, model id, the
  rendered prompt text, the generated Pydantic JSON schema, and inference config. `PROMPT_VERSION`
  /`SCHEMA_VERSION` are human tags, not the sole discriminators.

## Deterministic aggregation rules (the "rules" config)
- **Status:** supported only if all subclaims match; contradicted if any contradict; else NEI.
  Decision-driving subclaim = first contradicted → else first insufficient → else
  highest-severity supported (tie-break conversation order).
- **Identity/orientation rule selection uses a structured field**
  (`SubclaimAssessment.requires_identity_or_orientation`), not brittle text matching — works
  for match/contradict/insufficient verdicts alike.
- **`claim_mismatch` is reason-based**, not "any contradiction": a pure `damage_absent`
  contradiction adds `damage_not_visible` but NOT `claim_mismatch` (matches labelled 014/020).
- **Wrong-object contradiction forces `issue_type=unknown`, `object_part=unknown`** (keeps
  `severity`) via a shared wrong-object helper so output fields and the `wrong_object` risk
  flag cannot disagree (matches labelled 019). Only a wrong-object contradiction may rely on a
  usable image that does not show the claimed object; other verdicts need a relevant image.
- **A contradiction with no reason is downgraded to `insufficient`** (not invented as "other").
- **Image assessments are filtered to the claim's own image ids**; an assessment for an
  unknown id is ignored everywhere and recorded in diagnostics.
- **Supporting IDs must back the final decision** (match evidence when supported, contradiction
  evidence when contradicted) and be model-assessed *usable* images of the claim; existing-but-
  unusable and invented cited ids are dropped (kept in diagnostics). A decided status with no
  usable image to cite falls back to the safe NEI/manual-review row.
- **Prompt injection (conversation or image text) adds `text_instruction_present` AND
  `manual_review_required`**; it never changes the verdict.
- **VLM-only contrast config** (`serialize_vlm_only`) deliberately differs: ESM shortcut
  (`status != NEI`), unvalidated raw supporting IDs, naive `valid_image` (requires a usable
  image, but any authenticity concern invalidates the whole set), and model-only risk flags
  (no history/reuse/conversation-injection). This isolates what the rules layer adds.

## VLM client & prompt (Stage 2)
- **User history is never sent to the model.** The system/user prompt contains no history; it
  cannot bias match/contradict/insufficient. History is applied only as deterministic risk flags.
  The cache key's `history_context` field is normally empty.
- **`usable_for_review` is technical usability, decoupled from relevance/object-match** — a clear
  photo of the wrong object is `usable_for_review=true` (keeps `valid_image` correct for case_019).
- **Transient-only retry:** 429/529, 5xx, connection/timeout retried with bounded jittered
  exponential backoff; 4xx / auth / validation never retried. One claim's failure → safe fallback
  row, never aborting the batch.
- **Errors are sanitized:** only the exception *class name* is surfaced/stored — never `str(exc)`
  (avoids leaking prompt/key/PII into results, telemetry, or logs).
- **Response cache key hashes every result-affecting input** (ordered image hashes, claim text,
  object, applicable requirements, history context, model id, rendered prompt text, generated
  JSON schema, inference signature). The Anthropic client is dependency-injected and built lazily,
  so a cache hit constructs no client and needs no key.
- **Telemetry records scalars only** (no prompts/images/keys); cost is per-model and reported
  *unavailable* for unknown models rather than mispriced.

## Sample-driven prompt tuning — v3 LOCKED (commit 3c0dc32)
Iterated prompt-only tuning over the 20-case labelled sample (model `claude-opus-4-8`; one cached
VLM response per claim; deterministic rules unchanged except the manual-review condition). Measured
**rules** scored-field totals: **v1 82/120, v2 85/120, v3 88/120**.

v3 rules field counts (/20): claim_status 15, evidence_standard_met 16, issue_type 9,
object_part 19, severity 10, valid_image 19.
Risk exact-match: v1 0.55, v2 0.50, **v3 0.60**. Risk micro-F1: v1 0.754, v2 0.721, v3 0.724.

Generalizable changes (no case IDs / label lookups / sample-specific branches):
- **v2 (Option A):** identity-vs-contradiction verdict semantics; tri-state `identity_consistency`;
  collective image-set evaluation (evidence requirements stay authoritative); duplicate-subclaim
  consolidation keyed on (issue+part+item/instance+quantity); missing-contents conservatism;
  multilingual interpretation; severity calibration. Deterministic: raw `identity_consistency=
  "inconsistent"` dropped as an independent `manual_review_required` trigger, `wrong_object` added.
- **v3 Candidate A (stronger affirmative-identity threshold):** `inconsistent` only on a unique
  identifier or multiple stable non-damage traits (make/model/body style, trim, permanent marks);
  alleged damage, seal/tape condition, package opening state, blur-colour, background, crop, angle,
  distance, lighting and general quality are explicitly disqualified. **Preserved case_002** (genuine
  different car via make/model) and **corrected case_016's false identity signal** (→ `not_assessable`,
  object_part `seal`).
- **v3 Candidate B (compatible-damage semantics):** do not contradict solely because the visible
  damage is a more severe compatible manifestation; use `severity_mismatch` only when the claimant
  explicitly limits extent. **Corrected case_003's false severity contradiction** (→ supported), with
  no new false contradictions introduced anywhere.

Retained across versions: duplicate consolidation, missing-contents conservatism, the manual-review
rule change, severity calibration.

Remaining limitations (deliberately not pursued):
- **Contradicted-class recall** is the weak spot (1/5 contradicted in the v3 run): the model
  under-calls some `damage_absent`/identity contradictions toward NEI. Part of the v2↔v3 movement in
  this boundary (cases 005/014/015) is run-to-run **visual-perception variance**, NOT a proven prompt
  effect — perception-driven flips (e.g. case_015) are not claimed as prompt improvements.
- **case_002 structural NEI-risk gap:** an `insufficient` verdict carries no contradiction reason, so
  case_002's expected `wrong_object`/`manual_review` risk is not emitted. The deterministic fix
  (Option B) was deliberately **not** implemented (re-introduces reliance on the model's identity
  signal; not cache-measurable).
- **Ambiguous visual identity/perception:** cases 007/020 — the model still asserts affirmative
  different-item perceptions the prompt cannot suppress.

**Further prompt iteration was rejected to avoid sample overfitting:** the remaining errors are
dominated by perception variance and one structural deterministic gap, none of which yields a strong
general rule likely to transfer to unseen data. v3 is the final, locked prompt version.

## Known limitations
- Conversation prompt-injection detection is primarily English/heuristic; image-borne note
  injection is caught by the VLM's `contains_text_instruction`. Multilingual conversational
  injection may be under-detected (documented; relies on the image signal as backstop).
- Requirement family mapping is heuristic (issue/part → rule); edge issue/part combos fall back
  to the general object/part rule.
- The reuse registry is per-run (no persistent corpus DB across separate invocations).
- Perceptual near-duplicate threshold is a conservative fixed Hamming distance.
