"""VLM-only serialization (the contrast config for the two-configuration evaluation).

Serializes the 10 output fields directly from the model's own per-subclaim verdicts/fields
with MINIMAL processing — deliberately omitting the deterministic-rules layer so the
evaluation can isolate what those rules add. Specifically, vs. :mod:`aggregate`:
- no subclaim invariant enforcement (raw model verdicts are trusted);
- ``evidence_standard_met`` is the shortcut ``status != not_enough_information`` (no explicit
  evidence_requirements matching);
- ``supporting_image_ids`` are taken raw from the model (NOT validated against filenames);
- ``valid_image`` is naive (requires a usable image, but any non-original/manipulated image
  invalidates the whole set);
- risk flags come only from the model's per-image signals (no history, no hashes/reuse, no
  conversation-injection detection).

``image_ids`` is intentionally unused (raw IDs are kept unvalidated by design). Operates on
the SAME ``ClaimAnalysis`` object as the rules config.
"""
from __future__ import annotations

from . import config, schema
from .schema import ClaimAnalysis

_SEVERITY_RANK = {"none": 0, "low": 1, "medium": 2, "high": 3, "unknown": 0}


def _b(value: bool) -> str:
    return "true" if value else "false"


def _status(verdicts: list[str]) -> str:
    if "contradict" in verdicts:
        return "contradicted"
    if "insufficient" in verdicts:
        return "not_enough_information"
    return "supported"


def serialize(
    analysis: ClaimAnalysis, *, claim_object: str, image_ids: list[str]
) -> dict[str, str]:
    images = list(analysis.images)
    subs = list(analysis.subclaims)

    if not subs:
        # Preserve model-derived image risk signals even with no subclaims (still excludes
        # history, reuse hashes, and conversation-injection — the VLM-only contrast).
        risk_flags = _risk_flags([], images)
        return {
            "evidence_standard_met": "false",
            "evidence_standard_met_reason": "No subclaims were extracted.",
            "risk_flags": ";".join(risk_flags) if risk_flags else "none",
            "issue_type": "unknown",
            "object_part": "unknown",
            "claim_status": "not_enough_information",
            "claim_status_justification": "No assessable claim was found.",
            "supporting_image_ids": "none",
            "valid_image": _b(_naive_valid(images)),
            "severity": "unknown",
        }

    verdicts = [s.verdict for s in subs]
    status = _status(verdicts)

    if status == "contradicted":
        decision = next(s for s in subs if s.verdict == "contradict")
    elif status == "not_enough_information":
        decision = next(s for s in subs if s.verdict == "insufficient")
    else:
        decision = max(
            enumerate(subs), key=lambda t: (_SEVERITY_RANK.get(t[1].severity, 0), -t[0])
        )[1]

    if status == "not_enough_information":
        issue_type = "unknown"
        severity = "unknown"
        object_part = schema.clamp_object_part(decision.alleged_object_part, claim_object)
    else:
        issue_type = schema.clamp_issue_type(decision.visible_issue_type)
        severity = schema.clamp_severity(decision.severity)
        object_part = schema.clamp_object_part(decision.visible_object_part, claim_object)
        if object_part == "unknown" and status == "supported":
            object_part = schema.clamp_object_part(decision.alleged_object_part, claim_object)

    # ESM shortcut (no requirement matching).
    esm = status != "not_enough_information"

    # Raw supporting ids from decision-aligned subclaims — NOT validated against filenames.
    supporting: list[str] = []
    if status != "not_enough_information":
        want = "contradict" if status == "contradicted" else "match"
        seen: set[str] = set()
        for s in subs:
            if s.verdict == want:
                for iid in s.supporting_image_ids:
                    if iid not in seen:
                        supporting.append(iid)
                        seen.add(iid)
    supporting_ids_str = ";".join(supporting) if supporting else "none"

    risk_flags = _risk_flags(subs, images)

    obs = (decision.evidence_observation or "See submitted images.").strip()
    if status == "not_enough_information":
        justification = f"{obs} Not enough evidence to decide."
    elif status == "contradicted":
        justification = f"{obs} The image evidence conflicts with the claim."
    else:
        justification = f"{obs} The image evidence supports the claim."

    return {
        "evidence_standard_met": _b(esm),
        "evidence_standard_met_reason": (
            "Sufficient image evidence to evaluate the claim." if esm
            else "Insufficient image evidence to evaluate the claim."
        ),
        "risk_flags": ";".join(risk_flags) if risk_flags else "none",
        "issue_type": issue_type,
        "object_part": object_part,
        "claim_status": status,
        "claim_status_justification": justification,
        "supporting_image_ids": supporting_ids_str,
        "valid_image": _b(_naive_valid(images)),
        "severity": severity,
    }


def _naive_valid(images: list) -> bool:
    """Model-only baseline: require a usable image and reject any authenticity concern."""
    if not images:
        return False
    if not any(im.usable_for_review for im in images):
        return False
    return not any(im.non_original or im.possible_manipulation for im in images)


def _risk_flags(subs: list, images: list) -> list[str]:
    flags: set[str] = set()
    for im in images:
        flags.update(im.quality_flags)
    all_reasons = {r for s in subs for r in s.contradiction_reasons}
    if "wrong_object" in all_reasons:
        flags.add("wrong_object")
    if all_reasons & {"wrong_part", "wrong_side_or_orientation"}:
        flags.add("wrong_object_part")
    if any(s.verdict == "contradict" for s in subs):  # naive: any contradiction
        flags.add("claim_mismatch")
    if "damage_absent" in all_reasons:
        flags.add("damage_not_visible")
    if any(im.possible_manipulation for im in images):
        flags.add("possible_manipulation")
    if any(im.non_original for im in images):
        flags.add("non_original_image")
    if any(im.contains_text_instruction for im in images):
        flags.add("text_instruction_present")
    return [f for f in config.RISK_FLAGS_ORDER if f in flags]
