"""Deterministic aggregation: turn a ``ClaimAnalysis`` into the 10 predicted output fields.

This is the "VLM + deterministic-rules" configuration. It:
- restricts the model's image assessments to images that actually belong to the claim;
- enforces invariants on each subclaim (contradiction_reasons consistency; a reasonless or
  unclear "contradict" becomes "insufficient"), recording every override for error analysis;
- aggregates per-subclaim verdicts into a single ``claim_status``
  (supported only if all match; contradicted if any contradict; else NEI);
- selects the decision-driving subclaim (first contradicted; else first insufficient; else
  highest-severity supported; tie-break conversation order);
- reasons ``evidence_standard_met`` independently from evidence_requirements (per subclaim,
  ANDed); only a wrong-object contradiction may rely on a usable image that does not show
  the claimed object;
- keeps ``valid_image`` set-level (usability/authenticity, incl. reuse) and independent of status;
- merges risk flags in canonical order; history adds risk context but never changes the verdict.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import config, requirements, schema
from .requirements import EvidenceSignals
from .schema import ClaimAnalysis, ImageAssessment, SubclaimAssessment

_SEVERITY_RANK = {"none": 0, "low": 1, "medium": 2, "high": 3, "unknown": 0}
_REAL_OBJECTS = ("car", "laptop", "package", "other")
# Contradiction reasons that constitute a claim/evidence MISMATCH (drive claim_mismatch).
# A pure "damage_absent" contradiction is NOT a mismatch (it drives damage_not_visible).
_MISMATCH_REASONS = {
    "wrong_object", "wrong_part", "wrong_side_or_orientation",
    "wrong_issue_type", "severity_mismatch", "quantity_mismatch",
}


def _b(value: bool) -> str:
    return "true" if value else "false"


def _is_clean(im: ImageAssessment, reuse_flagged_ids: set[str]) -> bool:
    """A usable image with no material authenticity concern (incl. corpus reuse).

    Object-match is intentionally NOT required: a clear, original photo of the wrong object
    is still usable for automated review (labelled case_019), so it keeps valid_image=true;
    wrong-object is surfaced separately via the wrong_object risk flag.
    """
    return (
        im.usable_for_review
        and not im.non_original
        and not im.possible_manipulation
        and im.image_id not in reuse_flagged_ids
    )


def _wrong_object_detected(
    subs: list["SubResult"], usable_images: list[ImageAssessment], claim_object: str
) -> bool:
    """Shared wrong-object signal so output fields and risk flags cannot disagree."""
    if any("wrong_object" in s.reasons for s in subs):
        return True
    shows_claim = any(im.visible_object == claim_object for im in usable_images)
    shows_other = any(
        im.visible_object in _REAL_OBJECTS and im.visible_object != claim_object
        for im in usable_images
    )
    return bool(usable_images) and not shows_claim and shows_other


@dataclass
class SubResult:
    index: int
    alleged_issue: str
    alleged_part: str
    visible_issue: str
    visible_part: str
    severity: str
    verdict: str
    reasons: list[str]
    part_clearly_visible: bool
    supporting_ids: list[str]
    observation: str
    requirement_id: str
    evidence_sufficient: bool
    decisive_contradiction: bool
    overrides: list[dict] = field(default_factory=list)


@dataclass
class RowResult:
    fields: dict[str, str]
    diagnostics: dict


def _image_view_flags(images: list[ImageAssessment], claim_object: str) -> dict[str, bool]:
    # Specialised views must come from images that actually show the claimed object, so an
    # unrelated image's contents/wide/label view cannot satisfy the claim's requirement.
    usable = [im for im in images if im.usable_for_review]
    relevant = [im for im in usable if im.visible_object == claim_object]
    return {
        "relevant_usable": bool(relevant),
        "any_usable": bool(usable),  # for decisive wrong-object contradictions
        "has_contents_view": any("contents_view" in im.evidence_views for im in relevant),
        "has_wide_context": any("wide_context" in im.evidence_views for im in relevant),
        "has_label_view": any("label_view" in im.evidence_views for im in relevant),
    }


def _normalize_subclaim(
    idx: int, sub: SubclaimAssessment, claim_object: str, view: dict[str, bool]
) -> SubResult:
    overrides: list[dict] = []
    verdict = sub.verdict
    reasons = list(sub.contradiction_reasons)
    part_visible = bool(sub.part_clearly_visible)

    # Invariant: contradiction_reasons only for 'contradict'.
    if verdict != "contradict" and reasons:
        overrides.append({"rule": "clear_reasons_non_contradict", "original_reasons": reasons})
        reasons = []
    # A contradiction with no reason is not trustworthy -> downgrade to insufficient
    # (rather than inventing "other").
    if verdict == "contradict" and not reasons:
        overrides.append({"rule": "contradict_without_reason_to_insufficient",
                          "original_verdict": "contradict"})
        verdict = "insufficient"
    # Unclear evidence must not be classified as contradicted: if the claimed part is not
    # clearly visible and the only basis is "damage_absent", we cannot assert a contradiction.
    if verdict == "contradict" and not part_visible and set(reasons) <= {"damage_absent"}:
        overrides.append({"rule": "unclear_not_contradicted", "original_verdict": "contradict"})
        verdict = "insufficient"
        reasons = []

    decisive = verdict == "contradict"
    wrong_object_contradiction = decisive and "wrong_object" in reasons

    requires_identity = claim_object == "car" and sub.requires_identity_or_orientation
    alleged_issue = schema.clamp_issue_type(sub.alleged_issue_type)
    alleged_part = schema.clamp_object_part(sub.alleged_object_part, claim_object)
    req_id = requirements.applicable_requirement_id(
        claim_object, alleged_issue, alleged_part, requires_identity
    )

    # Only a wrong-object contradiction may rely on a usable image that does not show the
    # claimed object. Other contradictions/matches need a relevant (claimed-object) image.
    has_usable_relevant = view["relevant_usable"] or (
        wrong_object_contradiction and view["any_usable"]
    )
    signals = EvidenceSignals(
        part_clearly_visible=part_visible,
        has_usable_relevant_image=has_usable_relevant,
        decisive_contradiction=decisive,
        has_contents_view=view["has_contents_view"],
        has_wide_context=view["has_wide_context"],
        has_label_view=view["has_label_view"],
    )
    sufficient = requirements.assess_sufficiency(req_id, signals)

    return SubResult(
        index=idx,
        alleged_issue=alleged_issue,
        alleged_part=alleged_part,
        visible_issue=schema.clamp_issue_type(sub.visible_issue_type),
        visible_part=schema.clamp_object_part(sub.visible_object_part, claim_object),
        severity=schema.clamp_severity(sub.severity),
        verdict=verdict,
        reasons=reasons,
        part_clearly_visible=part_visible,
        supporting_ids=list(sub.supporting_image_ids),
        observation=(sub.evidence_observation or "").strip(),
        requirement_id=req_id,
        evidence_sufficient=sufficient,
        decisive_contradiction=decisive,
        overrides=overrides,
    )


def _aggregate_status(subs: list[SubResult]) -> str:
    verdicts = {s.verdict for s in subs}
    if "contradict" in verdicts:
        return "contradicted"
    if "insufficient" in verdicts:
        return "not_enough_information"
    return "supported"


def _decision_subclaim(subs: list[SubResult], status: str) -> SubResult:
    if status == "contradicted":
        return next(s for s in subs if s.verdict == "contradict")
    if status == "not_enough_information":
        return next(s for s in subs if s.verdict == "insufficient")
    # highest-severity supported; tie-break by earliest conversation order.
    return max(subs, key=lambda s: (_SEVERITY_RANK.get(s.severity, 0), -s.index))


def aggregate(
    analysis: ClaimAnalysis,
    *,
    claim_object: str,
    image_ids: list[str],
    history_flags: set[str],
    reuse_flagged_ids: set[str] | None = None,
    conversation_injection: bool = False,
) -> RowResult:
    # Restrict to image assessments that actually belong to this claim. An assessment for an
    # id not in image_paths is ignored everywhere (views, valid_image, risk, supporting).
    valid_id_set = set(image_ids)
    unknown_assessment_ids = [im.image_id for im in analysis.images if im.image_id not in valid_id_set]
    images = [im for im in analysis.images if im.image_id in valid_id_set]
    reuse_flagged_ids = (reuse_flagged_ids or set()) & valid_id_set

    view = _image_view_flags(images, claim_object)
    usable_images = [im for im in images if im.usable_for_review]

    subs = [
        _normalize_subclaim(i, sub, claim_object, view)
        for i, sub in enumerate(analysis.subclaims)
    ]

    if not subs:
        result = _fallback_row(
            images, history_flags, reuse_flagged_ids, conversation_injection,
            reason="no_subclaims",
        )
        result.diagnostics["unknown_assessment_ids"] = unknown_assessment_ids
        return result

    status = _aggregate_status(subs)
    decision = _decision_subclaim(subs, status)
    wrong_object = _wrong_object_detected(subs, usable_images, claim_object)

    usable_valid_ids = {im.image_id for im in usable_images}
    dropped_invented: list[str] = []  # cited but not a filename of this claim
    unusable_cited: list[str] = []    # cited and belongs to the claim, but not usable
    supporting: list[str] = []
    if status != "not_enough_information":
        # Supporting IDs must back the FINAL aggregate decision.
        supporting_verdict = "contradict" if status == "contradicted" else "match"
        seen: set[str] = set()
        for s in subs:
            if s.verdict != supporting_verdict:
                continue
            for iid in s.supporting_ids:
                if iid in usable_valid_ids and iid not in seen:
                    supporting.append(iid)
                    seen.add(iid)
                elif iid not in valid_id_set:
                    dropped_invented.append(iid)
                else:
                    unusable_cited.append(iid)
        if not supporting:
            decision_cited = [iid for iid in decision.supporting_ids if iid in usable_valid_ids]
            if decision_cited:
                supporting = decision_cited[:1]
            else:
                usable_relevant = [
                    im.image_id for im in usable_images if im.visible_object == claim_object
                ]
                supporting = (usable_relevant or [im.image_id for im in usable_images])[:1]
        if not supporting:
            result = _fallback_row(
                images, history_flags, reuse_flagged_ids, conversation_injection,
                reason="decided_without_usable_image",
            )
            result.diagnostics["unknown_assessment_ids"] = unknown_assessment_ids
            return result

    # issue_type / object_part / severity from the decision-driving subclaim.
    if status == "not_enough_information":
        issue_type, object_part, severity = "unknown", decision.alleged_part, "unknown"
    elif status == "contradicted" and wrong_object:
        # Wrong-object: do not report a claim-object taxonomy from an unrelated object.
        issue_type, object_part, severity = "unknown", "unknown", decision.severity
    else:
        issue_type = decision.visible_issue
        severity = decision.severity
        object_part = decision.visible_part
        if object_part == "unknown" and status == "supported":
            object_part = decision.alleged_part

    esm = all(s.evidence_sufficient for s in subs)
    esm_warning = ""
    if esm and status == "not_enough_information":
        esm_warning = "esm_true_but_status_nei"
    elif not esm and status != "not_enough_information":
        esm_warning = "esm_false_but_status_decided"

    supporting_ids_str = ";".join(supporting) if supporting else "none"
    valid_image = any(_is_clean(im, reuse_flagged_ids) for im in images)

    risk_flags, risk_diag = _risk_flags(
        subs, images, usable_images, claim_object, history_flags,
        reuse_flagged_ids, conversation_injection, wrong_object,
    )

    failing_sub = next((s for s in subs if not s.evidence_sufficient), None)
    fields = {
        "evidence_standard_met": _b(esm),
        "evidence_standard_met_reason": _esm_reason(esm, decision, failing_sub),
        "risk_flags": ";".join(risk_flags) if risk_flags else "none",
        "issue_type": issue_type,
        "object_part": object_part,
        "claim_status": status,
        "claim_status_justification": _justification(decision, status, supporting_ids_str),
        "supporting_image_ids": supporting_ids_str,
        "valid_image": _b(valid_image),
        "severity": severity,
    }
    diagnostics = {
        "config": "rules",
        "status": status,
        "decision_index": decision.index,
        "wrong_object": wrong_object,
        "evidence_standard_met_independent": esm,
        "esm_status_warning": esm_warning,
        "dropped_invented_supporting_ids": dropped_invented,
        "unusable_cited_supporting_ids": unusable_cited,
        "unknown_assessment_ids": unknown_assessment_ids,
        "reuse_flagged_ids": sorted(reuse_flagged_ids),
        "conversation_injection": conversation_injection,
        "subclaims": [
            {
                "index": s.index,
                "verdict": s.verdict,
                "reasons": s.reasons,
                "requirement_id": s.requirement_id,
                "evidence_sufficient": s.evidence_sufficient,
                "decisive_contradiction": s.decisive_contradiction,
                "overrides": s.overrides,
            }
            for s in subs
        ],
        "risk": risk_diag,
    }
    return RowResult(fields=fields, diagnostics=diagnostics)


def _risk_flags(
    subs: list[SubResult],
    images: list[ImageAssessment],
    usable_images: list[ImageAssessment],
    claim_object: str,
    history_flags: set[str],
    reuse_flagged_ids: set[str],
    conversation_injection: bool,
    wrong_object: bool,
) -> tuple[list[str], dict]:
    flags: set[str] = set()

    for im in images:
        flags.update(im.quality_flags)

    all_reasons = {r for s in subs for r in s.reasons}

    if wrong_object:
        flags.add("wrong_object")
    if all_reasons & {"wrong_part", "wrong_side_or_orientation"}:
        flags.add("wrong_object_part")
    # claim_mismatch only for genuine mismatches (not a pure damage_absent contradiction).
    if (all_reasons & _MISMATCH_REASONS) or wrong_object:
        flags.add("claim_mismatch")
    if "damage_absent" in all_reasons or any(
        s.verdict == "insufficient" and s.visible_issue in ("none", "unknown") for s in subs
    ):
        flags.add("damage_not_visible")

    manipulation = any(im.possible_manipulation for im in images)
    non_original = any(im.non_original for im in images) or bool(reuse_flagged_ids)
    inconsistent = any(im.identity_consistency == "inconsistent" for im in images)
    if manipulation:
        flags.add("possible_manipulation")
    if non_original:
        flags.add("non_original_image")

    image_instruction = any(im.contains_text_instruction for im in images)
    injection = bool(conversation_injection or image_instruction)
    if injection:
        flags.add("text_instruction_present")

    if "user_history_risk" in history_flags:
        flags.add("user_history_risk")
    # Note: raw identity_consistency="inconsistent" is NOT an independent manual-review trigger
    # (the model over-emits it). Manual review rests on history, authenticity, injection, or a
    # confirmed wrong_object.
    if (
        "manual_review_required" in history_flags
        or "user_history_risk" in history_flags
        or manipulation
        or non_original
        or wrong_object
        or injection
    ):
        flags.add("manual_review_required")

    ordered = [f for f in config.RISK_FLAGS_ORDER if f in flags]
    diag = {
        "manipulation": manipulation,
        "non_original": non_original,
        "identity_inconsistent": inconsistent,
        "image_text_instruction": image_instruction,
        "conversation_injection": bool(conversation_injection),
    }
    return ordered, diag


def _esm_reason(esm: bool, decision: SubResult, failing: SubResult | None) -> str:
    if esm:
        return (
            "All applicable evidence requirements were met: the claimed evidence is "
            "sufficiently shown or decisively contradicted."
        )
    target = failing or decision
    return (
        f"Applicable requirement {target.requirement_id} is not met: the claimed "
        f"{target.alleged_part or 'part'} is not sufficiently shown to evaluate the claim."
    )


def _justification(decision: SubResult, status: str, supporting_ids: str) -> str:
    obs = decision.observation or "See submitted images."
    if status == "not_enough_information":
        return f"{obs} The submitted images do not provide enough evidence to decide."
    ids = "" if supporting_ids == "none" else f" (images: {supporting_ids})"
    if status == "contradicted":
        return f"{obs} The image evidence conflicts with the claim{ids}."
    return f"{obs} The image evidence supports the claim{ids}."


def _fallback_row(
    images: list[ImageAssessment],
    history_flags: set[str],
    reuse_flagged_ids: set[str],
    conversation_injection: bool,
    reason: str,
) -> RowResult:
    # Preserve observable risk signals even on the safe fallback row.
    flags: set[str] = {"manual_review_required"}
    for im in images:
        flags.update(im.quality_flags)
    if any(im.possible_manipulation for im in images):
        flags.add("possible_manipulation")
    if any(im.non_original for im in images) or reuse_flagged_ids:
        flags.add("non_original_image")
    if conversation_injection or any(im.contains_text_instruction for im in images):
        flags.add("text_instruction_present")
    if "user_history_risk" in history_flags:
        flags.add("user_history_risk")
    ordered = [f for f in config.RISK_FLAGS_ORDER if f in flags]
    valid_image = any(_is_clean(im, reuse_flagged_ids) for im in images)
    fields = {
        "evidence_standard_met": "false",
        "evidence_standard_met_reason": "Could not determine evidence sufficiency; manual review required.",
        "risk_flags": ";".join(ordered) if ordered else "manual_review_required",
        "issue_type": "unknown",
        "object_part": "unknown",
        "claim_status": "not_enough_information",
        "claim_status_justification": "The claim could not be assessed automatically.",
        "supporting_image_ids": "none",
        "valid_image": _b(valid_image),
        "severity": "unknown",
    }
    return RowResult(fields=fields, diagnostics={"config": "rules", "fallback": reason})
