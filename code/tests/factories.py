"""Test factories for building schema objects with sensible defaults.

All required schema fields are supplied here so individual tests only set what they care about.
"""
from __future__ import annotations

from orchestrate.schema import ClaimAnalysis, ImageAssessment, SubclaimAssessment


def make_image(
    image_id: str = "img_1",
    *,
    visible_object: str = "car",
    usable_for_review: bool = True,
    identity_consistency: str = "not_assessable",
    evidence_views: list[str] | None = None,
    quality_flags: list[str] | None = None,
    non_original: bool = False,
    possible_manipulation: bool = False,
    contains_text_instruction: bool = False,
) -> ImageAssessment:
    return ImageAssessment(
        image_id=image_id,
        visible_object=visible_object,
        usable_for_review=usable_for_review,
        identity_consistency=identity_consistency,
        evidence_views=evidence_views or [],
        quality_flags=quality_flags or [],
        non_original=non_original,
        possible_manipulation=possible_manipulation,
        contains_text_instruction=contains_text_instruction,
    )


def make_subclaim(
    *,
    subclaim_text: str = "claim",
    alleged_issue_type: str = "dent",
    alleged_object_part: str = "door",
    visible_issue_type: str = "dent",
    visible_object_part: str = "door",
    part_clearly_visible: bool = True,
    requires_identity_or_orientation: bool = False,
    verdict: str = "match",
    contradiction_reasons: list[str] | None = None,
    severity: str = "medium",
    supporting_image_ids: list[str] | None = None,
    evidence_observation: str = "Damage is visible.",
) -> SubclaimAssessment:
    return SubclaimAssessment(
        subclaim_text=subclaim_text,
        alleged_issue_type=alleged_issue_type,
        alleged_object_part=alleged_object_part,
        visible_issue_type=visible_issue_type,
        visible_object_part=visible_object_part,
        part_clearly_visible=part_clearly_visible,
        requires_identity_or_orientation=requires_identity_or_orientation,
        verdict=verdict,
        contradiction_reasons=contradiction_reasons or [],
        severity=severity,
        supporting_image_ids=supporting_image_ids or [],
        evidence_observation=evidence_observation,
    )


def make_analysis(
    images: list[ImageAssessment], subclaims: list[SubclaimAssessment]
) -> ClaimAnalysis:
    return ClaimAnalysis(images=images, subclaims=subclaims)
