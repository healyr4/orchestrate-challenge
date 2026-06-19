"""Explicit evidence-requirement matching (correction #2).

Loads ``dataset/evidence_requirements.csv`` and, for a given subclaim, determines which
requirement applies and whether the submitted images satisfy it. This makes
``evidence_standard_met`` an independently-reasoned field rather than a shortcut from
``claim_status``.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from .paths import EVIDENCE_REQUIREMENTS

# Requirement ids (must match dataset/evidence_requirements.csv).
REQ_GENERAL_OBJECT_PART = "REQ_GENERAL_OBJECT_PART"
REQ_GENERAL_MULTI_IMAGE = "REQ_GENERAL_MULTI_IMAGE"
REQ_CAR_BODY_PANEL = "REQ_CAR_BODY_PANEL"
REQ_CAR_GLASS_LIGHT_MIRROR = "REQ_CAR_GLASS_LIGHT_MIRROR"
REQ_CAR_IDENTITY_OR_SIDE = "REQ_CAR_IDENTITY_OR_SIDE"
REQ_LAPTOP_SCREEN_KEYBOARD_TRACKPAD = "REQ_LAPTOP_SCREEN_KEYBOARD_TRACKPAD"
REQ_LAPTOP_BODY_HINGE_PORT = "REQ_LAPTOP_BODY_HINGE_PORT"
REQ_PACKAGE_EXTERIOR = "REQ_PACKAGE_EXTERIOR"
REQ_PACKAGE_LABEL_OR_STAIN = "REQ_PACKAGE_LABEL_OR_STAIN"
REQ_PACKAGE_CONTENTS = "REQ_PACKAGE_CONTENTS"
REQ_REVIEW_TRUST = "REQ_REVIEW_TRUST"

# Rules where sufficiency reduces to "the claimed part is clearly visible".
_PART_VISIBILITY_REQUIREMENTS: frozenset[str] = frozenset({
    REQ_GENERAL_OBJECT_PART,
    REQ_CAR_BODY_PANEL,
    REQ_CAR_GLASS_LIGHT_MIRROR,
    REQ_LAPTOP_SCREEN_KEYBOARD_TRACKPAD,
    REQ_LAPTOP_BODY_HINGE_PORT,
    REQ_PACKAGE_EXTERIOR,
})

# Every requirement id this module knows how to assess.
KNOWN_REQUIREMENTS: frozenset[str] = _PART_VISIBILITY_REQUIREMENTS | {
    REQ_GENERAL_MULTI_IMAGE,
    REQ_CAR_IDENTITY_OR_SIDE,
    REQ_PACKAGE_LABEL_OR_STAIN,
    REQ_PACKAGE_CONTENTS,
    REQ_REVIEW_TRUST,
}


@dataclass(frozen=True)
class Requirement:
    requirement_id: str
    claim_object: str
    applies_to: str
    minimum_image_evidence: str


def load_requirements(path: Path | None = None) -> dict[str, Requirement]:
    path = path or EVIDENCE_REQUIREMENTS
    out: dict[str, Requirement] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            req = Requirement(
                requirement_id=row["requirement_id"].strip(),
                claim_object=row["claim_object"].strip(),
                applies_to=row["applies_to"].strip(),
                minimum_image_evidence=row["minimum_image_evidence"].strip(),
            )
            out[req.requirement_id] = req
    return out


# Issue/part families used to pick the primary specific requirement.
_CAR_PANEL_ISSUES = {"dent", "scratch"}
_CAR_GLASS_LIGHT_ISSUES = {"crack", "glass_shatter", "broken_part", "missing_part"}
_CAR_GLASS_LIGHT_PARTS = {"windshield", "headlight", "taillight", "side_mirror"}
_CAR_PANEL_PARTS = {"front_bumper", "rear_bumper", "door", "hood", "fender", "quarter_panel", "body"}
_LAPTOP_SCREEN_PARTS = {"screen", "keyboard", "trackpad"}
_LAPTOP_BODY_PARTS = {"hinge", "lid", "corner", "body", "base", "port"}
_PACKAGE_EXTERIOR_ISSUES = {"crushed_packaging", "torn_packaging"}
_PACKAGE_EXTERIOR_PARTS = {"box", "package_corner", "package_side", "seal"}
_PACKAGE_LABEL_ISSUES = {"water_damage", "stain"}
_PACKAGE_LABEL_PARTS = {"label"}
_PACKAGE_CONTENTS_PARTS = {"contents", "item"}


def applicable_requirement_id(
    claim_object: str,
    alleged_issue_type: str,
    alleged_object_part: str,
    requires_identity_or_orientation: bool = False,
) -> str:
    """Pick the primary specific requirement for a subclaim (fallback: general object/part).

    ``requires_identity_or_orientation`` selects the car identity/orientation rule (the
    claim hinges on which vehicle/side it is). It is supplied by the caller from claim
    parsing or a subclaim about vehicle side/orientation/identity.
    """
    obj = (claim_object or "").lower()
    issue = (alleged_issue_type or "").lower()
    part = (alleged_object_part or "").lower()

    if obj == "car":
        if requires_identity_or_orientation:
            return REQ_CAR_IDENTITY_OR_SIDE
        if issue in _CAR_GLASS_LIGHT_ISSUES or part in _CAR_GLASS_LIGHT_PARTS:
            return REQ_CAR_GLASS_LIGHT_MIRROR
        if issue in _CAR_PANEL_ISSUES or part in _CAR_PANEL_PARTS:
            return REQ_CAR_BODY_PANEL
        return REQ_GENERAL_OBJECT_PART

    if obj == "laptop":
        if part in _LAPTOP_SCREEN_PARTS:
            return REQ_LAPTOP_SCREEN_KEYBOARD_TRACKPAD
        if part in _LAPTOP_BODY_PARTS:
            return REQ_LAPTOP_BODY_HINGE_PORT
        return REQ_GENERAL_OBJECT_PART

    if obj == "package":
        if part in _PACKAGE_CONTENTS_PARTS or issue == "missing_part":
            return REQ_PACKAGE_CONTENTS
        if issue in _PACKAGE_LABEL_ISSUES or part in _PACKAGE_LABEL_PARTS:
            return REQ_PACKAGE_LABEL_OR_STAIN
        if issue in _PACKAGE_EXTERIOR_ISSUES or part in _PACKAGE_EXTERIOR_PARTS:
            return REQ_PACKAGE_EXTERIOR
        return REQ_GENERAL_OBJECT_PART

    return REQ_GENERAL_OBJECT_PART


@dataclass
class EvidenceSignals:
    """Image-derived signals the sufficiency check consumes (from the VLM image list).

    ``has_usable_relevant_image`` means at least one image is usable to make the DECISION
    — which includes *decisive contradictory* evidence. A clearly-visible wrong object or
    wrong part is decision-usable even though it does not show the claimed damage; combined
    with ``decisive_contradiction`` this lets such claims meet the evidence standard (as in
    the labelled samples, e.g. a clearly-different object that contradicts the claim).
    """

    part_clearly_visible: bool
    has_usable_relevant_image: bool
    decisive_contradiction: bool = False
    has_contents_view: bool = False
    has_wide_context: bool = False
    has_label_view: bool = False


def assess_sufficiency(requirement_id: str, signals: EvidenceSignals) -> bool:
    """Whether the applicable requirement is met by the available image evidence.

    Raises ``ValueError`` for an unrecognised ``requirement_id`` (fail loud, never treat an
    unknown rule as a default part-visibility rule).
    """
    if requirement_id not in KNOWN_REQUIREMENTS:
        raise ValueError(f"unknown requirement_id: {requirement_id!r}")

    # Base condition: at least one image usable to decide the claim.
    if not signals.has_usable_relevant_image:
        return False

    # Decisive contradictory evidence (e.g. a clearly-visible wrong object/part) meets the
    # standard regardless of whether the claimed part itself is framed.
    if signals.decisive_contradiction:
        return True

    if requirement_id == REQ_PACKAGE_CONTENTS:
        # A clearly visible closed box/seal/exterior does NOT satisfy a contents claim;
        # the package must be opened with the contents area shown.
        return signals.has_contents_view
    if requirement_id == REQ_CAR_IDENTITY_OR_SIDE:
        return signals.has_wide_context
    if requirement_id == REQ_PACKAGE_LABEL_OR_STAIN:
        return signals.has_label_view or signals.part_clearly_visible
    if requirement_id in (REQ_GENERAL_MULTI_IMAGE, REQ_REVIEW_TRUST):
        return True
    # Part-visibility rules (enumerated in _PART_VISIBILITY_REQUIREMENTS).
    return signals.part_clearly_visible
