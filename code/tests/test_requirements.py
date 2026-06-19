"""Evidence-requirement matching + sufficiency (correction #2)."""
from __future__ import annotations

import pytest

from orchestrate import requirements as R
from orchestrate.requirements import EvidenceSignals as S


# ------------------------------- dataset load ------------------------------ #
def test_loaded_requirements_match_known_ids() -> None:
    loaded = R.load_requirements()
    assert set(loaded) == set(R.KNOWN_REQUIREMENTS)


# ----------------------------- rule selection ------------------------------ #
def test_car_panel_vs_glass_selection() -> None:
    assert R.applicable_requirement_id("car", "dent", "rear_bumper") == R.REQ_CAR_BODY_PANEL
    assert R.applicable_requirement_id("car", "crack", "windshield") == R.REQ_CAR_GLASS_LIGHT_MIRROR
    assert R.applicable_requirement_id("car", "broken_part", "side_mirror") == R.REQ_CAR_GLASS_LIGHT_MIRROR


def test_car_identity_selection_requires_signal() -> None:
    # Without the signal, a dent-to-door claim is a body-panel rule.
    assert R.applicable_requirement_id("car", "dent", "door") == R.REQ_CAR_BODY_PANEL
    # With the identity/orientation signal, the identity rule wins for car claims.
    assert (
        R.applicable_requirement_id("car", "dent", "door", requires_identity_or_orientation=True)
        == R.REQ_CAR_IDENTITY_OR_SIDE
    )


def test_laptop_selection() -> None:
    assert R.applicable_requirement_id("laptop", "crack", "screen") == R.REQ_LAPTOP_SCREEN_KEYBOARD_TRACKPAD
    assert R.applicable_requirement_id("laptop", "broken_part", "hinge") == R.REQ_LAPTOP_BODY_HINGE_PORT


def test_package_selection() -> None:
    assert R.applicable_requirement_id("package", "crushed_packaging", "package_corner") == R.REQ_PACKAGE_EXTERIOR
    assert R.applicable_requirement_id("package", "water_damage", "label") == R.REQ_PACKAGE_LABEL_OR_STAIN
    assert R.applicable_requirement_id("package", "missing_part", "contents") == R.REQ_PACKAGE_CONTENTS


def test_fallback_selection_for_unsupported_combos() -> None:
    # Unrecognised part for a car claim with no issue/part match -> general object/part.
    assert R.applicable_requirement_id("car", "unknown", "unknown") == R.REQ_GENERAL_OBJECT_PART
    assert R.applicable_requirement_id("laptop", "unknown", "unknown") == R.REQ_GENERAL_OBJECT_PART
    assert R.applicable_requirement_id("package", "none", "unknown") == R.REQ_GENERAL_OBJECT_PART
    # Unknown object type also falls back to the general rule.
    assert R.applicable_requirement_id("spaceship", "dent", "wing") == R.REQ_GENERAL_OBJECT_PART


# --------------------------- sufficiency per rule -------------------------- #
def test_every_known_requirement_is_assessable() -> None:
    # A generous signal set; just assert no rule raises and each returns a bool.
    sig = S(
        part_clearly_visible=True,
        has_usable_relevant_image=True,
        has_contents_view=True,
        has_wide_context=True,
        has_label_view=True,
    )
    for rid in R.KNOWN_REQUIREMENTS:
        assert isinstance(R.assess_sufficiency(rid, sig), bool)


def test_unknown_requirement_id_raises() -> None:
    sig = S(part_clearly_visible=True, has_usable_relevant_image=True)
    with pytest.raises(ValueError):
        R.assess_sufficiency("REQ_DOES_NOT_EXIST", sig)


def test_no_usable_evidence_is_insufficient() -> None:
    sig = S(part_clearly_visible=True, has_usable_relevant_image=False,
            has_contents_view=True, has_wide_context=True)
    assert R.assess_sufficiency(R.REQ_CAR_BODY_PANEL, sig) is False
    # Even a decisive contradiction needs at least one usable image.
    sig2 = S(part_clearly_visible=False, has_usable_relevant_image=False,
             decisive_contradiction=True)
    assert R.assess_sufficiency(R.REQ_PACKAGE_EXTERIOR, sig2) is False


def test_decisive_contradiction_meets_standard() -> None:
    # Wrong object clearly visible: claimed part not framed, but evidence is decisive.
    sig = S(part_clearly_visible=False, has_usable_relevant_image=True,
            decisive_contradiction=True)
    assert R.assess_sufficiency(R.REQ_PACKAGE_EXTERIOR, sig) is True
    assert R.assess_sufficiency(R.REQ_PACKAGE_CONTENTS, sig) is True


def test_contents_requires_opened_view_not_closed_box() -> None:
    # Closed package clearly visible -> NOT sufficient for a contents claim.
    closed = S(part_clearly_visible=True, has_usable_relevant_image=True,
               has_contents_view=False)
    assert R.assess_sufficiency(R.REQ_PACKAGE_CONTENTS, closed) is False
    # Opened package with contents view -> sufficient.
    opened = S(part_clearly_visible=False, has_usable_relevant_image=True,
               has_contents_view=True)
    assert R.assess_sufficiency(R.REQ_PACKAGE_CONTENTS, opened) is True
    # Contents view but no usable image -> insufficient (base condition fails).
    no_usable = S(part_clearly_visible=False, has_usable_relevant_image=False,
                  has_contents_view=True)
    assert R.assess_sufficiency(R.REQ_PACKAGE_CONTENTS, no_usable) is False


def test_part_visibility_rules() -> None:
    visible = S(part_clearly_visible=True, has_usable_relevant_image=True)
    not_visible = S(part_clearly_visible=False, has_usable_relevant_image=True)
    for rid in R._PART_VISIBILITY_REQUIREMENTS:
        assert R.assess_sufficiency(rid, visible) is True
        assert R.assess_sufficiency(rid, not_visible) is False


def test_label_or_stain_rule() -> None:
    by_label = S(part_clearly_visible=False, has_usable_relevant_image=True, has_label_view=True)
    by_surface = S(part_clearly_visible=True, has_usable_relevant_image=True, has_label_view=False)
    neither = S(part_clearly_visible=False, has_usable_relevant_image=True, has_label_view=False)
    assert R.assess_sufficiency(R.REQ_PACKAGE_LABEL_OR_STAIN, by_label) is True
    assert R.assess_sufficiency(R.REQ_PACKAGE_LABEL_OR_STAIN, by_surface) is True
    assert R.assess_sufficiency(R.REQ_PACKAGE_LABEL_OR_STAIN, neither) is False


def test_general_multi_image_and_review_trust() -> None:
    # One usable relevant image suffices even if no specific part is clearly framed.
    usable = S(part_clearly_visible=False, has_usable_relevant_image=True)
    none_usable = S(part_clearly_visible=True, has_usable_relevant_image=False)
    for rid in (R.REQ_GENERAL_MULTI_IMAGE, R.REQ_REVIEW_TRUST):
        assert R.assess_sufficiency(rid, usable) is True
        assert R.assess_sufficiency(rid, none_usable) is False


def test_car_identity_requires_wide_context() -> None:
    with_wide = S(part_clearly_visible=False, has_usable_relevant_image=True, has_wide_context=True)
    without = S(part_clearly_visible=True, has_usable_relevant_image=True, has_wide_context=False)
    assert R.assess_sufficiency(R.REQ_CAR_IDENTITY_OR_SIDE, with_wide) is True
    assert R.assess_sufficiency(R.REQ_CAR_IDENTITY_OR_SIDE, without) is False
