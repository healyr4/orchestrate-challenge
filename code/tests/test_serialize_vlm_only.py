"""VLM-only baseline serialization (contrast config)."""
from __future__ import annotations

from orchestrate import serialize_vlm_only as vo
from tests.factories import make_analysis, make_image, make_subclaim


def ser(images, subs, *, claim_object="car", image_ids=("img_1",)):
    return vo.serialize(make_analysis(images, subs), claim_object=claim_object,
                        image_ids=list(image_ids))


# --------------------------------- valid_image ----------------------------- #
def test_naive_valid_no_images_false() -> None:
    assert ser([], [make_subclaim(verdict="match")])["valid_image"] == "false"


def test_naive_valid_all_unusable_false() -> None:
    r = ser([make_image("img_1", usable_for_review=False)], [make_subclaim(verdict="match")])
    assert r["valid_image"] == "false"


def test_naive_valid_usable_clean_true() -> None:
    r = ser([make_image("img_1", visible_object="car")], [make_subclaim(verdict="match")])
    assert r["valid_image"] == "true"


def test_naive_valid_clean_plus_suspect_is_false() -> None:
    # Naive baseline: ANY authenticity concern invalidates the whole set (unlike rules).
    r = ser(
        [make_image("img_1", visible_object="car"),
         make_image("img_2", visible_object="car", non_original=True)],
        [make_subclaim(verdict="match", supporting_image_ids=["img_1"])],
        image_ids=["img_1", "img_2"],
    )
    assert r["valid_image"] == "false"


# ------------------------------- esm shortcut ------------------------------ #
def test_esm_shortcut_decided_true_nei_false() -> None:
    supported = ser([make_image("img_1", visible_object="car")],
                    [make_subclaim(verdict="match", supporting_image_ids=["img_1"])])
    assert supported["evidence_standard_met"] == "true"
    nei = ser([make_image("img_1", visible_object="car")],
              [make_subclaim(verdict="insufficient", part_clearly_visible=False)])
    assert nei["evidence_standard_met"] == "false"


# ------------------------- raw (unvalidated) supporting -------------------- #
def test_supporting_ids_not_validated() -> None:
    r = ser([make_image("img_1", visible_object="car")],
            [make_subclaim(verdict="match", supporting_image_ids=["img_1", "img_999"])])
    # invented id passes through (documented difference from the rules config)
    assert r["supporting_image_ids"] == "img_1;img_999"


# ------------------------- no-subclaims risk signals ----------------------- #
def test_no_subclaims_preserves_image_risk_signals() -> None:
    r = ser(
        [make_image("img_1", visible_object="car", quality_flags=["blurry_image"],
                    possible_manipulation=True, contains_text_instruction=True)],
        [],
    )
    assert r["claim_status"] == "not_enough_information"
    flags = r["risk_flags"]
    assert "blurry_image" in flags
    assert "possible_manipulation" in flags
    assert "text_instruction_present" in flags
    # history/reuse/conversation-injection are intentionally excluded -> no manual_review here
    assert "manual_review_required" not in flags
    assert "user_history_risk" not in flags
