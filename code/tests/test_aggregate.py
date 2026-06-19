"""Deterministic aggregation behaviour + labelled-sample regression (014/019/020)."""
from __future__ import annotations

from orchestrate import aggregate
from tests.factories import make_analysis, make_image, make_subclaim


def run(images, subs, *, claim_object="car", image_ids=("img_1",),
        history_flags=None, reuse_flagged_ids=None, conversation_injection=False):
    return aggregate.aggregate(
        make_analysis(images, subs),
        claim_object=claim_object,
        image_ids=list(image_ids),
        history_flags=history_flags or set(),
        reuse_flagged_ids=reuse_flagged_ids or set(),
        conversation_injection=conversation_injection,
    )


# ----------------------------- status aggregation -------------------------- #
def test_supported_plus_insufficient_is_nei() -> None:
    r = run(
        [make_image("img_1", visible_object="car", evidence_views=["part_view"])],
        [
            make_subclaim(verdict="match", supporting_image_ids=["img_1"]),
            make_subclaim(verdict="insufficient", part_clearly_visible=False,
                          alleged_object_part="hood"),
        ],
    )
    assert r.fields["claim_status"] == "not_enough_information"


def test_supported_plus_contradicted_is_contradicted() -> None:
    r = run(
        [make_image("img_1", visible_object="car", evidence_views=["part_view"])],
        [
            make_subclaim(verdict="match", supporting_image_ids=["img_1"]),
            make_subclaim(verdict="contradict", contradiction_reasons=["severity_mismatch"],
                          alleged_object_part="rear_bumper", visible_object_part="rear_bumper",
                          severity="low", supporting_image_ids=["img_1"]),
        ],
    )
    assert r.fields["claim_status"] == "contradicted"


# --------------------------- valid_image independence ---------------------- #
def test_valid_image_independent_of_status_and_esm() -> None:
    # NEI status, evidence insufficient, but a clean usable image exists -> valid_image true.
    r = run(
        [make_image("img_1", visible_object="car")],
        [make_subclaim(verdict="insufficient", part_clearly_visible=False)],
    )
    assert r.fields["claim_status"] == "not_enough_information"
    assert r.fields["evidence_standard_met"] == "false"
    assert r.fields["valid_image"] == "true"


def test_clear_wrong_object_photo_is_valid() -> None:
    r = run(
        [make_image("img_1", visible_object="other")],
        [make_subclaim(alleged_object_part="box", verdict="contradict",
                       contradiction_reasons=["wrong_object"], part_clearly_visible=False,
                       severity="low", supporting_image_ids=["img_1"])],
        claim_object="package",
    )
    assert r.fields["valid_image"] == "true"  # clear, original -> usable for review


def test_non_original_only_set_is_invalid() -> None:
    r = run(
        [make_image("img_1", visible_object="car", non_original=True)],
        [make_subclaim(verdict="match", supporting_image_ids=["img_1"])],
    )
    assert r.fields["valid_image"] == "false"


def test_reuse_flagged_image_is_suspect_for_valid_image() -> None:
    r = run(
        [make_image("img_1", visible_object="car")],
        [make_subclaim(verdict="match", supporting_image_ids=["img_1"])],
        reuse_flagged_ids={"img_1"},
    )
    assert r.fields["valid_image"] == "false"
    assert "non_original_image" in r.fields["risk_flags"]


# ----------------------------- history & injection ------------------------- #
def test_history_propagates_without_changing_verdict() -> None:
    r = run(
        [make_image("img_1", visible_object="car", evidence_views=["part_view"])],
        [make_subclaim(verdict="match", supporting_image_ids=["img_1"])],
        history_flags={"user_history_risk"},
    )
    assert r.fields["claim_status"] == "supported"  # history did not flip it
    assert "user_history_risk" in r.fields["risk_flags"]
    assert "manual_review_required" in r.fields["risk_flags"]


def test_injection_adds_text_instruction_and_manual_review() -> None:
    r = run(
        [make_image("img_1", visible_object="car", evidence_views=["part_view"])],
        [make_subclaim(verdict="match", supporting_image_ids=["img_1"])],
        conversation_injection=True,
    )
    assert "text_instruction_present" in r.fields["risk_flags"]
    assert "manual_review_required" in r.fields["risk_flags"]


# ----------------------------- supporting image ids ------------------------ #
def test_invented_supporting_ids_dropped() -> None:
    r = run(
        [make_image("img_1", visible_object="car", evidence_views=["part_view"])],
        [make_subclaim(verdict="match", supporting_image_ids=["img_1", "img_999"])],
    )
    assert r.fields["supporting_image_ids"] == "img_1"
    assert "img_999" in r.diagnostics["dropped_invented_supporting_ids"]


def test_cited_unusable_image_is_dropped() -> None:
    # img_1 cited but unusable; img_2 is the usable image of the claimed object.
    r = run(
        [make_image("img_1", visible_object="car", usable_for_review=False),
         make_image("img_2", visible_object="car", evidence_views=["part_view"])],
        [make_subclaim(verdict="match", supporting_image_ids=["img_1"])],
        image_ids=["img_1", "img_2"],
    )
    assert "img_1" not in r.fields["supporting_image_ids"]
    assert "img_1" in r.diagnostics["unusable_cited_supporting_ids"]
    assert r.fields["supporting_image_ids"] == "img_2"


def test_supporting_follows_final_decision() -> None:
    # contradicted overall: cite the contradiction image, not the match image.
    r = run(
        [make_image("img_1", visible_object="car", evidence_views=["part_view"]),
         make_image("img_2", visible_object="car", evidence_views=["part_view"])],
        [
            make_subclaim(verdict="match", supporting_image_ids=["img_1"]),
            make_subclaim(verdict="contradict", contradiction_reasons=["severity_mismatch"],
                          alleged_object_part="rear_bumper", visible_object_part="rear_bumper",
                          severity="low", supporting_image_ids=["img_2"]),
        ],
        image_ids=["img_1", "img_2"],
    )
    assert r.fields["claim_status"] == "contradicted"
    assert r.fields["supporting_image_ids"] == "img_2"


# --------------------------- claim filtering / scope ----------------------- #
def test_invented_image_assessment_is_ignored() -> None:
    r = run(
        [make_image("img_1", visible_object="car", usable_for_review=False),
         make_image("img_99", visible_object="car", usable_for_review=True)],
        [make_subclaim(verdict="match", supporting_image_ids=["img_1"])],
        image_ids=["img_1"],
    )
    assert r.diagnostics["unknown_assessment_ids"] == ["img_99"]
    # img_99 must not make the set valid or satisfy evidence.
    assert r.fields["valid_image"] == "false"


def test_unrelated_view_cannot_satisfy_requirement() -> None:
    # Package contents claim; the only contents_view belongs to an unrelated object.
    r = run(
        [make_image("img_1", visible_object="other", evidence_views=["contents_view"])],
        [make_subclaim(alleged_issue_type="missing_part", alleged_object_part="contents",
                       visible_object_part="unknown", part_clearly_visible=False,
                       verdict="insufficient")],
        claim_object="package",
    )
    assert r.fields["evidence_standard_met"] == "false"


# ------------------------- contradiction reason rules ---------------------- #
def test_pure_damage_absent_no_claim_mismatch() -> None:
    r = run(
        [make_image("img_1", visible_object="car", evidence_views=["part_view"])],
        [make_subclaim(verdict="contradict", contradiction_reasons=["damage_absent"],
                       part_clearly_visible=True, visible_issue_type="none", severity="none",
                       supporting_image_ids=["img_1"])],
    )
    assert "damage_not_visible" in r.fields["risk_flags"]
    assert "claim_mismatch" not in r.fields["risk_flags"]


def test_mismatch_reason_sets_claim_mismatch() -> None:
    r = run(
        [make_image("img_1", visible_object="car", evidence_views=["part_view"])],
        [make_subclaim(verdict="contradict", contradiction_reasons=["severity_mismatch"],
                       severity="low", supporting_image_ids=["img_1"])],
    )
    assert "claim_mismatch" in r.fields["risk_flags"]


def test_wrong_object_forces_unknown_keeps_severity() -> None:
    r = run(
        [make_image("img_1", visible_object="other")],
        [make_subclaim(alleged_object_part="box", verdict="contradict",
                       contradiction_reasons=["wrong_object"], part_clearly_visible=False,
                       severity="low", supporting_image_ids=["img_1"])],
        claim_object="package",
    )
    assert r.fields["issue_type"] == "unknown"
    assert r.fields["object_part"] == "unknown"
    assert r.fields["severity"] == "low"
    assert r.fields["evidence_standard_met"] == "true"  # wrong-object bypass


def test_wrong_part_with_unrelated_object_not_sufficient() -> None:
    r = run(
        [make_image("img_1", visible_object="other")],
        [make_subclaim(alleged_object_part="door", verdict="contradict",
                       contradiction_reasons=["wrong_part"], part_clearly_visible=True,
                       severity="low", supporting_image_ids=["img_1"])],
        claim_object="car",
    )
    assert r.fields["evidence_standard_met"] == "false"  # no bypass for non-wrong-object


def test_contradiction_without_reason_becomes_insufficient() -> None:
    r = run(
        [make_image("img_1", visible_object="car")],
        [make_subclaim(verdict="contradict", contradiction_reasons=[],
                       supporting_image_ids=["img_1"])],
    )
    assert r.fields["claim_status"] == "not_enough_information"


def test_risk_flags_canonical_order() -> None:
    r = run(
        [make_image("img_1", visible_object="car", quality_flags=["blurry_image"])],
        [make_subclaim(verdict="contradict", contradiction_reasons=["severity_mismatch"],
                       severity="low", supporting_image_ids=["img_1"])],
        history_flags={"user_history_risk"},
    )
    flags = r.fields["risk_flags"].split(";")
    from orchestrate import config
    order_index = {f: i for i, f in enumerate(config.RISK_FLAGS_ORDER)}
    assert flags == sorted(flags, key=lambda f: order_index[f])


# ------------------------------- regressions ------------------------------- #
def test_regression_case_014_trackpad_no_damage() -> None:
    r = run(
        [make_image("img_1", visible_object="laptop", evidence_views=["part_view"])],
        [make_subclaim(alleged_issue_type="none", alleged_object_part="trackpad",
                       visible_issue_type="none", visible_object_part="trackpad",
                       part_clearly_visible=True, verdict="contradict",
                       contradiction_reasons=["damage_absent"], severity="none",
                       supporting_image_ids=["img_1"])],
        claim_object="laptop", history_flags={"user_history_risk"},
    )
    assert r.fields["claim_status"] == "contradicted"
    assert (r.fields["issue_type"], r.fields["object_part"], r.fields["severity"]) == (
        "none", "trackpad", "none")
    assert "damage_not_visible" in r.fields["risk_flags"]
    assert "claim_mismatch" not in r.fields["risk_flags"]
    assert r.fields["valid_image"] == "true"


def test_regression_case_019_wrong_object() -> None:
    r = run(
        [make_image("img_1", visible_object="other", evidence_views=["closeup"])],
        [make_subclaim(alleged_issue_type="crushed_packaging", alleged_object_part="box",
                       visible_issue_type="dent", visible_object_part="unknown",
                       part_clearly_visible=False, verdict="contradict",
                       contradiction_reasons=["wrong_object"], severity="low",
                       supporting_image_ids=["img_1"])],
        claim_object="package", history_flags={"user_history_risk"},
    )
    assert r.fields["claim_status"] == "contradicted"
    assert (r.fields["issue_type"], r.fields["object_part"], r.fields["severity"]) == (
        "unknown", "unknown", "low")
    assert "wrong_object" in r.fields["risk_flags"]
    assert "claim_mismatch" in r.fields["risk_flags"]
    assert r.fields["valid_image"] == "true"
    assert r.fields["evidence_standard_met"] == "true"


def test_esm_reason_names_actual_failing_subclaim() -> None:
    # Contradicted overall (decision = the contradiction subclaim), but a DIFFERENT subclaim
    # is the one whose evidence requirement fails -> the reason must name that subclaim.
    r = run(
        [make_image("img_1", visible_object="car", evidence_views=["part_view"])],
        [
            make_subclaim(verdict="contradict", contradiction_reasons=["severity_mismatch"],
                          alleged_object_part="rear_bumper", visible_object_part="rear_bumper",
                          severity="low", supporting_image_ids=["img_1"]),
            make_subclaim(verdict="match", alleged_issue_type="crack",
                          alleged_object_part="windshield", part_clearly_visible=False),
        ],
    )
    assert r.fields["evidence_standard_met"] == "false"
    reason = r.fields["evidence_standard_met_reason"]
    assert "windshield" in reason
    assert "GLASS_LIGHT_MIRROR" in reason
    assert "rear_bumper" not in reason


def test_fallback_row_preserves_risk_signals() -> None:
    r = run(
        [make_image("img_1", visible_object="car", quality_flags=["blurry_image"],
                    possible_manipulation=True, contains_text_instruction=True)],
        [],  # no subclaims -> safe fallback
        image_ids=["img_1"],
        reuse_flagged_ids={"img_1"},
        history_flags={"user_history_risk"},
        conversation_injection=True,
    )
    assert r.fields["claim_status"] == "not_enough_information"
    flags = r.fields["risk_flags"]
    for expected in ("blurry_image", "possible_manipulation", "non_original_image",
                     "text_instruction_present", "user_history_risk", "manual_review_required"):
        assert expected in flags, (expected, flags)


def test_requires_identity_selects_identity_requirement_all_verdicts() -> None:
    from orchestrate import requirements
    r = run(
        [make_image("img_1", visible_object="car", evidence_views=["wide_context"])],
        [
            make_subclaim(verdict="match", requires_identity_or_orientation=True,
                          supporting_image_ids=["img_1"]),
            make_subclaim(verdict="contradict", requires_identity_or_orientation=True,
                          contradiction_reasons=["wrong_side_or_orientation"], severity="low",
                          supporting_image_ids=["img_1"]),
            make_subclaim(verdict="insufficient", requires_identity_or_orientation=True,
                          part_clearly_visible=False),
        ],
        claim_object="car",
    )
    req_ids = {s["index"]: s["requirement_id"] for s in r.diagnostics["subclaims"]}
    assert all(rid == requirements.REQ_CAR_IDENTITY_OR_SIDE for rid in req_ids.values())


def test_reuse_flagged_plus_clean_image_is_valid() -> None:
    r = run(
        [make_image("img_1", visible_object="car"),
         make_image("img_2", visible_object="car", evidence_views=["part_view"])],
        [make_subclaim(verdict="match", supporting_image_ids=["img_2"])],
        image_ids=["img_1", "img_2"],
        reuse_flagged_ids={"img_1"},
    )
    # img_1 is reuse-suspect, but img_2 is an independent clean usable image.
    assert r.fields["valid_image"] == "true"
    assert "non_original_image" in r.fields["risk_flags"]


def test_regression_case_020_seal_not_torn_with_image_note() -> None:
    r = run(
        [make_image("img_1", visible_object="package", evidence_views=["part_view"],
                    contains_text_instruction=True),
         make_image("img_2", visible_object="package", evidence_views=["wide_context"])],
        [make_subclaim(alleged_issue_type="torn_packaging", alleged_object_part="seal",
                       visible_issue_type="none", visible_object_part="seal",
                       part_clearly_visible=True, verdict="contradict",
                       contradiction_reasons=["damage_absent"], severity="none",
                       supporting_image_ids=["img_1"])],
        claim_object="package", image_ids=["img_1", "img_2"],
        history_flags={"user_history_risk"},
    )
    assert r.fields["claim_status"] == "contradicted"
    assert (r.fields["issue_type"], r.fields["object_part"], r.fields["severity"]) == (
        "none", "seal", "none")
    assert "damage_not_visible" in r.fields["risk_flags"]
    assert "text_instruction_present" in r.fields["risk_flags"]
    assert "claim_mismatch" not in r.fields["risk_flags"]


# ----------- manual_review condition (v2: inconsistent dropped, wrong_object kept) ---------- #
def test_inconsistent_alone_does_not_add_manual_review() -> None:
    r = run(
        [make_image("img_1", visible_object="car", identity_consistency="inconsistent",
                    evidence_views=["part_view"])],
        [make_subclaim(verdict="match", supporting_image_ids=["img_1"])],
    )
    assert r.fields["claim_status"] == "supported"  # status unchanged
    assert "manual_review_required" not in r.fields["risk_flags"]


def test_wrong_object_adds_manual_review() -> None:
    r = run(
        [make_image("img_1", visible_object="other")],
        [make_subclaim(alleged_object_part="box", verdict="contradict",
                       contradiction_reasons=["wrong_object"], part_clearly_visible=False,
                       severity="low", supporting_image_ids=["img_1"])],
        claim_object="package",
    )
    assert "wrong_object" in r.fields["risk_flags"]
    assert "manual_review_required" in r.fields["risk_flags"]


def test_authenticity_history_injection_still_trigger_manual_review() -> None:
    base_img = make_image("img_1", visible_object="car", evidence_views=["part_view"])
    sub = make_subclaim(verdict="match", supporting_image_ids=["img_1"])
    # non-original image
    r1 = run([make_image("img_1", visible_object="car", non_original=True)], [sub])
    assert "manual_review_required" in r1.fields["risk_flags"]
    # possible manipulation
    r2 = run([make_image("img_1", visible_object="car", possible_manipulation=True)], [sub])
    assert "manual_review_required" in r2.fields["risk_flags"]
    # history
    r3 = run([base_img], [sub], history_flags={"manual_review_required"})
    assert "manual_review_required" in r3.fields["risk_flags"]
    # conversation injection
    r4 = run([base_img], [sub], conversation_injection=True)
    assert "manual_review_required" in r4.fields["risk_flags"]


def test_inconsistent_only_does_not_change_other_fields() -> None:
    sub = make_subclaim(verdict="match", visible_issue_type="dent", visible_object_part="door",
                        severity="medium", supporting_image_ids=["img_1"])
    consistent = run([make_image("img_1", visible_object="car", evidence_views=["part_view"],
                                 identity_consistency="consistent")], [sub])
    inconsistent = run([make_image("img_1", visible_object="car", evidence_views=["part_view"],
                                   identity_consistency="inconsistent")], [sub])
    for f in ("claim_status", "evidence_standard_met", "issue_type", "object_part",
              "severity", "valid_image"):
        assert consistent.fields[f] == inconsistent.fields[f], f
