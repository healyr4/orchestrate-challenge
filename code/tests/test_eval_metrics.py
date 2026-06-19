"""Risk-flag metric correctness in the evaluation scorer (offline)."""
from __future__ import annotations

import pytest

import evaluation.main as evalmain


def _row(risk_flags: str = "none", claim_status: str = "supported") -> dict:
    return {
        "evidence_standard_met": "true",
        "issue_type": "dent",
        "object_part": "door",
        "claim_status": claim_status,
        "valid_image": "true",
        "severity": "medium",
        "risk_flags": risk_flags,
    }


def _pair(expected_flags: str, predicted_flags: str) -> tuple[dict, dict]:
    return _row(expected_flags), _row(predicted_flags)


def test_all_none_row_exact_match_no_positives() -> None:
    m = evalmain._score([_pair("none", "none")])
    assert m["risk_flags_exact_match_accuracy"] == 1.0
    # No positive labels -> micro metrics are 0 (not redefined to 1).
    assert m["risk_flags_micro_precision"] == 0.0
    assert m["risk_flags_micro_recall"] == 0.0
    assert m["risk_flags_micro_f1"] == 0.0


def test_correct_positive_flag() -> None:
    m = evalmain._score([_pair("blurry_image", "blurry_image")])
    assert m["risk_flags_micro_precision"] == 1.0
    assert m["risk_flags_micro_recall"] == 1.0
    assert m["risk_flags_micro_f1"] == 1.0
    assert m["risk_flags_exact_match_accuracy"] == 1.0


def test_false_positive_flag() -> None:
    m = evalmain._score([_pair("none", "blurry_image")])
    assert m["risk_flags_micro_precision"] == 0.0  # tp=0, fp=1
    assert m["risk_flags_exact_match_accuracy"] == 0.0


def test_missed_expected_flag() -> None:
    m = evalmain._score([_pair("blurry_image", "none")])
    assert m["risk_flags_micro_recall"] == 0.0  # tp=0, fn=1
    assert m["risk_flags_exact_match_accuracy"] == 0.0


def test_dataset_level_micro_f1_is_aggregated_not_averaged() -> None:
    # Row A: expected {a,b}, predicted {a,c} -> tp=1, fp=1, fn=1
    # Row B: expected {d},   predicted {d}   -> tp=1
    # Dataset totals: tp=2, fp=1, fn=1 -> precision=recall=f1=2/3
    rows = [
        _pair("blurry_image;wrong_object", "blurry_image;claim_mismatch"),
        _pair("user_history_risk", "user_history_risk"),
    ]
    m = evalmain._score(rows)
    assert m["risk_flags_micro_precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["risk_flags_micro_recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["risk_flags_micro_f1"] == pytest.approx(2 / 3, abs=1e-4)
    # exact match: row A differs, row B matches -> 0.5
    assert m["risk_flags_exact_match_accuracy"] == 0.5
