"""CSV I/O: validation, exact header order, quoting, atomic replace, history parsing."""
from __future__ import annotations

import csv
from pathlib import Path

import pytest

from orchestrate import config, dataio


def _row(**over: str) -> dict[str, str]:
    base = {c: "x" for c in config.OUTPUT_COLUMNS}
    base.update(over)
    return base


def test_validate_missing_column_raises() -> None:
    bad = _row()
    del bad["severity"]
    with pytest.raises(ValueError):
        dataio.validate_output_rows([bad])


def test_validate_extra_column_raises() -> None:
    bad = _row()
    bad["surprise"] = "1"
    with pytest.raises(ValueError):
        dataio.validate_output_rows([bad])


def test_validate_row_count_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        dataio.validate_output_rows([_row()], expected_count=2)


def test_write_output_exact_header_order(tmp_path: Path) -> None:
    out = tmp_path / "output.csv"
    dataio.write_output([_row()], out, expected_count=1)
    with open(out, newline="", encoding="utf-8") as f:
        header = next(csv.reader(f))
    assert header == config.OUTPUT_COLUMNS


def test_write_output_quotes_commas_and_newlines(tmp_path: Path) -> None:
    out = tmp_path / "output.csv"
    tricky = _row(
        user_claim="Customer: hi, there\nSupport: ok; done",
        claim_status_justification="a, b, c",
    )
    dataio.write_output([tricky], out, expected_count=1)
    with open(out, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["user_claim"] == "Customer: hi, there\nSupport: ok; done"
    assert rows[0]["claim_status_justification"] == "a, b, c"


def test_failed_validation_leaves_existing_file_unchanged(tmp_path: Path) -> None:
    out = tmp_path / "output.csv"
    dataio.write_output([_row(claim_status="supported")], out, expected_count=1)
    original = out.read_bytes()
    bad = _row()
    del bad["valid_image"]
    with pytest.raises(ValueError):
        dataio.write_output([bad], out)
    # no temp leftover, original intact
    assert out.read_bytes() == original
    assert not (tmp_path / "output.csv.tmp").exists()


def test_successful_write_replaces_previous(tmp_path: Path) -> None:
    out = tmp_path / "output.csv"
    dataio.write_output([_row(claim_status="supported")], out, expected_count=1)
    dataio.write_output([_row(claim_status="contradicted")], out, expected_count=1)
    with open(out, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["claim_status"] == "contradicted"


def test_read_user_history_parses_flags_excluding_none(tmp_path: Path) -> None:
    hist = tmp_path / "user_history.csv"
    with open(hist, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(["user_id", "past_claim_count", "accept_claim", "manual_review_claim",
                    "rejected_claim", "last_90_days_claim_count", "history_flags",
                    "history_summary"])
        w.writerow(["user_1", "2", "2", "0", "0", "1", "none", "clean"])
        w.writerow(["user_2", "5", "2", "2", "1", "3",
                    "user_history_risk;manual_review_required", "risky"])
    parsed = dataio.read_user_history(hist)
    assert parsed["user_1"].history_flags == set()  # "none" excluded
    assert parsed["user_2"].history_flags == {"user_history_risk", "manual_review_required"}


def test_read_claims_and_image_path_list(tmp_path: Path) -> None:
    claims = tmp_path / "claims.csv"
    with open(claims, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(["user_id", "image_paths", "user_claim", "claim_object"])
        w.writerow(["user_1", "images/a/img_1.jpg;images/a/.DS_Store", "hi", "car"])
    rows = dataio.read_claims(claims)
    assert len(rows) == 1
    assert rows[0].image_path_list() == ["images/a/img_1.jpg"]  # .DS_Store filtered
