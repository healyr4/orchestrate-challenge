"""Production-hardening: fail-closed main(), stale-output removal, strict output validation.

All offline — production paths are driven with fakes/mocks; no VLM/network/images run.
"""
from __future__ import annotations

import csv
from pathlib import Path

import pytest

import main as production_main
from orchestrate import dataio
from orchestrate.images import ReuseRegistry
from orchestrate.pipeline import ClaimResult, process_claim
from orchestrate.schema import ClaimAnalysis
from orchestrate.telemetry import make_record
from orchestrate.vlm import VLMResult

_UNSET = object()


def _write_claims(path: Path, claims: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["user_id", "image_paths", "user_claim", "claim_object"])
        w.writeheader()
        w.writerows(claims)


def _claimrow(user_id="u1", image_paths="images/test/case_1/img_1.jpg", user_claim="c", claim_object="car"):
    return dataio.ClaimRow(user_id, image_paths, user_claim, claim_object)


def _ok_row(claim: dataio.ClaimRow, **over) -> dict:
    base = dict(
        user_id=claim.user_id, image_paths=claim.image_paths, user_claim=claim.user_claim,
        claim_object=claim.claim_object, evidence_standard_met="true",
        evidence_standard_met_reason="r", risk_flags="none", issue_type="dent",
        object_part="door", claim_status="supported", claim_status_justification="j",
        supporting_image_ids="img_1", valid_image="true", severity="medium",
    )
    base.update(over)
    return base


def _result(claim, index, *, error="", image_errors=None, row=None, analysis=_UNSET) -> ClaimResult:
    rr = row or _ok_row(claim)
    if analysis is _UNSET:
        analysis = ClaimAnalysis(images=[], subclaims=[])
    return ClaimResult(
        case_id=f"case_{index + 1}",
        rules_row=rr,
        vlm_only_row=rr,
        telemetry=make_record(
            case_id=f"case_{index + 1}", model="claude-opus-4-8", usage={}, latency_s=0.0,
            cached=False, retry_count=0, image_count=len(claim.image_path_list()), error=error,
        ),
        diagnostics={},
        analysis=analysis,
        image_errors=image_errors or [],
    )


def _run(tmp_path, monkeypatch, claims, stub):
    monkeypatch.setattr(production_main.paths, "TELEMETRY_DIR", tmp_path / "telem")
    cp = tmp_path / "claims.csv"
    _write_claims(cp, claims)
    out = tmp_path / "output.csv"
    monkeypatch.setattr(production_main, "process_claim", stub)
    rc = production_main.main(["--claims", str(cp), "--output", str(out), "--no-cache",
                              "--dataset-dir", str(tmp_path)])
    return rc, out


_ONE_CLAIM = [dict(user_id="u1", image_paths="images/test/case_1/img_1.jpg", user_claim="c", claim_object="car")]


# --------------------------- pipeline preserves None ----------------------- #
class _NoAnalysisVLM:
    model = "claude-opus-4-8"

    def analyze(self, **kwargs) -> VLMResult:
        return VLMResult(analysis=None, usage={}, cached=False, retry_count=0, error="")


def test_pipeline_preserves_none_analysis(tmp_path) -> None:
    # No telemetry error, but the VLM returned no parsed analysis -> ClaimResult.analysis is None.
    claim = dataio.ClaimRow("u1", "", "c", "car")
    res = process_claim(claim, 0, vlm=_NoAnalysisVLM(), requirements={}, history={},
                        reuse_registry=ReuseRegistry(), dataset_dir=tmp_path)
    assert res.analysis is None


# ----------------------------- fail-closed main() -------------------------- #
def test_api_or_parse_failure_returns_nonzero_no_output(tmp_path, monkeypatch) -> None:
    rc, out = _run(tmp_path, monkeypatch, _ONE_CLAIM,
                   lambda claim, i, **k: _result(claim, i, error="BadRequestError"))
    assert rc == 1
    assert not out.exists()


def test_exhausted_retry_failure_returns_nonzero(tmp_path, monkeypatch) -> None:
    rc, out = _run(tmp_path, monkeypatch, _ONE_CLAIM,
                   lambda claim, i, **k: _result(claim, i, error="RateLimitError"))
    assert rc == 1
    assert not out.exists()


def test_missing_parsed_analysis_returns_nonzero(tmp_path, monkeypatch) -> None:
    rc, out = _run(tmp_path, monkeypatch, _ONE_CLAIM,
                   lambda claim, i, **k: _result(claim, i, analysis=None))
    assert rc == 1
    assert not out.exists()


def test_all_images_failed_returns_nonzero(tmp_path, monkeypatch) -> None:
    rc, out = _run(tmp_path, monkeypatch, _ONE_CLAIM,
                   lambda claim, i, **k: _result(claim, i,
                       image_errors=[{"image_id": "img_1", "error": "decode_error"}]))
    assert rc == 1
    assert not out.exists()


def test_partial_image_failure_is_not_fatal(tmp_path, monkeypatch) -> None:
    claims = [dict(user_id="u1", image_paths="images/test/case_1/img_1.jpg;images/test/case_1/img_2.jpg",
                   user_claim="c", claim_object="car")]
    rc, out = _run(tmp_path, monkeypatch, claims,
                   lambda claim, i, **k: _result(claim, i,
                       image_errors=[{"image_id": "img_2", "error": "decode_error"}]))
    assert rc == 0
    assert out.exists()


def test_duplicate_error_records_do_not_fake_all_images_failed(tmp_path, monkeypatch) -> None:
    claims = [
        dict(
            user_id="u1",
            image_paths=(
                "images/test/case_1/img_1.jpg;"
                "images/test/case_1/img_2.jpg"
            ),
            user_claim="c",
            claim_object="car",
        )
    ]

    duplicate_errors = [
        {"image_id": "img_1", "error": "decode_error"},
        {"image_id": "img_1", "error": "decode_error"},
    ]

    rc, out = _run(
        tmp_path,
        monkeypatch,
        claims,
        lambda claim, i, **kwargs: _result(
            claim,
            i,
            image_errors=duplicate_errors,
        ),
    )

    assert rc == 0
    assert out.exists()


def test_stale_output_removed_after_failed_run(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(production_main.paths, "TELEMETRY_DIR", tmp_path / "telem")
    cp = tmp_path / "claims.csv"
    _write_claims(cp, _ONE_CLAIM)
    out = tmp_path / "output.csv"
    out.write_text("STALE,old,result\n", encoding="utf-8")  # pre-existing prior output
    monkeypatch.setattr(production_main, "process_claim",
                        lambda claim, i, **k: _result(claim, i, error="APITimeoutError"))
    rc = production_main.main(["--claims", str(cp), "--output", str(out), "--no-cache",
                              "--dataset-dir", str(tmp_path)])
    assert rc == 1
    assert not out.exists()  # stale file must not survive a failed run


def test_invalid_final_row_returns_nonzero_and_removes_stale_output(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        production_main.paths,
        "TELEMETRY_DIR",
        tmp_path / "telem",
    )

    claims_path = tmp_path / "claims.csv"
    _write_claims(claims_path, _ONE_CLAIM)

    output_path = tmp_path / "output.csv"
    output_path.write_text("STALE,old,result\n", encoding="utf-8")

    monkeypatch.setattr(
        production_main,
        "process_claim",
        lambda claim, i, **kwargs: _result(
            claim,
            i,
            row=_ok_row(claim, claim_status="invalid_status"),
        ),
    )

    rc = production_main.main(
        [
            "--claims",
            str(claims_path),
            "--output",
            str(output_path),
            "--no-cache",
            "--dataset-dir",
            str(tmp_path),
        ]
    )

    assert rc == 1
    assert not output_path.exists()


def test_successful_run_writes_atomically(tmp_path, monkeypatch) -> None:
    rc, out = _run(tmp_path, monkeypatch, _ONE_CLAIM, lambda claim, i, **k: _result(claim, i))
    assert rc == 0
    assert out.exists()
    assert not out.with_suffix(".csv.tmp").exists()  # no leftover temp
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == 1 and rows[0]["claim_status"] == "supported"
    assert list(rows[0].keys()) == dataio.config.OUTPUT_COLUMNS  # exact 14 cols, in order


# --------------------------- strict output validation ---------------------- #
def test_invalid_enum_rejected() -> None:
    c = _claimrow()
    with pytest.raises(ValueError):
        dataio.validate_output_rows([_ok_row(c, claim_status="bogus")], 1, [c])


def test_invalid_boolean_rejected() -> None:
    c = _claimrow()
    with pytest.raises(ValueError):
        dataio.validate_output_rows([_ok_row(c, valid_image="yes")], 1, [c])


def test_invalid_list_token_rejected() -> None:
    c = _claimrow()
    with pytest.raises(ValueError):
        dataio.validate_output_rows([_ok_row(c, risk_flags="not_a_flag")], 1, [c])


def test_none_mixed_with_tokens_rejected() -> None:
    c = _claimrow()
    with pytest.raises(ValueError):
        dataio.validate_output_rows([_ok_row(c, risk_flags="none;user_history_risk")], 1, [c])


def test_empty_list_token_rejected() -> None:
    c = _claimrow()
    with pytest.raises(ValueError):
        dataio.validate_output_rows([_ok_row(c, risk_flags="blurry_image;")], 1, [c])


def test_foreign_supporting_image_id_rejected() -> None:
    c = _claimrow()  # only img_1 belongs to this claim
    with pytest.raises(ValueError):
        dataio.validate_output_rows([_ok_row(c, supporting_image_ids="img_9")], 1, [c])


def test_duplicate_supporting_image_id_rejected() -> None:
    c = _claimrow(image_paths="images/test/case_1/img_1.jpg;images/test/case_1/img_2.jpg")
    with pytest.raises(ValueError):
        dataio.validate_output_rows([_ok_row(c, supporting_image_ids="img_1;img_1")], 1, [c])


def test_row_misaligned_with_input_claim_rejected() -> None:
    c = _claimrow(user_claim="real claim")
    with pytest.raises(ValueError):
        dataio.validate_output_rows([_ok_row(c, user_claim="tampered")], 1, [c])


def test_duplicate_user_ids_across_distinct_claims_allowed() -> None:
    c1 = _claimrow(user_id="u1", image_paths="images/test/case_1/img_1.jpg", user_claim="a")
    c2 = _claimrow(user_id="u1", image_paths="images/test/case_2/img_1.jpg", user_claim="b")
    dataio.validate_output_rows([_ok_row(c1), _ok_row(c2)], 2, [c1, c2])  # same user, 2 claims -> OK
