"""Prove the schema's Literal/enum values stay aligned with config allowed-values,
and that the generated JSON schema meets Anthropic structured-output requirements.
"""
from __future__ import annotations

from collections.abc import Iterator
from typing import get_args

from orchestrate import config, schema


def test_issue_type_literal_matches_config() -> None:
    assert set(get_args(schema.IssueTypeLit)) == set(config.ISSUE_TYPES)


def test_severity_literal_matches_config() -> None:
    assert set(get_args(schema.SeverityLit)) == set(config.SEVERITIES)


def test_quality_flag_literal_matches_config() -> None:
    assert set(get_args(schema.QualityFlagLit)) == set(config.QUALITY_FLAGS)


def test_verdict_literal_matches_config() -> None:
    assert set(get_args(schema.VerdictLit)) == set(config.VERDICTS)


def test_visible_object_includes_all_claim_objects() -> None:
    # Every real claim object must be representable, plus other/unknown.
    assert set(config.CLAIM_OBJECTS).issubset(set(schema.VISIBLE_OBJECTS))
    assert {"other", "unknown"}.issubset(set(schema.VISIBLE_OBJECTS))


def test_identity_consistency_values() -> None:
    assert schema.IDENTITY_CONSISTENCY == ("consistent", "inconsistent", "not_assessable")


def test_contradiction_reasons_values() -> None:
    assert set(schema.CONTRADICTION_REASONS) == {
        "wrong_object",
        "wrong_part",
        "wrong_side_or_orientation",
        "wrong_issue_type",
        "severity_mismatch",
        "quantity_mismatch",
        "damage_absent",
        "other",
    }


def _iter_object_schemas(js: dict) -> Iterator[tuple[str, dict]]:
    yield "ClaimAnalysis", js
    for name, d in js.get("$defs", {}).items():
        yield name, d


def test_json_schema_is_strict_for_structured_outputs() -> None:
    js = schema.ClaimAnalysis.model_json_schema()
    for name, d in _iter_object_schemas(js):
        if d.get("type") == "object" or "properties" in d:
            assert d.get("additionalProperties") is False, f"{name} missing additionalProperties:false"
            props = set(d.get("properties", {}).keys())
            req = set(d.get("required", []))
            assert props == req, f"{name} has non-required fields: {props - req}"
