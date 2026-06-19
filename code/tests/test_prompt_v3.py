"""v3 prompt-content + cache-version regression checks (offline, no network)."""
from __future__ import annotations

from orchestrate import config, vlm
from orchestrate.prompts import SYSTEM_PROMPT


def test_candidate_a_identity_wording_rendered() -> None:
    normalized = " ".join(SYSTEM_PROMPT.split())
    assert "unique identifier differs" in normalized
    assert "multiple STABLE non-damage characteristics clearly conflict" in normalized
    assert "make/model/body style" in normalized
    assert "seal/tape condition" in normalized
    assert "blur-induced colour" in normalized
    assert "package opening state" in normalized
    assert 'use "not_assessable"' in normalized


def test_candidate_b_compatible_damage_wording_rendered() -> None:
    normalized = " ".join(SYSTEM_PROMPT.split())
    assert "Compatible damage" in normalized
    assert "shattered glass still establishes that glass is cracked" in normalized
    assert "severity_mismatch ONLY when the claimant explicitly limits" in normalized


def test_prompt_version_is_v3() -> None:
    assert config.PROMPT_VERSION == "v3"


def test_cache_key_changes_with_prompt_version(monkeypatch) -> None:
    args = dict(
        image_hashes=["h"],
        claim_text="c",
        claim_object="car",
        requirements_text="r",
        history_context="",
        model="claude-opus-4-8",
        prompt_text="p",
        schema_json="s",
        inference_signature="i",
    )
    monkeypatch.setattr(config, "PROMPT_VERSION", "v2")
    key_v2 = vlm.build_cache_key(**args)
    monkeypatch.setattr(config, "PROMPT_VERSION", "v3")
    key_v3 = vlm.build_cache_key(**args)
    assert key_v2 != key_v3
