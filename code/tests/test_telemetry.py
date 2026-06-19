"""Telemetry: cost estimation, summaries, and safe JSONL snapshot."""
from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

from orchestrate import telemetry
from orchestrate.telemetry import CallRecord, TelemetryLog, make_record


@dataclass
class _SdkUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0


def test_cost_known_model_dict_and_object() -> None:
    usage_dict = {"input_tokens": 2000, "output_tokens": 1000}
    usage_obj = _SdkUsage(input_tokens=2000, output_tokens=1000)
    # opus-4-8: $5/MTok in, $25/MTok out -> (2000*5 + 1000*25)/1e6 = 0.035
    expected = (2000 * 5 + 1000 * 25) / 1_000_000
    assert telemetry.estimate_cost_usd("claude-opus-4-8", usage_dict) == expected
    assert telemetry.estimate_cost_usd("claude-opus-4-8", usage_obj) == expected


def test_cost_includes_cache_read_and_write() -> None:
    usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_creation_input_tokens": 1_000_000,
        "cache_read_input_tokens": 1_000_000,
    }
    # opus-4-8: cache_write_5m=6.25, cache_read=0.5 -> 6.25 + 0.5 = 6.75
    assert telemetry.estimate_cost_usd("claude-opus-4-8", usage) == 6.75


def test_unknown_model_cost_unavailable() -> None:
    rec = make_record("c1", "mystery-model", {"input_tokens": 100}, 1.0)
    assert rec.cost_usd is None
    assert rec.cost_available is False


def test_counts_preserved_and_api_calls_excludes_cached() -> None:
    log = TelemetryLog()
    log.add(make_record("c1", "claude-opus-4-8", _SdkUsage(input_tokens=10, output_tokens=5),
                         1.2, retry_count=2, image_count=3))
    log.add(make_record("c2", "claude-opus-4-8", None, 0.0, cached=True, image_count=1))
    s = log.summary()
    assert s["calls"] == 2
    assert s["cached_calls"] == 1
    assert s["api_calls"] == 1  # cached excluded
    assert s["total_retries"] == 2
    assert s["images_processed"] == 4
    assert s["cost_available_for_all_calls"] is True


def test_summary_flags_unavailable_cost() -> None:
    log = TelemetryLog()
    log.add(make_record("c1", "unknown", {"input_tokens": 1}, 0.1))
    assert log.summary()["cost_available_for_all_calls"] is False


def test_jsonl_snapshot_has_no_sensitive_fields(tmp_path: Path) -> None:
    log = TelemetryLog()
    log.add(make_record("c1", "claude-opus-4-8", {"input_tokens": 5}, 0.2, image_count=2))
    out = tmp_path / "telemetry.jsonl"
    log.write_jsonl(out)
    allowed = {f.name for f in fields(CallRecord)}
    forbidden = {"prompt", "system", "images", "image_b64", "base64", "user_claim",
                 "conversation", "api_key", "messages"}
    for line in out.read_text().splitlines():
        obj = json.loads(line)
        assert set(obj.keys()) == allowed
        assert not (set(obj.keys()) & forbidden)
