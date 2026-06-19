"""Per-call telemetry: model, token usage, latency, retries, image count, and est. USD cost.

Cost is estimated from the per-model pricing table in :mod:`config`. For an unknown model
the cost is reported as *unavailable* (``cost_usd=None``) rather than silently priced as Opus.

Records contain only scalar metrics — never prompts, image bytes, conversation text, or
credentials — so the JSONL snapshot is safe to keep/share.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from . import config


def _usage_get(usage: Any, name: str) -> int:
    if usage is None:
        return 0
    if isinstance(usage, dict):
        val = usage.get(name)
    else:
        val = getattr(usage, name, None)
    return int(val) if val is not None else 0


def estimate_cost_usd(model: str, usage: Any) -> float | None:
    """Estimated USD cost for one call, or None if the model's pricing is unknown.

    Cache writes are billed at the 5-minute TTL rate (the TTL we use); cache reads at the
    read rate; the remaining input/output at base rates.
    """
    price = config.pricing_for(model)
    if price is None:
        return None
    inp = _usage_get(usage, "input_tokens")
    out = _usage_get(usage, "output_tokens")
    cw = _usage_get(usage, "cache_creation_input_tokens")
    cr = _usage_get(usage, "cache_read_input_tokens")
    total = (
        inp * price["input"]
        + out * price["output"]
        + cw * price["cache_write_5m"]
        + cr * price["cache_read"]
    )
    return total / 1_000_000.0


@dataclass
class CallRecord:
    case_id: str
    model: str
    cached: bool  # served from on-disk response cache (no API call)
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    latency_s: float = 0.0
    retry_count: int = 0
    image_count: int = 0
    cost_usd: float | None = None
    cost_available: bool = True
    error: str = ""  # short error class when the call failed (fallback row produced)


def make_record(
    case_id: str,
    model: str,
    usage: Any,
    latency_s: float,
    *,
    cached: bool = False,
    retry_count: int = 0,
    image_count: int = 0,
    error: str = "",
) -> CallRecord:
    cost = estimate_cost_usd(model, usage)
    return CallRecord(
        case_id=case_id,
        model=model,
        cached=cached,
        input_tokens=_usage_get(usage, "input_tokens"),
        output_tokens=_usage_get(usage, "output_tokens"),
        cache_creation_input_tokens=_usage_get(usage, "cache_creation_input_tokens"),
        cache_read_input_tokens=_usage_get(usage, "cache_read_input_tokens"),
        latency_s=round(latency_s, 4),
        retry_count=retry_count,
        image_count=image_count,
        cost_usd=cost,
        cost_available=cost is not None,
        error=error,
    )


class TelemetryLog:
    def __init__(self) -> None:
        self.records: list[CallRecord] = []

    def add(self, record: CallRecord) -> None:
        self.records.append(record)

    def summary(self) -> dict[str, Any]:
        n = len(self.records)
        cached = sum(1 for r in self.records if r.cached)
        errors = sum(1 for r in self.records if r.error)
        costs = [r.cost_usd for r in self.records if r.cost_usd is not None]
        all_priced = all(r.cost_available for r in self.records) if self.records else True
        return {
            "calls": n,
            "cached_calls": cached,
            "api_calls": n - cached,
            "errors": errors,
            "input_tokens": sum(r.input_tokens for r in self.records),
            "output_tokens": sum(r.output_tokens for r in self.records),
            "cache_creation_input_tokens": sum(r.cache_creation_input_tokens for r in self.records),
            "cache_read_input_tokens": sum(r.cache_read_input_tokens for r in self.records),
            "images_processed": sum(r.image_count for r in self.records),
            "total_retries": sum(r.retry_count for r in self.records),
            "total_latency_s": round(sum(r.latency_s for r in self.records), 3),
            "mean_latency_s": round(sum(r.latency_s for r in self.records) / n, 3) if n else 0.0,
            "total_cost_usd": round(sum(costs), 6) if costs else 0.0,
            "cost_available_for_all_calls": all_priced,
        }

    def write_jsonl(self, path: Path) -> None:
        """Write a complete-run snapshot atomically (overwrites any prior snapshot).

        This is intentionally a full-run snapshot, not append-only, so a re-run reproduces a
        clean, consistent file rather than accumulating stale records.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for r in self.records:
                f.write(json.dumps(asdict(r)) + "\n")
        os.replace(tmp, path)
