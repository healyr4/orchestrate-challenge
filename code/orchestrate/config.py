"""Allowed values, output schema, model/runtime config, and versions.

All allowed-value lists come verbatim from ``problem_statement.md``. These are the
single source of truth for normalization/clamping elsewhere in the package.
"""
from __future__ import annotations

import json
import os

# --------------------------------------------------------------------------- #
# Output contract (problem_statement.md "Required columns, in order")
# --------------------------------------------------------------------------- #
OUTPUT_COLUMNS: list[str] = [
    "user_id",
    "image_paths",
    "user_claim",
    "claim_object",
    "evidence_standard_met",
    "evidence_standard_met_reason",
    "risk_flags",
    "issue_type",
    "object_part",
    "claim_status",
    "claim_status_justification",
    "supporting_image_ids",
    "valid_image",
    "severity",
]

INPUT_COLUMNS: list[str] = ["user_id", "image_paths", "user_claim", "claim_object"]

# --------------------------------------------------------------------------- #
# Allowed values
# --------------------------------------------------------------------------- #
CLAIM_OBJECTS: tuple[str, ...] = ("car", "laptop", "package")

CLAIM_STATUSES: tuple[str, ...] = (
    "supported",
    "contradicted",
    "not_enough_information",
)

ISSUE_TYPES: tuple[str, ...] = (
    "dent",
    "scratch",
    "crack",
    "glass_shatter",
    "broken_part",
    "missing_part",
    "torn_packaging",
    "crushed_packaging",
    "water_damage",
    "stain",
    "none",
    "unknown",
)

SEVERITIES: tuple[str, ...] = ("none", "low", "medium", "high", "unknown")

OBJECT_PARTS: dict[str, tuple[str, ...]] = {
    "car": (
        "front_bumper",
        "rear_bumper",
        "door",
        "hood",
        "windshield",
        "side_mirror",
        "headlight",
        "taillight",
        "fender",
        "quarter_panel",
        "body",
        "unknown",
    ),
    "laptop": (
        "screen",
        "keyboard",
        "trackpad",
        "hinge",
        "lid",
        "corner",
        "port",
        "base",
        "body",
        "unknown",
    ),
    "package": (
        "box",
        "package_corner",
        "package_side",
        "seal",
        "label",
        "contents",
        "item",
        "unknown",
    ),
}

# Risk flags, in the canonical emission order used when serializing ``risk_flags``.
RISK_FLAGS_ORDER: tuple[str, ...] = (
    "blurry_image",
    "cropped_or_obstructed",
    "low_light_or_glare",
    "wrong_angle",
    "wrong_object",
    "wrong_object_part",
    "damage_not_visible",
    "claim_mismatch",
    "possible_manipulation",
    "non_original_image",
    "text_instruction_present",
    "user_history_risk",
    "manual_review_required",
)
RISK_FLAGS: frozenset[str] = frozenset(RISK_FLAGS_ORDER) | {"none"}

# Image-quality flags the VLM may emit per image (subset of risk flags).
QUALITY_FLAGS: tuple[str, ...] = (
    "blurry_image",
    "cropped_or_obstructed",
    "low_light_or_glare",
    "wrong_angle",
)

# Per-subclaim verdict vocabulary (internal, not an output column).
VERDICTS: tuple[str, ...] = ("match", "contradict", "insufficient")

# --------------------------------------------------------------------------- #
# Model / runtime configuration
# --------------------------------------------------------------------------- #
DEFAULT_MODEL = "claude-opus-4-8"


def get_model() -> str:
    """Model id. Fixed default per challenge policy; overridable via env."""
    return os.environ.get("ORCHESTRATE_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


# Default output cap. Generation stays deterministic: no sampling params, and
# thinking is omitted entirely (we never send `thinking` when it is disabled).
DEFAULT_MAX_TOKENS = 8192

# Effort levels accepted by Anthropic's output_config.effort.
_VALID_EFFORTS: frozenset[str] = frozenset({"low", "medium", "high", "xhigh", "max"})


def get_inference_config() -> dict[str, object]:
    """API kwargs that control generation, read from the environment at call time.

    Returns only keys that should be spread into the request as-is — never None and
    never unsupported values. `thinking` is omitted (disabled by omission). If
    ORCHESTRATE_EFFORT is a valid level it is mapped to the Anthropic
    ``output_config={"effort": ...}`` structure.
    """
    kwargs: dict[str, object] = {"max_tokens": DEFAULT_MAX_TOKENS}
    effort = os.environ.get("ORCHESTRATE_EFFORT", "").strip().lower()
    if effort and effort not in _VALID_EFFORTS:
        raise ValueError(f"Invalid ORCHESTRATE_EFFORT: {effort}")
    if effort in _VALID_EFFORTS:
        kwargs["output_config"] = {"effort": effort}
    return kwargs


def inference_cache_signature() -> str:
    """Canonical string form of the inference config, for the response-cache key."""
    return json.dumps(get_inference_config(), sort_keys=True)


# USD per 1M tokens, by model. Cache writes are priced by TTL (5-minute vs 1-hour);
# cache reads are ~0.1x input. Used only for cost estimation in telemetry.
PRICING_USD_PER_MTOK: dict[str, dict[str, float]] = {
    "claude-opus-4-8": {"input": 5.0, "output": 25.0, "cache_write_5m": 6.25, "cache_write_1h": 10.0, "cache_read": 0.5},
    "claude-opus-4-7": {"input": 5.0, "output": 25.0, "cache_write_5m": 6.25, "cache_write_1h": 10.0, "cache_read": 0.5},
    "claude-sonnet-4-6": {"input": 3.0, "output": 15.0, "cache_write_5m": 3.75, "cache_write_1h": 6.0, "cache_read": 0.3},
    "claude-haiku-4-5": {"input": 1.0, "output": 5.0, "cache_write_5m": 1.25, "cache_write_1h": 2.0, "cache_read": 0.1},
}


def pricing_for(model: str) -> dict[str, float] | None:
    """Return pricing for a KNOWN model, or None if unknown.

    We never silently fall back to another model's prices: callers (telemetry) must
    treat None as 'cost unavailable' for that call rather than reporting a wrong cost.
    """
    return PRICING_USD_PER_MTOK.get(model)


# --------------------------------------------------------------------------- #
# Versions — human-readable tags for prompt/schema iterations. These are NOT the
# sole cache discriminators: the on-disk response cache key also hashes the actual
# rendered prompt text and the generated Pydantic JSON schema, so any real change
# invalidates cached responses even if these tags are not bumped. Bump them anyway
# when making a deliberate, documented revision.
# --------------------------------------------------------------------------- #
PROMPT_VERSION = "v3"
SCHEMA_VERSION = "v1"
# Bumped when the image-preprocessing (resize/transcode) policy changes. Only affects the cache
# key for images we actually transform; pass-through images keep their original-bytes SHA so
# existing valid cache entries remain usable.
IMAGE_PREPROCESS_VERSION = "p1"
