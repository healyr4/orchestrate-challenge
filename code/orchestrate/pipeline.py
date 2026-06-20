"""Per-claim orchestration: load images, call the VLM once, produce BOTH serializations.

The same ``ClaimAnalysis`` feeds the rules config (``aggregate``) and the VLM-only contrast
config (``serialize_vlm_only``), so the two-configuration evaluation compares them on identical
model responses. User history is applied to risk flags only — never sent to the model.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import aggregate, injection, prompts, serialize_vlm_only
from . import requirements as reqs
from .dataio import ClaimRow, HistoryRow
from .images import ImageData, ReuseRegistry, image_id_from_path, load_image
from .prompts import SYSTEM_PROMPT
from .schema import ClaimAnalysis
from .telemetry import CallRecord, make_record
from .vlm import VLMClient


def requirements_text_for(claim_object: str, requirements: dict[str, reqs.Requirement]) -> str:
    """The applicable evidence-requirement sentences for a claim object (object-specific + all)."""
    lines = []
    for req in requirements.values():
        if req.claim_object in (claim_object, "all"):
            lines.append(f"- {req.requirement_id}: {req.minimum_image_evidence}")
    return "\n".join(lines)


def case_id_for(claim: ClaimRow, index: int) -> str:
    paths = claim.image_path_list()
    if paths:
        parent = Path(paths[0]).parent.name
        if parent:
            return parent
    return f"row_{index}"


def _output_row(claim: ClaimRow, fields: dict[str, str]) -> dict[str, str]:
    return {
        "user_id": claim.user_id,
        "image_paths": claim.image_paths,
        "user_claim": claim.user_claim,
        "claim_object": claim.claim_object,
        **fields,
    }


@dataclass
class ClaimResult:
    case_id: str
    rules_row: dict[str, str]
    vlm_only_row: dict[str, str]
    telemetry: CallRecord
    diagnostics: dict[str, Any]
    analysis: ClaimAnalysis | None = None
    image_errors: list[dict[str, str]] = field(default_factory=list)


def process_claim(
    claim: ClaimRow,
    index: int,
    *,
    vlm: VLMClient,
    requirements: dict[str, reqs.Requirement],
    history: dict[str, HistoryRow],
    reuse_registry: ReuseRegistry,
    dataset_dir: Path | None = None,
) -> ClaimResult:
    case_id = case_id_for(claim, index)
    claim_object = claim.claim_object
    referenced_ids = [image_id_from_path(p) for p in claim.image_path_list()]

    # Load images (fail-soft); only decodable images are sent to the model.
    loaded: list[ImageData] = []
    image_errors: list[dict[str, str]] = []
    for path in claim.image_path_list():
        im = load_image(path, dataset_dir)
        if im.exists:
            loaded.append(im)
        else:
            image_errors.append({"image_id": im.image_id, "error": im.error})

    # Cross-case reuse signals (conservative; distances kept in diagnostics).
    reuse_flagged: set[str] = set()
    reuse_matches: list[dict[str, Any]] = []
    for im in loaded:
        matches = reuse_registry.check(im, case_id, claim.user_id)
        if matches:
            reuse_flagged.add(im.image_id)
            reuse_matches.extend(
                {"image_id": im.image_id, "kind": m.kind, "distance": m.distance,
                 "other_case": m.other_case_id, "other_user": m.other_user_id}
                for m in matches
            )
        reuse_registry.register(im, case_id, claim.user_id)

    requirements_text = requirements_text_for(claim_object, requirements)
    conversation_injection = injection.has_conversation_instruction(claim.user_claim)
    history_flags = history[claim.user_id].history_flags if claim.user_id in history else set()

    content, user_text = prompts.build_user_content(
        claim_object=claim_object, user_claim=claim.user_claim,
        requirements_text=requirements_text, images=loaded,
    )
    prompt_text = SYSTEM_PROMPT + "\n\n" + user_text
    # Cache key uses the transmitted-payload identity (== original SHA for pass-through images, so
    # existing valid cache entries stay usable; a transformed payload correctly changes the key).
    image_hashes = [im.cache_hash for im in loaded]

    started = time.perf_counter()
    result = vlm.analyze(
        system_prompt=SYSTEM_PROMPT, user_content=content, prompt_text=prompt_text,
        image_hashes=image_hashes, claim_text=claim.user_claim, claim_object=claim_object,
        requirements_text=requirements_text, history_context="",  # history never sent to the model
    )
    latency = time.perf_counter() - started

    # Keep the RAW parsed analysis (None when the VLM produced no structured output) on
    # ClaimResult.analysis so callers can fail closed. This local fallback is used ONLY to build
    # the safe diagnostic/fallback row.
    effective_analysis = (
        result.analysis if result.analysis is not None else ClaimAnalysis(images=[], subclaims=[])
    )
    rules = aggregate.aggregate(
        effective_analysis, claim_object=claim_object, image_ids=referenced_ids,
        history_flags=history_flags, reuse_flagged_ids=reuse_flagged,
        conversation_injection=conversation_injection,
    )
    vlm_only_fields = serialize_vlm_only.serialize(
        effective_analysis, claim_object=claim_object, image_ids=referenced_ids
    )

    telem = make_record(
        case_id=case_id, model=vlm.model, usage=result.usage, latency_s=latency,
        cached=result.cached, retry_count=result.retry_count, image_count=len(loaded),
        error=result.error,
    )
    diagnostics = {
        **rules.diagnostics,
        "case_id": case_id,
        "image_errors": image_errors,
        "reuse_matches": reuse_matches,
        "vlm_error": result.error,
    }
    return ClaimResult(
        case_id=case_id,
        rules_row=_output_row(claim, rules.fields),
        vlm_only_row=_output_row(claim, vlm_only_fields),
        telemetry=telem,
        diagnostics=diagnostics,
        analysis=result.analysis,
        image_errors=image_errors,
    )
