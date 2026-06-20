"""CSV I/O: read claims / history / sample labels, and write output.csv safely.

Output is written atomically (temp file + ``os.replace``) only after validating that every
row has exactly the 14 required columns in the required order, and (optionally) that the row
count matches the input — so a partial/short/misordered file never replaces a good one.
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field
from pathlib import Path

from . import config
from .images import image_id_from_path, parse_image_paths


@dataclass
class ClaimRow:
    user_id: str
    image_paths: str
    user_claim: str
    claim_object: str

    def image_path_list(self) -> list[str]:
        return parse_image_paths(self.image_paths)


@dataclass
class HistoryRow:
    user_id: str
    past_claim_count: str = ""
    accept_claim: str = ""
    manual_review_claim: str = ""
    rejected_claim: str = ""
    last_90_days_claim_count: str = ""
    history_flags: set[str] = field(default_factory=set)
    history_summary: str = ""


def _parse_flags(raw: str) -> set[str]:
    flags = {f.strip() for f in (raw or "").split(";") if f.strip()}
    flags.discard("none")
    return flags


def read_claims(path: Path) -> list[ClaimRow]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [
        ClaimRow(
            user_id=(r.get("user_id") or "").strip(),
            image_paths=(r.get("image_paths") or "").strip(),
            user_claim=(r.get("user_claim") or "").strip(),
            claim_object=(r.get("claim_object") or "").strip(),
        )
        for r in rows
    ]


def read_user_history(path: Path) -> dict[str, HistoryRow]:
    out: dict[str, HistoryRow] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            uid = (r.get("user_id") or "").strip()
            if not uid:
                continue
            out[uid] = HistoryRow(
                user_id=uid,
                past_claim_count=(r.get("past_claim_count") or "").strip(),
                accept_claim=(r.get("accept_claim") or "").strip(),
                manual_review_claim=(r.get("manual_review_claim") or "").strip(),
                rejected_claim=(r.get("rejected_claim") or "").strip(),
                last_90_days_claim_count=(r.get("last_90_days_claim_count") or "").strip(),
                history_flags=_parse_flags(r.get("history_flags") or ""),
                history_summary=(r.get("history_summary") or "").strip(),
            )
    return out


def read_labeled_rows(path: Path) -> list[dict[str, str]]:
    """Read sample_claims.csv (inputs + expected outputs) as a list of full-row dicts."""
    with open(path, newline="", encoding="utf-8") as f:
        return [dict(r) for r in csv.DictReader(f)]


def _validate_enum(value: str, allowed, field: str, idx: int) -> None:
    if value not in allowed:
        raise ValueError(f"row {idx} {field}: invalid value {value!r}")


def _validate_bool(value: str, field: str, idx: int) -> None:
    if value not in ("true", "false"):
        raise ValueError(f"row {idx} {field}: boolean must be 'true' or 'false', got {value!r}")


def _validate_token_list(value: str, field: str, idx: int, *, allowed=None, claim_ids=None) -> None:
    """Semicolon list: no empty tokens, no duplicates, 'none' never mixed; tokens in vocabulary.

    When ``claim_ids`` is given, every token must be one of that claim's image ids; otherwise
    every token must be in ``allowed``. The bare list ``"none"`` is always acceptable.
    """
    if value is None:
        raise ValueError(f"row {idx} {field}: missing")
    tokens = value.split(";")
    if any(t == "" for t in tokens):
        raise ValueError(f"row {idx} {field}: empty token in {value!r}")
    if len(tokens) != len(set(tokens)):
        raise ValueError(f"row {idx} {field}: duplicate token in {value!r}")
    if "none" in tokens and len(tokens) != 1:
        raise ValueError(f"row {idx} {field}: 'none' mixed with other tokens in {value!r}")
    if tokens == ["none"]:
        return
    for t in tokens:
        if claim_ids is not None:
            if t not in claim_ids:
                raise ValueError(f"row {idx} {field}: '{t}' is not an image of this claim")
        elif allowed is not None and t not in allowed:
            raise ValueError(f"row {idx} {field}: invalid token '{t}'")


def validate_output_rows(
    rows: list[dict[str, str]],
    expected_count: int | None = None,
    claims: list[ClaimRow] | None = None,
) -> None:
    """Validate output rows before publication.

    Always checks: exact column set and (optionally) the row count. When ``claims`` is provided
    (the production publication boundary) it additionally enforces, per row: alignment with the
    corresponding input claim by position (no assumption that ``user_id`` is unique), allowed enum
    values, strict boolean serialization, well-formed semicolon lists, and that every
    ``supporting_image_ids`` token belongs to that specific claim.
    """
    if expected_count is not None and len(rows) != expected_count:
        raise ValueError(f"expected {expected_count} output rows, got {len(rows)}")
    if claims is not None and len(claims) != len(rows):
        raise ValueError(f"claims/rows length mismatch: {len(claims)} claims vs {len(rows)} rows")
    required = set(config.OUTPUT_COLUMNS)
    risk_vocab = set(config.RISK_FLAGS_ORDER)
    for i, row in enumerate(rows):
        keys = set(row.keys())
        if keys != required:
            missing = required - keys
            extra = keys - required
            raise ValueError(f"row {i} columns mismatch (missing={missing}, extra={extra})")
        if claims is None:
            continue
        claim = claims[i]
        for col in config.INPUT_COLUMNS:  # rows stay aligned with their input claims
            if row[col] != getattr(claim, col):
                raise ValueError(f"row {i} {col} does not match its input claim")
        _validate_enum(row["claim_object"], config.CLAIM_OBJECTS, "claim_object", i)
        _validate_enum(row["claim_status"], config.CLAIM_STATUSES, "claim_status", i)
        _validate_enum(row["issue_type"], config.ISSUE_TYPES, "issue_type", i)
        _validate_enum(row["severity"], config.SEVERITIES, "severity", i)
        _validate_enum(row["object_part"], config.OBJECT_PARTS.get(row["claim_object"], ()),
                       "object_part", i)
        _validate_bool(row["evidence_standard_met"], "evidence_standard_met", i)
        _validate_bool(row["valid_image"], "valid_image", i)
        _validate_token_list(row["risk_flags"], "risk_flags", i, allowed=risk_vocab)
        claim_ids = [image_id_from_path(p) for p in claim.image_path_list()]
        _validate_token_list(row["supporting_image_ids"], "supporting_image_ids", i,
                             claim_ids=claim_ids)


def write_output(
    rows: list[dict[str, str]],
    path: Path,
    expected_count: int | None = None,
    claims: list[ClaimRow] | None = None,
) -> None:
    """Validate then atomically write ``output.csv`` with the exact 14-column order.

    Values are written verbatim (already-serialized strings); booleans must be the lowercase
    strings "true"/"false". Quoting matches the dataset style (all fields quoted). When ``claims``
    is supplied, full publication-boundary validation runs first (see ``validate_output_rows``).
    """
    validate_output_rows(rows, expected_count, claims)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=config.OUTPUT_COLUMNS, quoting=csv.QUOTE_ALL, extrasaction="raise"
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row[col] for col in config.OUTPUT_COLUMNS})
    os.replace(tmp, path)
