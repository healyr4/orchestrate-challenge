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
from .images import parse_image_paths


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


def validate_output_rows(rows: list[dict[str, str]], expected_count: int | None = None) -> None:
    """Raise ValueError unless every row has exactly the required columns, and the count matches."""
    if expected_count is not None and len(rows) != expected_count:
        raise ValueError(f"expected {expected_count} output rows, got {len(rows)}")
    required = set(config.OUTPUT_COLUMNS)
    for i, row in enumerate(rows):
        keys = set(row.keys())
        if keys != required:
            missing = required - keys
            extra = keys - required
            raise ValueError(f"row {i} columns mismatch (missing={missing}, extra={extra})")


def write_output(
    rows: list[dict[str, str]],
    path: Path,
    expected_count: int | None = None,
) -> None:
    """Validate then atomically write ``output.csv`` with the exact 14-column order.

    Values are written verbatim (already-serialized strings); booleans must be the lowercase
    strings "true"/"false". Quoting matches the dataset style (all fields quoted).
    """
    validate_output_rows(rows, expected_count)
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
