"""Evaluate the system on dataset/sample_claims.csv for BOTH configurations.

Runs each labelled claim once through the pipeline (one VLM response per claim) and serializes
it two ways — VLM-only and VLM+deterministic-rules — then scores both against the labels using
the EXACT same cached responses. Writes per-claim artifacts, full prediction CSVs for both
configs, an error_analysis.csv, a metrics summary, and a telemetry snapshot. No chain-of-thought
is stored — only concise evidence observations and rule traces.

Usage (works in a clean checkout, no install required):
    python code/evaluation/main.py [--limit N] [--no-cache] [--model ID]
"""
from __future__ import annotations

import sys
from pathlib import Path

# Bootstrap: make ``orchestrate`` importable when run directly without installation.
CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402

from orchestrate import config, dataio, paths  # noqa: E402
from orchestrate import requirements as reqs  # noqa: E402
from orchestrate.images import ReuseRegistry  # noqa: E402
from orchestrate.pipeline import ClaimResult, process_claim  # noqa: E402
from orchestrate.telemetry import TelemetryLog  # noqa: E402
from orchestrate.vlm import VLMClient  # noqa: E402

EXACT_FIELDS = [
    "evidence_standard_met", "issue_type", "object_part", "claim_status",
    "valid_image", "severity",
]


def _flags(value: str) -> set[str]:
    return {f for f in (value or "").split(";") if f and f != "none"}


def _score(rows: list[tuple[dict, dict]]) -> dict:
    """rows = list of (expected, predicted). Per-field accuracy + risk-flag metrics.

    Risk-flag micro-F1 aggregates TP/FP/FN across the WHOLE dataset (not per-row averaging)
    and measures detection of *positive* risk flags only — it does not reward true negatives,
    so an all-'none' row contributes nothing (tp=fp=fn=0). ``risk_flags_exact_match_accuracy``
    is the true-negative-inclusive metric (expected 'none' == predicted 'none' counts correct).
    """
    n = len(rows)
    acc = {f: sum(1 for e, p in rows if e[f] == p[f]) / n for f in EXACT_FIELDS} if n else {}
    tp = fp = fn = 0
    exact_matches = 0
    confusion: dict[str, dict[str, int]] = {}
    for e, p in rows:
        es, ps = _flags(e["risk_flags"]), _flags(p["risk_flags"])
        tp += len(es & ps)
        fp += len(ps - es)
        fn += len(es - ps)
        if es == ps:
            exact_matches += 1
        confusion.setdefault(e["claim_status"], {}).setdefault(p["claim_status"], 0)
        confusion[e["claim_status"]][p["claim_status"]] += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "n": n,
        "accuracy": acc,
        "risk_flags_exact_match_accuracy": round(exact_matches / n, 4) if n else 0.0,
        "risk_flags_micro_precision": round(prec, 4),
        "risk_flags_micro_recall": round(rec, 4),
        "risk_flags_micro_f1": round(f1, 4),
        "risk_flags_note": (
            "micro-F1 aggregates TP/FP/FN across the dataset and measures detection of "
            "positive risk flags; it does not reward true negatives. Use "
            "risk_flags_exact_match_accuracy for true-negative-inclusive accuracy."
        ),
        "claim_status_confusion": confusion,
    }


def _applied_rule(diag: dict) -> str:
    parts: list[str] = []
    if diag.get("fallback"):
        parts.append(f"fallback:{diag['fallback']}")
    if diag.get("wrong_object"):
        parts.append("wrong_object")
    if diag.get("esm_status_warning"):
        parts.append(diag["esm_status_warning"])
    for s in diag.get("subclaims", []):
        for ov in s.get("overrides", []):
            parts.append(ov.get("rule", "override"))
    return ";".join(dict.fromkeys(parts))  # dedupe, preserve order


def _write_artifact(art_dir: Path, case_id: str, expected: dict, res: ClaimResult) -> None:
    art_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "case_id": case_id,
        "expected": {k: expected[k] for k in config.OUTPUT_COLUMNS if k in expected},
        "rules_row": res.rules_row,
        "vlm_only_row": res.vlm_only_row,
        "diagnostics": res.diagnostics,
        "raw_analysis": res.analysis.model_dump(mode="json") if res.analysis else None,
    }
    (art_dir / f"{case_id}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Evaluate on sample_claims.csv (both configs).")
    p.add_argument("--sample", type=Path, default=paths.SAMPLE_CLAIMS)
    p.add_argument("--history", type=Path, default=paths.USER_HISTORY)
    p.add_argument("--requirements", type=Path, default=paths.EVIDENCE_REQUIREMENTS)
    p.add_argument("--dataset-dir", type=Path, default=paths.DATASET_DIR)
    p.add_argument("--artifacts-dir", type=Path, default=paths.ARTIFACTS_DIR)
    p.add_argument("--model", default=None)
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args(argv)

    # Load code/.env for the API key if present (never printed).
    try:
        from dotenv import load_dotenv
        if (paths.CODE_DIR / ".env").exists():
            load_dotenv(paths.CODE_DIR / ".env")
    except ImportError:
        pass

    labeled = dataio.read_labeled_rows(args.sample)
    if args.limit is not None:
        labeled = labeled[: args.limit]
    history = dataio.read_user_history(args.history)
    requirements = reqs.load_requirements(args.requirements)

    vlm = VLMClient(model=args.model, use_cache=not args.no_cache)
    registry = ReuseRegistry()
    telem = TelemetryLog()

    rules_pairs: list[tuple[dict, dict]] = []
    vlm_pairs: list[tuple[dict, dict]] = []
    rules_rows: list[dict[str, str]] = []
    vlm_only_rows: list[dict[str, str]] = []
    error_rows: list[dict[str, str]] = []
    paths.ensure_dir(args.artifacts_dir)

    for i, exp in enumerate(labeled):
        claim = dataio.ClaimRow(
            user_id=exp["user_id"], image_paths=exp["image_paths"],
            user_claim=exp["user_claim"], claim_object=exp["claim_object"],
        )
        res = process_claim(
            claim, i, vlm=vlm, requirements=requirements, history=history,
            reuse_registry=registry, dataset_dir=args.dataset_dir,
        )
        telem.add(res.telemetry)
        rules_pairs.append((exp, res.rules_row))
        vlm_pairs.append((exp, res.vlm_only_row))
        rules_rows.append(res.rules_row)
        vlm_only_rows.append(res.vlm_only_row)
        _write_artifact(args.artifacts_dir, res.case_id, exp, res)

        applied = _applied_rule(res.diagnostics)
        for f in EXACT_FIELDS + ["risk_flags"]:
            if exp[f] != res.rules_row[f]:
                error_rows.append({
                    "case": res.case_id, "field": f, "expected": exp[f],
                    "raw_vlm_value": res.vlm_only_row[f],
                    "final_rules_value": res.rules_row[f],
                    "applied_rule": applied,
                    "image_ids": res.rules_row["supporting_image_ids"],
                })
        print(f"[{i + 1}/{len(labeled)}] {res.case_id}: rules={res.rules_row['claim_status']} "
              f"expected={exp['claim_status']}", file=sys.stderr)

    # Full prediction files for both configs (atomic, validated).
    dataio.write_output(rules_rows, args.artifacts_dir / "rules_predictions.csv",
                        expected_count=len(labeled))
    dataio.write_output(vlm_only_rows, args.artifacts_dir / "vlm_only_predictions.csv",
                        expected_count=len(labeled))

    metrics = {
        "model": vlm.model,
        "rules": _score(rules_pairs),
        "vlm_only": _score(vlm_pairs),
        "telemetry": telem.summary(),
    }
    (args.artifacts_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    err_path = args.artifacts_dir / "error_analysis.csv"
    with open(err_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "case", "field", "expected", "raw_vlm_value", "final_rules_value",
            "applied_rule", "image_ids",
        ])
        w.writeheader()
        w.writerows(error_rows)

    telem.write_jsonl(paths.TELEMETRY_DIR / "eval_telemetry.jsonl")

    print(f"\n=== Evaluation summary (model: {vlm.model}) ===")
    for cfg in ("rules", "vlm_only"):
        m = metrics[cfg]
        accs = " ".join(f"{k}={v:.2f}" for k, v in m["accuracy"].items())
        print(f"[{cfg}] {accs} risk_micro_f1={m['risk_flags_micro_f1']:.2f} "
              f"risk_exact={m['risk_flags_exact_match_accuracy']:.2f}")
    print(f"errors logged: {len(error_rows)} -> {err_path}")
    print(f"artifacts -> {args.artifacts_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
