"""Run the evidence-review system on a claims CSV and write predictions to output.csv.

CLI entry point. Performs no work on import — all behaviour is behind ``main()`` / ``__main__``.
Reads the Anthropic API key from the environment (or an ignored ``code/.env``); the key is
never printed or logged.

Usage:
    python code/main.py                          # dataset/claims.csv -> ./output.csv
    python code/main.py --claims path --output path --model claude-opus-4-8 --limit 5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from orchestrate import dataio, paths
from orchestrate import requirements as reqs
from orchestrate.images import ReuseRegistry
from orchestrate.pipeline import process_claim
from orchestrate.telemetry import TelemetryLog
from orchestrate.vlm import VLMClient


def _load_env() -> None:
    """Load code/.env if present (never prints secrets). No-op if python-dotenv is missing."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    env_path = paths.CODE_DIR / ".env"
    if env_path.exists():
        load_dotenv(env_path)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-modal damage-claim evidence review.")
    p.add_argument("--claims", type=Path, default=paths.TEST_CLAIMS)
    p.add_argument("--output", type=Path, default=paths.DEFAULT_OUTPUT)
    p.add_argument("--history", type=Path, default=paths.USER_HISTORY)
    p.add_argument("--requirements", type=Path, default=paths.EVIDENCE_REQUIREMENTS)
    p.add_argument("--dataset-dir", type=Path, default=paths.DATASET_DIR,
                   help="Base directory for resolving image_paths.")
    p.add_argument("--model", default=None, help="Override ORCHESTRATE_MODEL / default model.")
    p.add_argument("--no-cache", action="store_true", help="Disable the on-disk response cache.")
    p.add_argument("--limit", type=int, default=None, help="Process only the first N claims.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    _load_env()

    claims = dataio.read_claims(args.claims)
    if args.limit is not None:
        claims = claims[: args.limit]
    history = dataio.read_user_history(args.history)
    requirements = reqs.load_requirements(args.requirements)

    vlm = VLMClient(model=args.model, use_cache=not args.no_cache)
    registry = ReuseRegistry()
    telem = TelemetryLog()
    rows: list[dict[str, str]] = []

    for i, claim in enumerate(claims):
        result = process_claim(
            claim, i, vlm=vlm, requirements=requirements, history=history,
            reuse_registry=registry, dataset_dir=args.dataset_dir,
        )
        rows.append(result.rules_row)
        telem.add(result.telemetry)
        err = f" error={result.telemetry.error}" if result.telemetry.error else ""
        print(f"[{i + 1}/{len(claims)}] {result.case_id}: "
              f"{result.rules_row['claim_status']}{err}", file=sys.stderr)

    # Atomic write only after validating 1 row per input claim and exact 14-column order.
    dataio.write_output(rows, args.output, expected_count=len(claims))

    telem.write_jsonl(paths.TELEMETRY_DIR / "run_telemetry.jsonl")
    summary = telem.summary()
    print(f"Wrote {len(rows)} rows to {args.output}", file=sys.stderr)
    cost = summary["total_cost_usd"] if summary["cost_available_for_all_calls"] else "unavailable"
    print(f"API calls={summary['api_calls']} cache_hits={summary['local_cache_hits']} "
          f"images={summary['images_processed']} billed_cost_usd={cost}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
