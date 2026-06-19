"""Evaluation entry point: output generation (mocked) + documented-invocation bootstrap."""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

from PIL import Image

import evaluation.main as evalmain
from orchestrate import config
from orchestrate.vlm import VLMResult
from tests.factories import make_analysis, make_image, make_subclaim


class _FakeVLMClient:
    """Drop-in for VLMClient: accepts the same kwargs, never touches the network."""

    def __init__(self, *, model=None, use_cache=True, **_):
        self.model = model or "claude-opus-4-8"

    def analyze(self, **_) -> VLMResult:
        analysis = make_analysis(
            [make_image("img_1", visible_object="car", evidence_views=["part_view"])],
            [make_subclaim(verdict="match", supporting_image_ids=["img_1"])],
        )
        return VLMResult(analysis, {"input_tokens": 10, "output_tokens": 5},
                         cached=False, retry_count=0)


def _png(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), (10, 20, 30)).save(path, "PNG")


def _write_sample(path: Path, n: int) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=config.OUTPUT_COLUMNS, quoting=csv.QUOTE_ALL)
        w.writeheader()
        for i in range(n):
            w.writerow({
                "user_id": f"user_{i}", "image_paths": f"case_eval_{i}/img_1.png",
                "user_claim": "Customer: The door is dented.", "claim_object": "car",
                "evidence_standard_met": "true", "evidence_standard_met_reason": "x",
                "risk_flags": "none", "issue_type": "dent", "object_part": "door",
                "claim_status": "supported", "claim_status_justification": "x",
                "supporting_image_ids": "img_1", "valid_image": "true", "severity": "medium",
            })


def test_evaluation_generates_outputs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(evalmain, "VLMClient", _FakeVLMClient)
    telemetry_dir = tmp_path / "telemetry"
    monkeypatch.setattr(evalmain.paths, "TELEMETRY_DIR", telemetry_dir)

    n = 2
    dataset_dir = tmp_path / "ds"
    for i in range(n):
        _png(dataset_dir / f"case_eval_{i}" / "img_1.png")
    sample = tmp_path / "sample_claims.csv"
    _write_sample(sample, n)
    artifacts = tmp_path / "artifacts"

    rc = evalmain.main([
        "--sample", str(sample),
        "--dataset-dir", str(dataset_dir),
        "--artifacts-dir", str(artifacts),
        "--no-cache",
    ])
    assert rc == 0

    for name in ("rules_predictions.csv", "vlm_only_predictions.csv"):
        path = artifacts / name
        assert path.exists(), name
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            data_rows = list(reader)
        assert header == config.OUTPUT_COLUMNS  # exact 14-column header in order
        assert len(data_rows) == n  # one row per claim

    assert (artifacts / "metrics.json").exists()
    assert (artifacts / "error_analysis.csv").exists()
    assert (artifacts / "case_eval_0.json").exists()  # per-case artifact
    assert (telemetry_dir / "eval_telemetry.jsonl").exists()  # telemetry redirected to tmp


def test_evaluation_cli_help_bootstrap() -> None:
    # Runs the documented script path from the repo root; verifies the sys.path bootstrap
    # works and no API call is made (--help). Returns 0 in a clean invocation.
    result = subprocess.run(
        [sys.executable, str(evalmain.CODE_DIR / "evaluation" / "main.py"), "--help"],
        cwd=evalmain.CODE_DIR.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Evaluate on sample_claims.csv" in result.stdout
