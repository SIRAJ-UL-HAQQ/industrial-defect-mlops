"""Unit tests for the CI/CD model promotion gate script."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scripts.check_promotion_gate import main


def _write_metrics(
    path: Path,
    int8_macro_f1: float = 0.96,
    int8_macro_f1_drop: float = 0.005,
    int8_latency_p95_ms: float = 42.5,
) -> Path:
    payload: dict[str, Any] = {
        "manifest_path": "data/manifests/test_holdout.csv",
        "num_samples": 180,
        "fp32": {
            "model_path": "models/convnext_tiny_fp32.onnx",
            "num_samples": 180,
            "accuracy": 0.9667,
            "macro_f1": round(int8_macro_f1 + int8_macro_f1_drop, 6),
            "per_class_f1": {},
            "latency_p50_ms": 55.0,
            "latency_p95_ms": 72.0,
        },
        "int8": {
            "model_path": "models/convnext_tiny_int8.onnx",
            "num_samples": 180,
            "accuracy": 0.9611,
            "macro_f1": int8_macro_f1,
            "per_class_f1": {},
            "latency_p50_ms": 28.0,
            "latency_p95_ms": int8_latency_p95_ms,
        },
        "int8_macro_f1_drop": int8_macro_f1_drop,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def test_promotion_gate_all_pass(tmp_path: Path, capsys: Any) -> None:
    metrics_path = _write_metrics(tmp_path / "metrics.json")
    exit_code = main(["--metrics-path", str(metrics_path)])
    output = capsys.readouterr().out
    assert exit_code == 0
    assert "OVERALL: PASS" in output


def test_promotion_gate_fails_low_macro_f1(tmp_path: Path, capsys: Any) -> None:
    metrics_path = _write_metrics(tmp_path / "metrics.json", int8_macro_f1=0.84)
    exit_code = main(["--metrics-path", str(metrics_path)])
    output = capsys.readouterr().out
    assert exit_code == 1
    assert "int8_macro_f1" in output
    assert "FAIL" in output


def test_promotion_gate_fails_excessive_drop(tmp_path: Path, capsys: Any) -> None:
    metrics_path = _write_metrics(
        tmp_path / "metrics.json",
        int8_macro_f1=0.93,
        int8_macro_f1_drop=0.025,
    )
    exit_code = main(["--metrics-path", str(metrics_path)])
    output = capsys.readouterr().out
    assert exit_code == 1
    assert "int8_macro_f1_drop" in output
    assert "FAIL" in output


def test_promotion_gate_fails_high_p95_latency(tmp_path: Path, capsys: Any) -> None:
    metrics_path = _write_metrics(tmp_path / "metrics.json", int8_latency_p95_ms=135.2)
    exit_code = main(["--metrics-path", str(metrics_path)])
    output = capsys.readouterr().out
    assert exit_code == 1
    assert "int8_latency_p95_ms" in output
    assert "FAIL" in output
