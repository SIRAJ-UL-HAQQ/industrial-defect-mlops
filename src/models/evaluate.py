"""Evaluate FP32 and INT8 ONNX models on the holdout test manifest."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from loguru import logger
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score

from src.schemas.contracts import DEFAULT_CONFIG_PATH, load_config
from src.utils.preprocessing import preprocess_pil_to_chw

DEFAULT_FP32_MODEL: Path = Path("models/model_fp32.onnx")
DEFAULT_METRICS_OUTPUT: Path = Path("reports/evaluation_metrics.json")


def _evaluate_single_model(
    model_path: Path,
    samples: list[tuple[Path, int]],
    class_names: list[str],
    img_size: int,
) -> dict[str, Any]:
    """Run single-image ONNX inference across a manifest and compute metrics."""
    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(model_path),
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name

    y_true: list[int] = []
    y_pred: list[int] = []
    latencies_ms: list[float] = []

    for img_path, class_idx in samples:
        with Image.open(img_path) as img:
            chw = preprocess_pil_to_chw(img, img_size)
        batch = np.expand_dims(chw, axis=0)

        start = time.perf_counter()
        logits = session.run(None, {input_name: batch})[0]
        latencies_ms.append((time.perf_counter() - start) * 1000.0)

        y_true.append(class_idx)
        y_pred.append(int(np.argmax(logits[0])))

    label_ids = list(range(len(class_names)))
    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", labels=label_ids, zero_division=0))
    per_class_scores = f1_score(y_true, y_pred, average=None, labels=label_ids, zero_division=0)
    per_class_f1 = {
        name: round(float(score), 6)
        for name, score in zip(class_names, per_class_scores, strict=True)
    }

    return {
        "model_path": model_path.as_posix(),
        "num_samples": len(samples),
        "accuracy": round(accuracy, 6),
        "macro_f1": round(macro_f1, 6),
        "per_class_f1": per_class_f1,
        "latency_p50_ms": round(float(np.percentile(latencies_ms, 50)), 4),
        "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 4),
    }


def evaluate_models(
    manifest_path: Path,
    fp32_model: Path,
    int8_model: Path,
    class_names: list[str],
    img_size: int,
    output_path: Path = DEFAULT_METRICS_OUTPUT,
) -> dict[str, Any]:
    """Compare FP32 and INT8 ONNX models on a manifest and write JSON metrics."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Evaluation manifest not found: {manifest_path}")

    samples: list[tuple[Path, int]] = []
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            samples.append((Path(row["image_path"]), int(row["class_idx"])))

    if not samples:
        raise ValueError(f"Evaluation manifest is empty: {manifest_path}")

    fp32_metrics = _evaluate_single_model(fp32_model, samples, class_names, img_size)
    int8_metrics = _evaluate_single_model(int8_model, samples, class_names, img_size)
    int8_macro_f1_drop = round(fp32_metrics["macro_f1"] - int8_metrics["macro_f1"], 6)

    report: dict[str, Any] = {
        "manifest_path": manifest_path.as_posix(),
        "num_samples": len(samples),
        "fp32": fp32_metrics,
        "int8": int8_metrics,
        "int8_macro_f1_drop": int8_macro_f1_drop,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(
        "Evaluation complete | fp32_macro_f1={:.4f} int8_macro_f1={:.4f} drop={:.4f}",
        fp32_metrics["macro_f1"],
        int8_metrics["macro_f1"],
        int8_macro_f1_drop,
    )
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate FP32 and INT8 ONNX models.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--fp32-model", type=Path, default=DEFAULT_FP32_MODEL)
    parser.add_argument("--int8-model", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_METRICS_OUTPUT)
    return parser.parse_args()


def main() -> None:
    """CLI entry point for ONNX model evaluation."""
    args = _parse_args()
    cfg = load_config(args.config)
    manifest_path = (
        args.manifest
        if args.manifest is not None
        else Path(cfg.data.manifests_dir) / "test_holdout.csv"
    )
    int8_model = (
        args.int8_model
        if args.int8_model is not None
        else Path(cfg.serving.onnx_model_path)
    )
    evaluate_models(
        manifest_path=manifest_path,
        fp32_model=args.fp32_model,
        int8_model=int8_model,
        class_names=cfg.data.class_names,
        img_size=cfg.data.img_size,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
