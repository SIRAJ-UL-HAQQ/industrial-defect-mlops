"""Unit tests for INT8 quantization, ReviewQueueManager, and active learning merge."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import timm
import torch
from PIL import Image
from src.active_learning.merge import merge_reviewed_samples
from src.active_learning.queue import ReviewQueueManager
from src.models.export_onnx import export_to_onnx
from src.models.quantize import quantize_model

CLASS_NAMES: list[str] = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]


def test_quantize_model_synthetic_calibration(tmp_path: Path) -> None:
    """INT8 quantization produces a smaller runnable ONNX model and report JSON."""
    model = timm.create_model("convnext_atto", pretrained=False, num_classes=6)
    ckpt_path = tmp_path / "best_model.pt"
    fp32_path = tmp_path / "model_fp32.onnx"
    int8_path = tmp_path / "model_int8.onnx"
    int8_u8u8_path = tmp_path / "model_int8_u8u8.onnx"
    report_path = tmp_path / "quantization_report.json"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_name": "convnext_atto",
            "class_names": CLASS_NAMES,
            "img_size": 224,
            "val_macro_f1": 0.5,
        },
        ckpt_path,
    )

    export_to_onnx(checkpoint_path=ckpt_path, output_path=fp32_path, img_size=224, seed=42)
    report = quantize_model(
        fp32_model=fp32_path,
        output_path=int8_path,
        img_size=224,
        mode="static",
        calibration_samples=4,
        synthetic_calibration=True,
        report_path=report_path,
        benchmark_runs=3,
        seed=42,
    )

    assert int8_path.is_file()
    assert report_path.is_file()
    assert report["per_channel"] is True
    assert report["reduce_range"] is True
    assert report["calibrate_method"] == "Entropy"
    assert report["u8u8"] is False
    assert int8_path.stat().st_size < fp32_path.stat().st_size
    assert report["int8"]["file_size_mb"] < report["fp32"]["file_size_mb"]

    session = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    sample = np.zeros((1, 3, 224, 224), dtype=np.float32)
    out = session.run(["logits"], {"input": sample})[0]
    assert out.shape == (1, 6)

    report_u8u8 = quantize_model(
        fp32_model=fp32_path,
        output_path=int8_u8u8_path,
        img_size=224,
        mode="static",
        u8u8=True,
        calibration_samples=4,
        synthetic_calibration=True,
        report_path=None,
        benchmark_runs=3,
        seed=42,
    )
    assert int8_u8u8_path.is_file()
    assert report_u8u8["u8u8"] is True
    assert int8_u8u8_path.stat().st_size < fp32_path.stat().st_size


def test_review_queue_and_merge(tmp_path: Path) -> None:
    """ReviewQueueManager enqueues/labels safely and merge.py deduplicates outputs."""
    queue_dir = tmp_path / "review_queue"
    qm = ReviewQueueManager(
        queue_dir=queue_dir,
        low_conf_min=0.45,
        low_conf_max=0.65,
        class_names=CLASS_NAMES,
    )

    assert qm.should_route(0.55) is True
    assert qm.should_route(0.45) is True
    assert qm.should_route(0.65) is True
    assert qm.should_route(0.85) is False
    assert qm.should_route(0.20) is False

    img = Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8), mode="RGB")
    item_a = qm.enqueue("req-1", img, predicted_class="patches", confidence=0.55)
    qm.enqueue("req-2", img, predicted_class="crazing", confidence=0.50)

    assert len(qm.list_items(pending_only=True)) == 2
    assert Path(item_a.image_path).is_file()

    with pytest.raises(ValueError, match="Invalid label"):
        qm.label_item("req-1", "unknown_defect")

    with pytest.raises(KeyError):
        qm.label_item("missing-id", "patches")

    labeled = qm.label_item("req-1", "scratches")
    assert labeled.reviewed is True
    assert labeled.human_label == "scratches"
    assert len(qm.list_items(pending_only=True)) == 1
    assert len(qm.list_items(pending_only=False)) == 2

    train_seed = tmp_path / "train_seed.csv"
    with train_seed.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_path", "label", "class_idx"])
        writer.writerow(["data/raw/crazing/001.jpg", "crazing", 0])
        # Duplicate path matching req-1 should be deduplicated on merge.
        writer.writerow([item_a.image_path, "scratches", 5])

    merged_csv = tmp_path / "train_merged.csv"
    total_rows = merge_reviewed_samples(
        train_seed_manifest=train_seed,
        queue_file=qm.queue_file,
        output_manifest=merged_csv,
        class_names=CLASS_NAMES,
    )
    assert total_rows == 2

    # Without the duplicate in train_seed, req-1 is added cleanly.
    train_seed_clean = tmp_path / "train_seed_clean.csv"
    with train_seed_clean.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_path", "label", "class_idx"])
        writer.writerow(["data/raw/crazing/001.jpg", "crazing", 0])

    total_rows_clean = merge_reviewed_samples(
        train_seed_manifest=train_seed_clean,
        queue_file=qm.queue_file,
        output_manifest=merged_csv,
        class_names=CLASS_NAMES,
    )
    assert total_rows_clean == 2
