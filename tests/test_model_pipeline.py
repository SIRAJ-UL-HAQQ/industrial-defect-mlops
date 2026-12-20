"""Fast offline CPU smoke tests for dataset, model, Grad-CAM, and ONNX export."""

from __future__ import annotations

import base64
import csv
import io
from pathlib import Path

import numpy as np
import onnxruntime as ort
import timm
import torch
from PIL import Image
from src.models.dataset import DefectDataset, build_transforms
from src.models.explain import ConvNeXtGradCAM, generate_gradcam_base64
from src.models.export_onnx import export_to_onnx

CLASS_NAMES: list[str] = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]


def test_defect_dataset_loads_grayscale_images(tmp_path: Path) -> None:
    """DefectDataset converts grayscale images to (3, 224, 224) float tensors."""
    manifest_path = tmp_path / "manifest.csv"
    rows: list[tuple[str, str, int]] = []
    for idx, label in enumerate(CLASS_NAMES[:2]):
        img_path = tmp_path / f"{label}.png"
        arr = np.full((128, 128), fill_value=100 + idx * 40, dtype=np.uint8)
        Image.fromarray(arr, mode="L").save(img_path)
        rows.append((img_path.as_posix(), label, idx))

    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_path", "label", "class_idx"])
        writer.writerows(rows)

    for is_train in (False, True):
        dataset = DefectDataset(
            manifest_path=manifest_path,
            transform=build_transforms(img_size=224, is_train=is_train),
        )
        assert len(dataset) == 2
        tensor, target = dataset[0]
        assert tensor.shape == (3, 224, 224)
        assert tensor.dtype == torch.float32
        assert target == 0


def test_convnext_tiny_forward_pass() -> None:
    """convnext_tiny forward pass emits (B, 6) logits."""
    model = timm.create_model("convnext_tiny", pretrained=False, num_classes=6)
    model.eval()
    inputs = torch.randn(2, 3, 224, 224, dtype=torch.float32)
    with torch.no_grad():
        logits = model(inputs)
    assert logits.shape == (2, 6)


def test_convnext_gradcam_and_hook_cleanup() -> None:
    """ConvNeXtGradCAM returns valid base64 PNG and leaves zero registered hooks."""
    model = timm.create_model("convnext_tiny", pretrained=False, num_classes=6)
    target_layer = model.stages[-1]
    initial_fwd = len(target_layer._forward_hooks)
    initial_bwd = len(target_layer._backward_hooks)

    orig_image = Image.fromarray(
        np.random.default_rng(42).integers(0, 255, size=(200, 200), dtype=np.uint8),
        mode="L",
    )
    input_tensor = build_transforms(img_size=224, is_train=False)(orig_image.convert("RGB"))

    with ConvNeXtGradCAM(model) as cam:
        assert len(target_layer._forward_hooks) == initial_fwd + 1
        assert len(target_layer._backward_hooks) == initial_bwd + 1
        heatmap, pred_idx = cam.generate(input_tensor)
        assert 0 <= pred_idx < 6
        assert heatmap.min() >= 0.0
        assert heatmap.max() <= 1.0

    assert len(target_layer._forward_hooks) == initial_fwd
    assert len(target_layer._backward_hooks) == initial_bwd

    encoded = generate_gradcam_base64(model, input_tensor, orig_image)
    assert encoded
    decoded = base64.b64decode(encoded)
    with Image.open(io.BytesIO(decoded)) as overlay:
        assert overlay.format == "PNG"
        assert overlay.size == orig_image.size

    assert len(target_layer._forward_hooks) == initial_fwd
    assert len(target_layer._backward_hooks) == initial_bwd


def test_export_onnx_and_parity(tmp_path: Path) -> None:
    """export_onnx produces a valid dynamic-batch ONNX file passing parity."""
    model = timm.create_model("convnext_tiny", pretrained=False, num_classes=6)
    checkpoint_path = tmp_path / "best_model.pt"
    onnx_path = tmp_path / "convnext_tiny_fp32.onnx"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_name": "convnext_tiny",
            "class_names": CLASS_NAMES,
            "img_size": 224,
            "val_macro_f1": 0.5,
        },
        checkpoint_path,
    )

    max_abs_err = export_to_onnx(
        checkpoint_path=checkpoint_path,
        output_path=onnx_path,
        img_size=224,
        seed=42,
    )
    assert onnx_path.is_file()
    assert max_abs_err < 1e-3

    # Verify dynamic batch size support for batch_size=1 and batch_size=3.
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    for batch_size in (1, 3):
        sample = np.random.default_rng(batch_size).standard_normal(
            (batch_size, 3, 224, 224),
            dtype=np.float32,
        )
        out = session.run(["logits"], {"input": sample})[0]
        assert out.shape == (batch_size, 6)
