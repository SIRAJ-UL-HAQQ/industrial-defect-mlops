"""Export a trained PyTorch ConvNeXt checkpoint to FP32 ONNX with parity verification."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import timm
import torch
from loguru import logger

from src.schemas.contracts import DEFAULT_CONFIG_PATH, load_config

DEFAULT_ONNX_OUTPUT: Path = Path("models/convnext_tiny_fp32.onnx")
PARITY_ATOL: float = 1e-3
PARITY_RTOL: float = 1e-3


def export_to_onnx(
    checkpoint_path: Path,
    output_path: Path = DEFAULT_ONNX_OUTPUT,
    img_size: int | None = None,
    seed: int = 42,
) -> float:
    """Export a PyTorch checkpoint to FP32 ONNX and verify numerical parity.

    Args:
        checkpoint_path: Path to the saved PyTorch checkpoint (``.pt``).
        output_path: Destination path for the FP32 ``.onnx`` model.
        img_size: Optional image size override; defaults to checkpoint metadata.
        seed: Random seed for parity check input generation.

    Returns:
        Maximum absolute difference between PyTorch and ONNX Runtime logits.

    Raises:
        FileNotFoundError: If ``checkpoint_path`` does not exist.
        RuntimeError: If ONNX Runtime output fails numerical parity checks.
    """
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model_name = str(checkpoint["model_name"])
    class_names = list(checkpoint["class_names"])
    resolved_img_size = int(img_size if img_size is not None else checkpoint["img_size"])

    model = timm.create_model(
        model_name,
        pretrained=False,
        num_classes=len(class_names),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dummy_input = torch.randn(1, 3, resolved_img_size, resolved_img_size, dtype=torch.float32)

    torch.onnx.export(
        model,
        (dummy_input,),
        str(output_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
        opset_version=18,
        dynamo=False,
    )

    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)
    logger.info("Exported and validated ONNX model at {}", output_path.as_posix())

    # Deterministic numerical parity verification on batch size 2.
    torch.manual_seed(seed)
    test_input = torch.randn(2, 3, resolved_img_size, resolved_img_size, dtype=torch.float32)
    with torch.no_grad():
        torch_logits = model(test_input).cpu().numpy()

    session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    ort_logits = session.run(["logits"], {"input": test_input.numpy()})[0]

    max_abs_err = float(np.max(np.abs(torch_logits - ort_logits)))
    logger.info("ONNX parity check max_abs_err={:.6e}", max_abs_err)
    print(f"ONNX parity max_abs_err={max_abs_err:.6e}")

    if not np.allclose(torch_logits, ort_logits, atol=PARITY_ATOL, rtol=PARITY_RTOL):
        raise RuntimeError(
            f"ONNX parity check failed: max_abs_err={max_abs_err:.6e} "
            f"(atol={PARITY_ATOL}, rtol={PARITY_RTOL})."
        )

    return max_abs_err


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export PyTorch checkpoint to FP32 ONNX.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to params.yaml configuration file.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional override path for PyTorch checkpoint.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_ONNX_OUTPUT,
        help="Destination path for FP32 ONNX model.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point for FP32 ONNX export."""
    args = _parse_args()
    cfg = load_config(args.config)
    checkpoint_path = (
        args.checkpoint if args.checkpoint is not None else Path(cfg.train.checkpoint_path)
    )
    export_to_onnx(
        checkpoint_path=checkpoint_path,
        output_path=args.output,
        img_size=cfg.data.img_size,
        seed=cfg.data.seed,
    )


if __name__ == "__main__":
    main()
