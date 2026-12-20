"""INT8 ONNX quantization (QDQ static with dynamic fallback) and CPU latency benchmarking."""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from loguru import logger
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image

from src.schemas.contracts import DEFAULT_CONFIG_PATH, load_config
from src.utils.preprocessing import preprocess_pil_to_chw

DEFAULT_FP32_MODEL: Path = Path("models/model_fp32.onnx")
DEFAULT_REPORT_PATH: Path = Path("reports/quantization_report.json")


def _make_session(model_path: Path) -> ort.InferenceSession:
    """Create a CPU ONNX Runtime session with ORT_ENABLE_ALL graph optimizations."""
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(model_path),
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )


class ManifestCalibrationDataReader(CalibrationDataReader):
    """Calibration data reader backed by a CSV manifest or synthetic tensors."""

    def __init__(
        self,
        img_size: int,
        calibration_samples: int = 64,
        manifest_path: Path | None = None,
        synthetic: bool = False,
        seed: int = 42,
    ) -> None:
        self.img_size = img_size
        self.input_name = "input"
        self._batches: list[dict[str, np.ndarray]] = []
        self._index = 0

        if synthetic or manifest_path is None:
            rng = np.random.default_rng(seed)
            for _ in range(calibration_samples):
                tensor = rng.standard_normal((1, 3, img_size, img_size), dtype=np.float32)
                self._batches.append({self.input_name: tensor})
        else:
            if not manifest_path.is_file():
                raise FileNotFoundError(f"Calibration manifest not found: {manifest_path}")
            with manifest_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)
            selected = rows[:calibration_samples]
            if not selected:
                raise ValueError(f"Calibration manifest is empty: {manifest_path}")
            for row in selected:
                with Image.open(Path(row["image_path"])) as img:
                    chw = preprocess_pil_to_chw(img, img_size)
                self._batches.append({self.input_name: np.expand_dims(chw, axis=0)})

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._index >= len(self._batches):
            return None
        batch = self._batches[self._index]
        self._index += 1
        return batch

    def rewind(self) -> None:
        self._index = 0


def _benchmark_onnx(
    model_path: Path,
    img_size: int,
    runs: int = 30,
    warmup_runs: int = 5,
    seed: int = 42,
) -> dict[str, float]:
    """Benchmark ONNX file size and single-image CPU latency (p50/p95 ms)."""
    session = _make_session(model_path)
    input_name = session.get_inputs()[0].name
    rng = np.random.default_rng(seed)
    sample = rng.standard_normal((1, 3, img_size, img_size), dtype=np.float32)

    for _ in range(max(warmup_runs, 1)):
        session.run(None, {input_name: sample})

    latencies_ms: list[float] = []
    for _ in range(max(runs, 1)):
        start = time.perf_counter()
        session.run(None, {input_name: sample})
        latencies_ms.append((time.perf_counter() - start) * 1000.0)

    size_mb = model_path.stat().st_size / (1024.0 * 1024.0)
    return {
        "file_size_mb": round(size_mb, 4),
        "latency_p50_ms": round(float(np.percentile(latencies_ms, 50)), 4),
        "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 4),
    }


def _verify_session(model_path: Path, img_size: int) -> None:
    """Verify an ONNX model loads and executes a dummy single-image inference."""
    session = _make_session(model_path)
    input_name = session.get_inputs()[0].name
    sample = np.zeros((1, 3, img_size, img_size), dtype=np.float32)
    session.run(None, {input_name: sample})


def quantize_model(
    fp32_model: Path,
    output_path: Path,
    img_size: int,
    mode: str = "static",
    u8u8: bool = False,
    calibration_manifest: Path | None = None,
    calibration_samples: int = 64,
    synthetic_calibration: bool = False,
    report_path: Path | None = DEFAULT_REPORT_PATH,
    benchmark_runs: int = 30,
    seed: int = 42,
) -> dict[str, Any]:
    """Quantize an FP32 ONNX model to INT8 and emit a benchmark report."""
    if not fp32_model.is_file():
        raise FileNotFoundError(f"FP32 ONNX model not found: {fp32_model}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    effective_mode = mode
    fallback_reason: str | None = None
    weight_type = QuantType.QUInt8 if u8u8 else QuantType.QInt8

    if mode == "static":
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                prep_path = Path(tmp_dir) / "model_prep.onnx"
                quant_pre_process(
                    input_model=str(fp32_model),
                    output_model_path=str(prep_path),
                    skip_symbolic_shape=False,
                )
                reader = ManifestCalibrationDataReader(
                    img_size=img_size,
                    calibration_samples=calibration_samples,
                    manifest_path=calibration_manifest,
                    synthetic=synthetic_calibration,
                    seed=seed,
                )
                quantize_static(
                    model_input=str(prep_path),
                    model_output=str(output_path),
                    calibration_data_reader=reader,
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8,
                    weight_type=weight_type,
                    per_channel=True,
                    reduce_range=True,
                    calibrate_method=CalibrationMethod.Entropy,
                )
                _verify_session(output_path, img_size)
                logger.info(
                    "Static QDQ INT8 quantization succeeded (u8u8={}): {}",
                    u8u8,
                    output_path.as_posix(),
                )
        except Exception as exc:
            fallback_reason = str(exc)
            effective_mode = "dynamic"
            logger.warning(
                "Static INT8 quantization failed ({}); falling back to dynamic INT8 quantization.",
                fallback_reason,
            )
            quantize_dynamic(
                model_input=str(fp32_model),
                model_output=str(output_path),
                weight_type=weight_type,
            )
            _verify_session(output_path, img_size)
    elif mode == "dynamic":
        quantize_dynamic(
            model_input=str(fp32_model),
            model_output=str(output_path),
            weight_type=weight_type,
        )
        _verify_session(output_path, img_size)
        logger.info("Dynamic INT8 quantization succeeded: {}", output_path.as_posix())
    else:
        raise ValueError(f"Unsupported quantization mode '{mode}'. Expected 'static' or 'dynamic'.")

    warmup = min(5, max(1, benchmark_runs // 3))
    fp32_stats = _benchmark_onnx(
        fp32_model, img_size=img_size, runs=benchmark_runs, warmup_runs=warmup, seed=seed
    )
    int8_stats = _benchmark_onnx(
        output_path, img_size=img_size, runs=benchmark_runs, warmup_runs=warmup, seed=seed
    )
    size_reduction_pct = round(
        (1.0 - (int8_stats["file_size_mb"] / max(fp32_stats["file_size_mb"], 1e-9))) * 100.0,
        2,
    )

    report: dict[str, Any] = {
        "fp32_model": fp32_model.as_posix(),
        "int8_model": output_path.as_posix(),
        "requested_mode": mode,
        "effective_mode": effective_mode,
        "u8u8": u8u8,
        "per_channel": True,
        "reduce_range": True,
        "calibrate_method": "Entropy",
        "fallback_reason": fallback_reason,
        "calibration_samples": calibration_samples,
        "synthetic_calibration": synthetic_calibration,
        "benchmark_runs": benchmark_runs,
        "fp32": fp32_stats,
        "int8": int8_stats,
        "size_reduction_pct": size_reduction_pct,
    }

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.info("Wrote quantization report to {}", report_path.as_posix())

    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantize FP32 ONNX model to INT8.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--fp32-model", type=Path, default=DEFAULT_FP32_MODEL)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--mode", choices=["static", "dynamic"], default="static")
    parser.add_argument(
        "--u8u8",
        action="store_true",
        help="Use QUInt8 for both activations and weights (saturation-free on non-VNNI CPUs).",
    )
    parser.add_argument("--calibration-samples", type=int, default=64)
    parser.add_argument("--synthetic-calibration", action="store_true")
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--benchmark-runs", type=int, default=30)
    return parser.parse_args()


def main() -> None:
    """CLI entry point for INT8 ONNX quantization."""
    args = _parse_args()
    cfg = load_config(args.config)
    output_path = args.output if args.output is not None else Path(cfg.serving.onnx_model_path)
    calibration_manifest = (
        None
        if args.synthetic_calibration
        else Path(cfg.data.manifests_dir) / "val.csv"
    )
    quantize_model(
        fp32_model=args.fp32_model,
        output_path=output_path,
        img_size=cfg.data.img_size,
        mode=args.mode,
        u8u8=args.u8u8,
        calibration_manifest=calibration_manifest,
        calibration_samples=args.calibration_samples,
        synthetic_calibration=args.synthetic_calibration,
        report_path=args.report_path,
        benchmark_runs=args.benchmark_runs,
        seed=cfg.data.seed,
    )


if __name__ == "__main__":
    main()
