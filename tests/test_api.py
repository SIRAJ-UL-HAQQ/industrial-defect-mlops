"""API tests for the async micro-batched FastAPI defect inspection service."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
from src.active_learning.queue import ReviewQueueManager
from src.schemas.contracts import (
    ActiveLearningConfig,
    AppConfig,
    DataConfig,
    DataSplitsConfig,
    ServingConfig,
    TrainConfig,
)
from src.serving.app import create_app

CLASS_NAMES: list[str] = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]


class _FakeRunner:
    """Mock InferenceRunner returning predetermined logits for each sample."""

    def __init__(self, logits_row: list[float]) -> None:
        self._row = np.array(logits_row, dtype=np.float32)

    def predict_batch(self, batch: np.ndarray) -> np.ndarray:
        return np.repeat(self._row[np.newaxis, :], repeats=batch.shape[0], axis=0)


def _make_config(tmp_path: Path) -> AppConfig:
    return AppConfig(
        data=DataConfig(
            raw_dir=str(tmp_path / "raw"),
            manifests_dir=str(tmp_path / "manifests"),
            seed=42,
            img_size=224,
            splits=DataSplitsConfig(
                train_seed=0.60,
                unlabeled_stream=0.20,
                val=0.10,
                test_holdout=0.10,
            ),
            class_names=CLASS_NAMES,
        ),
        train=TrainConfig(
            model_name="convnext_tiny",
            epochs=1,
            batch_size=4,
            lr=0.0003,
            weight_decay=0.01,
            checkpoint_path=str(tmp_path / "missing_best_model.pt"),
        ),
        active_learning=ActiveLearningConfig(
            queue_dir=str(tmp_path / "review_queue"),
            low_conf_min=0.45,
            low_conf_max=0.65,
            min_samples_to_retrain=25,
        ),
        serving=ServingConfig(
            onnx_model_path=str(tmp_path / "missing_model.onnx"),
            max_batch_size=4,
            batch_timeout_ms=10,
        ),
    )


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8), mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def test_health_and_unready(tmp_path: Path) -> None:
    """/health returns ok and /ready returns 503 when no ONNX model is loaded."""
    cfg = _make_config(tmp_path)
    app = create_app(cfg=cfg)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/ready").status_code == 503


def test_high_confidence_predict_and_metrics(tmp_path: Path) -> None:
    """High-confidence predictions do not route to review and increment /metrics."""
    cfg = _make_config(tmp_path)
    qm = ReviewQueueManager(
        queue_dir=Path(cfg.active_learning.queue_dir),
        low_conf_min=cfg.active_learning.low_conf_min,
        low_conf_max=cfg.active_learning.low_conf_max,
        class_names=cfg.data.class_names,
    )
    # Softmax heavily peaked on class 5 ("scratches").
    runner = _FakeRunner([0.0, 0.0, 0.0, 0.0, 0.0, 8.0])
    app = create_app(cfg=cfg, runner=runner, queue_manager=qm)

    with TestClient(app) as client:
        assert client.get("/ready").status_code == 200
        response = client.post(
            "/predict",
            files={"file": ("sample.png", _png_bytes(), "image/png")},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["predicted_class"] == "scratches"
        assert body["confidence"] > 0.95
        assert body["routed_to_review"] is False
        assert body["gradcam_base64"] is None

        assert client.get("/review-queue").json() == []

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "defect_predictions_total" in metrics.text


def test_uncertain_predict_routes_and_labels(tmp_path: Path) -> None:
    """Uncertain predictions (~0.55 confidence) route to queue and can be labeled."""
    cfg = _make_config(tmp_path)
    qm = ReviewQueueManager(
        queue_dir=Path(cfg.active_learning.queue_dir),
        low_conf_min=cfg.active_learning.low_conf_min,
        low_conf_max=cfg.active_learning.low_conf_max,
        class_names=cfg.data.class_names,
    )
    # exp(1.81) / (exp(1.81) + 5) ≈ 0.55
    runner = _FakeRunner([1.81, 0.0, 0.0, 0.0, 0.0, 0.0])
    app = create_app(cfg=cfg, runner=runner, queue_manager=qm)

    with TestClient(app) as client:
        resp = client.post(
            "/predict?include_gradcam=true",
            files={"file": ("uncertain.png", _png_bytes(), "image/png")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["predicted_class"] == "crazing"
        assert 0.45 <= body["confidence"] <= 0.65
        assert body["routed_to_review"] is True
        # Checkpoint doesn't exist in tmp_path, so Grad-CAM degrades cleanly to None.
        assert body["gradcam_base64"] is None

        pending = client.get("/review-queue").json()
        assert len(pending) == 1
        req_id = pending[0]["request_id"]

        label_resp = client.post(
            f"/review-queue/{req_id}/label",
            json={"human_label": "inclusion"},
        )
        assert label_resp.status_code == 200
        labeled = label_resp.json()
        assert labeled["reviewed"] is True
        assert labeled["human_label"] == "inclusion"

        assert client.get("/review-queue").json() == []
