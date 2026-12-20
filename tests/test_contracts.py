"""Unit tests for Pydantic v2 config and API contracts."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError
from src.schemas.contracts import (
    ActiveLearningConfig,
    DataSplitsConfig,
    PredictionResponse,
    ReviewQueueItem,
    load_config,
)


def test_load_valid_config() -> None:
    """Default configs/params.yaml loads and validates cleanly."""
    cfg = load_config()
    assert cfg.data.raw_dir == "data/raw"
    assert cfg.data.manifests_dir == "data/manifests"
    assert cfg.data.seed == 42
    assert cfg.data.img_size == 224
    assert len(cfg.data.class_names) == 6
    assert cfg.train.model_name == "convnext_atto"
    assert cfg.active_learning.low_conf_min == 0.45
    assert cfg.active_learning.low_conf_max == 0.65
    assert cfg.serving.onnx_model_path == "models/model_int8.onnx"
    assert cfg.serving.max_batch_size == 8


@pytest.mark.parametrize(
    ("train_seed", "unlabeled_stream", "val", "test_holdout"),
    [
        (0.65, 0.20, 0.10, 0.10),  # sums to 1.05
        (0.50, 0.20, 0.10, 0.10),  # sums to 0.90
        (0.60, 0.20, 0.10, 0.10001),  # exceeds 1e-6 tolerance
    ],
)
def test_invalid_split_sum_rejected(
    train_seed: float,
    unlabeled_stream: float,
    val: float,
    test_holdout: float,
) -> None:
    """Split ratios not summing to 1.0 within tolerance raise ValidationError."""
    with pytest.raises(ValidationError):
        DataSplitsConfig(
            train_seed=train_seed,
            unlabeled_stream=unlabeled_stream,
            val=val,
            test_holdout=test_holdout,
        )


@pytest.mark.parametrize(
    ("low_conf_min", "low_conf_max"),
    [
        (0.65, 0.45),  # min > max
        (0.50, 0.50),  # min == max
        (-0.10, 0.65),  # min < 0.0
        (0.45, 1.10),  # max > 1.0
    ],
)
def test_invalid_active_learning_thresholds_rejected(
    low_conf_min: float,
    low_conf_max: float,
) -> None:
    """Invalid active learning confidence windows raise ValidationError."""
    with pytest.raises(ValidationError):
        ActiveLearningConfig(
            queue_dir="data/review_queue",
            low_conf_min=low_conf_min,
            low_conf_max=low_conf_max,
            min_samples_to_retrain=25,
        )


def test_prediction_response_bounds() -> None:
    """PredictionResponse validates confidence in [0, 1] and non-negative latency."""
    valid = PredictionResponse(
        request_id="req-001",
        predicted_class="scratches",
        confidence=0.92,
        probabilities={"scratches": 0.92, "crazing": 0.08},
        routed_to_review=False,
        latency_ms=12.4,
    )
    assert valid.gradcam_base64 is None

    with pytest.raises(ValidationError):
        PredictionResponse(
            request_id="req-002",
            predicted_class="scratches",
            confidence=1.01,
            probabilities={"scratches": 1.01},
            routed_to_review=False,
            latency_ms=10.0,
        )

    with pytest.raises(ValidationError):
        PredictionResponse(
            request_id="req-003",
            predicted_class="scratches",
            confidence=-0.05,
            probabilities={"scratches": -0.05},
            routed_to_review=False,
            latency_ms=10.0,
        )

    with pytest.raises(ValidationError):
        PredictionResponse(
            request_id="req-004",
            predicted_class="scratches",
            confidence=0.5,
            probabilities={"scratches": 0.5},
            routed_to_review=True,
            latency_ms=-1.0,
        )


def test_review_queue_item_validation() -> None:
    """ReviewQueueItem sets defaults and enforces confidence bounds."""
    item = ReviewQueueItem(
        request_id="req-100",
        image_path="data/review_queue/req-100.jpg",
        predicted_class="patches",
        confidence=0.55,
        timestamp_utc=datetime.now(UTC),
    )
    assert item.human_label is None
    assert item.reviewed is False

    with pytest.raises(ValidationError):
        ReviewQueueItem(
            request_id="req-101",
            image_path="data/review_queue/req-101.jpg",
            predicted_class="patches",
            confidence=1.5,
            timestamp_utc=datetime.now(UTC),
        )
