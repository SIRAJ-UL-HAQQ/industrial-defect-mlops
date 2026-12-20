"""Pydantic v2 configuration and data contracts."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

DEFAULT_CONFIG_PATH: Path = Path("configs/params.yaml")
SPLIT_SUM_TOLERANCE: float = 1e-6


class DataSplitsConfig(BaseModel):
    """Stratified dataset split ratios that must sum to 1.0."""

    train_seed: float = Field(gt=0.0, lt=1.0)
    unlabeled_stream: float = Field(gt=0.0, lt=1.0)
    val: float = Field(gt=0.0, lt=1.0)
    test_holdout: float = Field(gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def validate_splits_sum(self) -> DataSplitsConfig:
        total = self.train_seed + self.unlabeled_stream + self.val + self.test_holdout
        if abs(total - 1.0) > SPLIT_SUM_TOLERANCE:
            raise ValueError(
                f"Split ratios must sum to 1.0 (within {SPLIT_SUM_TOLERANCE}), got {total:.8f}."
            )
        return self


class DataConfig(BaseModel):
    """Dataset paths, image dimensions, class names, and split ratios."""

    raw_dir: str
    manifests_dir: str
    seed: int
    img_size: int = Field(gt=0)
    splits: DataSplitsConfig
    class_names: list[str] = Field(min_length=1)


class TrainConfig(BaseModel):
    """Model training hyperparameters and checkpoint path."""

    model_name: str
    epochs: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    lr: float = Field(gt=0.0)
    weight_decay: float = Field(ge=0.0)
    checkpoint_path: str


class ActiveLearningConfig(BaseModel):
    """Active learning uncertainty window and queue configuration."""

    queue_dir: str
    low_conf_min: float = Field(ge=0.0, le=1.0)
    low_conf_max: float = Field(ge=0.0, le=1.0)
    min_samples_to_retrain: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_confidence_bounds(self) -> ActiveLearningConfig:
        if not (0.0 <= self.low_conf_min < self.low_conf_max <= 1.0):
            raise ValueError(
                "Active learning thresholds must satisfy "
                "0.0 <= low_conf_min < low_conf_max <= 1.0, "
                f"got low_conf_min={self.low_conf_min}, low_conf_max={self.low_conf_max}."
            )
        return self


class ServingConfig(BaseModel):
    """ONNX serving path and dynamic batching parameters."""

    onnx_model_path: str
    max_batch_size: int = Field(gt=0)
    batch_timeout_ms: int = Field(gt=0)


class AppConfig(BaseModel):
    """Top-level validated application configuration loaded from params.yaml."""

    data: DataConfig
    train: TrainConfig
    active_learning: ActiveLearningConfig
    serving: ServingConfig


class PredictionResponse(BaseModel):
    """API response contract for single-image defect inference."""

    request_id: str
    predicted_class: str
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float]
    routed_to_review: bool
    gradcam_base64: str | None = None
    latency_ms: float = Field(ge=0.0)


class ReviewQueueItem(BaseModel):
    """Metadata record written to the active learning review queue."""

    request_id: str
    image_path: str
    predicted_class: str
    confidence: float = Field(ge=0.0, le=1.0)
    timestamp_utc: datetime
    human_label: str | None = None
    reviewed: bool = False


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    """Load and validate application configuration from a YAML file."""
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    raw_data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return AppConfig.model_validate(raw_data)
