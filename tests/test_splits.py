"""Unit tests for deterministic stratified dataset splitting."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import pytest
from src.data.prepare_splits import prepare_splits
from src.schemas.contracts import (
    ActiveLearningConfig,
    AppConfig,
    DataConfig,
    DataSplitsConfig,
    ServingConfig,
    TrainConfig,
)

CLASS_NAMES: list[str] = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]


def _make_config(raw_dir: Path, manifests_dir: Path, seed: int = 42) -> AppConfig:
    """Construct a validated AppConfig pointing at temporary directories."""
    return AppConfig(
        data=DataConfig(
            raw_dir=str(raw_dir),
            manifests_dir=str(manifests_dir),
            seed=seed,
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
            epochs=15,
            batch_size=32,
            lr=0.0003,
            weight_decay=0.01,
            checkpoint_path="models/best_model.pt",
        ),
        active_learning=ActiveLearningConfig(
            queue_dir="data/review_queue",
            low_conf_min=0.45,
            low_conf_max=0.65,
            min_samples_to_retrain=25,
        ),
        serving=ServingConfig(
            onnx_model_path="models/convnext_tiny_int8.onnx",
            max_batch_size=8,
            batch_timeout_ms=25,
        ),
    )


def _create_synthetic_dataset(raw_dir: Path, images_per_class: int = 20) -> None:
    """Populate a synthetic 6-class dataset with dummy image files."""
    for class_name in CLASS_NAMES:
        class_dir = raw_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(images_per_class):
            (class_dir / f"{class_name}_{idx:03d}.jpg").write_bytes(b"dummy")


def _read_manifest(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read CSV header and row dicts from a manifest file."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames is not None
        rows = list(reader)
        return list(reader.fieldnames), rows


def test_stratified_split_ratios_and_no_overlap(tmp_path: Path) -> None:
    """Splits achieve exact 60/20/10/10 per-class counts with zero overlap."""
    raw_dir = tmp_path / "data" / "raw"
    manifests_dir = tmp_path / "data" / "manifests"
    _create_synthetic_dataset(raw_dir, images_per_class=20)

    output_paths = prepare_splits(_make_config(raw_dir, manifests_dir))
    expected_per_class = {
        "train_seed": 12,
        "unlabeled_stream": 4,
        "val": 2,
        "test_holdout": 2,
    }

    seen_paths: set[str] = set()
    class_to_idx = {name: str(idx) for idx, name in enumerate(CLASS_NAMES)}

    for split_name, expected_count in expected_per_class.items():
        headers, rows = _read_manifest(output_paths[split_name])
        assert headers == ["image_path", "label", "class_idx"]

        counts = Counter(row["label"] for row in rows)
        for class_name in CLASS_NAMES:
            assert counts[class_name] == expected_count

        for row in rows:
            image_path = row["image_path"]
            assert "\\" not in image_path
            assert not Path(image_path).is_absolute()
            assert row["class_idx"] == class_to_idx[row["label"]]
            assert image_path not in seen_paths
            seen_paths.add(image_path)

    assert len(seen_paths) == len(CLASS_NAMES) * 20


def test_split_is_deterministic_for_same_seed(tmp_path: Path) -> None:
    """Running prepare_splits twice with the same seed yields identical CSVs."""
    raw_dir = tmp_path / "data" / "raw"
    manifests_a = tmp_path / "manifests_a"
    manifests_b = tmp_path / "manifests_b"
    _create_synthetic_dataset(raw_dir, images_per_class=20)

    paths_a = prepare_splits(_make_config(raw_dir, manifests_a, seed=42))
    paths_b = prepare_splits(_make_config(raw_dir, manifests_b, seed=42))

    for split_name in paths_a:
        assert paths_a[split_name].read_text(encoding="utf-8") == paths_b[split_name].read_text(
            encoding="utf-8"
        )


def test_missing_class_directory_raises(tmp_path: Path) -> None:
    """Missing one of the 6 configured class directories raises FileNotFoundError."""
    raw_dir = tmp_path / "data" / "raw"
    manifests_dir = tmp_path / "data" / "manifests"
    _create_synthetic_dataset(raw_dir, images_per_class=5)
    # Remove one class folder
    for child in (raw_dir / "scratches").iterdir():
        child.unlink()
    (raw_dir / "scratches").rmdir()

    with pytest.raises(FileNotFoundError, match="scratches"):
        prepare_splits(_make_config(raw_dir, manifests_dir))
