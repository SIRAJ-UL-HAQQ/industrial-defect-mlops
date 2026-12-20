"""Deterministic stratified dataset splitting without duplicating images."""

from __future__ import annotations

import csv
import random
from pathlib import Path

from loguru import logger

from src.schemas.contracts import AppConfig, load_config

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})
SPLIT_NAMES: tuple[str, ...] = ("train_seed", "unlabeled_stream", "val", "test_holdout")
CSV_HEADERS: tuple[str, str, str] = ("image_path", "label", "class_idx")


def _to_relative_posix_path(img_path: Path, raw_dir: Path) -> str:
    """Return a cross-platform relative POSIX path for a dataset image."""
    if not raw_dir.is_absolute():
        return img_path.as_posix()

    cwd = Path.cwd()
    if img_path.is_relative_to(cwd):
        return img_path.relative_to(cwd).as_posix()

    return img_path.relative_to(raw_dir.parent).as_posix()


def _collect_class_images(class_dir: Path) -> list[Path]:
    """Collect image files within a class subdirectory in deterministic order."""
    return sorted(
        (
            path
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda p: p.name,
    )


def prepare_splits(cfg: AppConfig) -> dict[str, Path]:
    """Create stratified CSV manifests for all configured dataset splits.

    Args:
        cfg: Validated application configuration.

    Returns:
        Mapping from split name to the written manifest CSV path.

    Raises:
        FileNotFoundError: If ``raw_dir`` or any configured class directory is missing.
        ValueError: If a class directory contains no supported image files or
            if a split yields negative samples.
    """
    raw_dir = Path(cfg.data.raw_dir)
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw data directory not found: {raw_dir}")

    missing_classes = [
        name for name in cfg.data.class_names if not (raw_dir / name).is_dir()
    ]
    if missing_classes:
        raise FileNotFoundError(
            f"Missing class subdirectories in {raw_dir}: {missing_classes}"
        )

    rng = random.Random(cfg.data.seed)
    split_rows: dict[str, list[tuple[str, str, int]]] = {name: [] for name in SPLIT_NAMES}

    for class_idx, class_name in enumerate(cfg.data.class_names):
        class_dir = raw_dir / class_name
        files = _collect_class_images(class_dir)
        if not files:
            raise ValueError(f"No image files found in class directory: {class_dir}")

        rng.shuffle(files)

        n_total = len(files)
        n_train = round(n_total * cfg.data.splits.train_seed)
        n_unlabeled = round(n_total * cfg.data.splits.unlabeled_stream)
        n_val = round(n_total * cfg.data.splits.val)
        n_test = n_total - n_train - n_unlabeled - n_val

        if n_test < 0:
            raise ValueError(
                f"Split rounding produced negative test_holdout count for class '{class_name}' "
                f"(n_total={n_total}, n_train={n_train}, n_unlabeled={n_unlabeled}, n_val={n_val})."
            )

        idx_unlabeled = n_train + n_unlabeled
        idx_val = idx_unlabeled + n_val

        slices: dict[str, list[Path]] = {
            "train_seed": files[:n_train],
            "unlabeled_stream": files[n_train:idx_unlabeled],
            "val": files[idx_unlabeled:idx_val],
            "test_holdout": files[idx_val:],
        }

        for split_name, split_files in slices.items():
            for img_path in split_files:
                rel_path = _to_relative_posix_path(img_path, raw_dir)
                split_rows[split_name].append((rel_path, class_name, class_idx))

    manifests_dir = Path(cfg.data.manifests_dir)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    output_paths: dict[str, Path] = {}
    for split_name in SPLIT_NAMES:
        manifest_path = manifests_dir / f"{split_name}.csv"
        with manifest_path.open("w", encoding="utf-8", newline="") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(CSV_HEADERS)
            writer.writerows(split_rows[split_name])
        output_paths[split_name] = manifest_path
        logger.info(
            "Wrote {} rows to {} ({})",
            len(split_rows[split_name]),
            manifest_path.as_posix(),
            split_name,
        )

    return output_paths


def main() -> None:
    """CLI entry point for generating stratified dataset split manifests."""
    cfg = load_config()
    prepare_splits(cfg)


if __name__ == "__main__":
    main()
