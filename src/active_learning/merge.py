"""Merge reviewed active learning samples into a new training manifest CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from loguru import logger

from src.schemas.contracts import DEFAULT_CONFIG_PATH, ReviewQueueItem, load_config

CSV_HEADERS: tuple[str, str, str] = ("image_path", "label", "class_idx")


def merge_reviewed_samples(
    train_seed_manifest: Path,
    queue_file: Path,
    output_manifest: Path,
    class_names: list[str],
) -> int:
    """Merge ``train_seed.csv`` with reviewed items from ``queue.jsonl``.

    Deduplicates entries by normalized POSIX ``image_path`` and writes the merged
    manifest to ``output_manifest``.
    """
    if not train_seed_manifest.is_file():
        raise FileNotFoundError(f"Seed training manifest not found: {train_seed_manifest}")

    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    merged_rows: list[tuple[str, str, int]] = []
    seen_paths: set[str] = set()

    with train_seed_manifest.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            img_path = Path(row["image_path"]).as_posix()
            if img_path in seen_paths:
                continue
            seen_paths.add(img_path)
            merged_rows.append((img_path, row["label"], int(row["class_idx"])))

    added_count = 0
    if queue_file.is_file():
        for line in queue_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            item = ReviewQueueItem.model_validate_json(stripped)
            if not item.reviewed or item.human_label is None:
                continue
            if item.human_label not in class_to_idx:
                raise ValueError(
                    f"Unknown human_label '{item.human_label}' for item {item.request_id}."
                )
            img_path = Path(item.image_path).as_posix()
            if img_path in seen_paths:
                continue
            seen_paths.add(img_path)
            merged_rows.append((img_path, item.human_label, class_to_idx[item.human_label]))
            added_count += 1

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with output_manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_HEADERS)
        writer.writerows(merged_rows)

    logger.info(
        "Merged {} reviewed items into {} (total rows={})",
        added_count,
        output_manifest.as_posix(),
        len(merged_rows),
    )
    return len(merged_rows)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge reviewed queue items into train_merged.csv."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--train-seed", type=Path, default=None)
    parser.add_argument("--queue-file", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    """CLI entry point for merging reviewed active learning samples."""
    args = _parse_args()
    cfg = load_config(args.config)
    manifests_dir = Path(cfg.data.manifests_dir)
    train_seed = (
        args.train_seed if args.train_seed is not None else manifests_dir / "train_seed.csv"
    )
    queue_file = (
        args.queue_file
        if args.queue_file is not None
        else Path(cfg.active_learning.queue_dir) / "queue.jsonl"
    )
    output = args.output if args.output is not None else manifests_dir / "train_merged.csv"

    merge_reviewed_samples(
        train_seed_manifest=train_seed,
        queue_file=queue_file,
        output_manifest=output,
        class_names=cfg.data.class_names,
    )


if __name__ == "__main__":
    main()
