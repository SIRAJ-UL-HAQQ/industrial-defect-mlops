"""Thread-safe active learning review queue manager."""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image

from src.schemas.contracts import ReviewQueueItem


class ReviewQueueManager:
    """Persists uncertain prediction samples in JSONL metadata + PNG files."""

    def __init__(
        self,
        queue_dir: Path,
        low_conf_min: float,
        low_conf_max: float,
        class_names: list[str],
    ) -> None:
        self.queue_dir = queue_dir
        self.images_dir = queue_dir / "images"
        self.queue_file = queue_dir / "queue.jsonl"
        self.low_conf_min = low_conf_min
        self.low_conf_max = low_conf_max
        self.class_names = list(class_names)
        self._lock = threading.Lock()

        self.images_dir.mkdir(parents=True, exist_ok=True)

    def should_route(self, confidence: float) -> bool:
        """Return True when confidence lies inside the active learning window."""
        return self.low_conf_min <= confidence <= self.low_conf_max

    def _read_all_unlocked(self) -> list[ReviewQueueItem]:
        if not self.queue_file.is_file():
            return []
        items: list[ReviewQueueItem] = []
        for line in self.queue_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped:
                items.append(ReviewQueueItem.model_validate_json(stripped))
        return items

    def _write_all_unlocked(self, items: list[ReviewQueueItem]) -> None:
        self.queue_dir.mkdir(parents=True, exist_ok=True)
        content = "\n".join(item.model_dump_json() for item in items)
        if content:
            content += "\n"
        self.queue_file.write_text(content, encoding="utf-8")

    def enqueue(
        self,
        request_id: str,
        image: Image.Image,
        predicted_class: str,
        confidence: float,
    ) -> ReviewQueueItem:
        """Persist raw image and append a pending ReviewQueueItem to queue.jsonl."""
        image_path = self.images_dir / f"{request_id}.png"
        item = ReviewQueueItem(
            request_id=request_id,
            image_path=image_path.as_posix(),
            predicted_class=predicted_class,
            confidence=confidence,
            timestamp_utc=datetime.now(UTC),
            human_label=None,
            reviewed=False,
        )

        with self._lock:
            self.images_dir.mkdir(parents=True, exist_ok=True)
            image.convert("RGB").save(image_path, format="PNG")
            with self.queue_file.open("a", encoding="utf-8") as handle:
                handle.write(item.model_dump_json() + "\n")

        return item

    def list_items(self, pending_only: bool = True) -> list[ReviewQueueItem]:
        """Return queued items, optionally filtered to unreviewed items only."""
        with self._lock:
            items = self._read_all_unlocked()
        if pending_only:
            return [item for item in items if not item.reviewed]
        return items

    def label_item(self, request_id: str, human_label: str) -> ReviewQueueItem:
        """Validate and persist a human-provided defect label for a queued item."""
        if human_label not in self.class_names:
            raise ValueError(
                f"Invalid label '{human_label}'. Must be one of {self.class_names}."
            )

        with self._lock:
            items = self._read_all_unlocked()
            updated_item: ReviewQueueItem | None = None
            updated_items: list[ReviewQueueItem] = []

            for item in items:
                if item.request_id == request_id:
                    updated_item = item.model_copy(
                        update={"human_label": human_label, "reviewed": True}
                    )
                    updated_items.append(updated_item)
                else:
                    updated_items.append(item)

            if updated_item is None:
                raise KeyError(f"Review queue item not found: {request_id}")

            self._write_all_unlocked(updated_items)
            return updated_item
