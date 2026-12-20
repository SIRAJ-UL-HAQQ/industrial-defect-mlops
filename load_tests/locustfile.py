"""Locust load test simulating concurrent factory camera requests to /predict."""

from __future__ import annotations

import io

import numpy as np
from locust import FastHttpUser, between, task
from PIL import Image


def _build_dummy_png_bytes(img_size: int = 224) -> bytes:
    """Create a deterministic in-memory PNG payload once per user."""
    rng = np.random.default_rng(42)
    arr = rng.integers(0, 255, size=(img_size, img_size, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buffer, format="PNG")
    return buffer.getvalue()


class FactoryCameraUser(FastHttpUser):
    """Simulates high-throughput defect inspection camera uploads."""

    wait_time = between(0.05, 0.25)

    def on_start(self) -> None:
        self.image_bytes = _build_dummy_png_bytes(img_size=224)

    @task
    def predict_defect(self) -> None:
        self.client.post(
            "/predict",
            files={"file": ("frame.png", self.image_bytes, "image/png")},
            name="/predict",
        )
