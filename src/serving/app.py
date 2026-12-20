"""Async micro-batched FastAPI inference service backed by ONNX Runtime.

CRITICAL: This module must never import ``torch`` or ``timm`` at the top level.
"""

from __future__ import annotations

import asyncio
import io
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Protocol

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, status
from loguru import logger
from PIL import Image, UnidentifiedImageError
from prometheus_client import Counter, Histogram
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel

from src.active_learning.queue import ReviewQueueManager
from src.schemas.contracts import AppConfig, PredictionResponse, ReviewQueueItem, load_config
from src.utils.preprocessing import preprocess_pil_to_chw, softmax

PREDICTIONS_TOTAL = Counter(
    "defect_predictions_total",
    "Total number of defect predictions served.",
    ["predicted_class"],
)
ACTIVE_LEARNING_ROUTED_TOTAL = Counter(
    "active_learning_routed_total",
    "Total number of uncertain predictions routed to the active learning review queue.",
)
INFERENCE_BATCH_SIZE = Histogram(
    "inference_batch_size",
    "Observed dynamic micro-batch sizes during inference.",
    buckets=(1, 2, 4, 8, 16, 32),
)


class LabelRequest(BaseModel):
    """Request payload for labeling a queued active learning item."""

    human_label: str


class InferenceRunner(Protocol):
    """Protocol implemented by ONNX Runtime and test double inference runners."""

    def predict_batch(self, batch: np.ndarray) -> np.ndarray:
        """Run batched forward pass returning logits of shape ``(B, num_classes)``."""
        ...


class ONNXInferenceRunner:
    """CPU ONNX Runtime session wrapper."""

    def __init__(self, model_path: Path) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"ONNX model file not found: {model_path}")
        self.model_path = model_path
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def predict_batch(self, batch: np.ndarray) -> np.ndarray:
        """Run inference on a float32 NCHW batch and return logits."""
        outputs = self.session.run(None, {self.input_name: batch})
        return np.asarray(outputs[0], dtype=np.float32)


@dataclass
class _BatchRequest:
    tensor: np.ndarray
    future: asyncio.Future[np.ndarray]


class AsyncMicroBatcher:
    """Asyncio worker that groups concurrent requests into dynamic micro-batches."""

    def __init__(
        self,
        runner: InferenceRunner,
        max_batch_size: int,
        batch_timeout_ms: int,
    ) -> None:
        self.runner = runner
        self.max_batch_size = max_batch_size
        self.batch_timeout_s = batch_timeout_ms / 1000.0
        self._queue: asyncio.Queue[_BatchRequest] = asyncio.Queue()
        self._worker_task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._worker_loop())

    async def stop(self) -> None:
        if self._worker_task is not None and not self._worker_task.done():
            self._worker_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._worker_task
        self._worker_task = None

        while not self._queue.empty():
            req = self._queue.get_nowait()
            if not req.future.done():
                req.future.set_exception(RuntimeError("Inference service is shutting down."))

    async def submit(self, tensor: np.ndarray) -> np.ndarray:
        loop = asyncio.get_running_loop()
        future: asyncio.Future[np.ndarray] = loop.create_future()
        await self._queue.put(_BatchRequest(tensor=tensor, future=future))
        return await future

    async def _worker_loop(self) -> None:
        while True:
            first = await self._queue.get()
            batch_items: list[_BatchRequest] = [first]
            deadline = time.monotonic() + self.batch_timeout_s

            while len(batch_items) < self.max_batch_size:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    item = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                    batch_items.append(item)
                except TimeoutError:
                    break

            batch_array = np.stack([item.tensor for item in batch_items], axis=0)
            INFERENCE_BATCH_SIZE.observe(len(batch_items))

            try:
                logits = await asyncio.to_thread(self.runner.predict_batch, batch_array)
            except Exception as exc:
                for item in batch_items:
                    if not item.future.done():
                        item.future.set_exception(exc)
                continue

            for idx, item in enumerate(batch_items):
                if not item.future.done():
                    item.future.set_result(logits[idx])


def _try_generate_gradcam(
    cfg: AppConfig,
    image: Image.Image,
    input_chw: np.ndarray,
    target_class: int,
) -> str | None:
    """Lazily compute Grad-CAM overlay if torch/timm and checkpoint are available."""
    checkpoint_path = Path(cfg.train.checkpoint_path)
    if not checkpoint_path.is_file():
        logger.warning(
            "Grad-CAM requested but checkpoint not found at {}; returning None.",
            checkpoint_path.as_posix(),
        )
        return None

    try:
        import timm
        import torch

        from src.models.explain import generate_gradcam_base64
    except ImportError as exc:
        logger.warning("Grad-CAM dependencies unavailable ({}); returning None.", exc)
        return None

    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model_name = str(checkpoint["model_name"])
        class_names = list(checkpoint["class_names"])
        model = timm.create_model(
            model_name,
            pretrained=False,
            num_classes=len(class_names),
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        tensor = torch.from_numpy(input_chw).float()
        return generate_gradcam_base64(
            model=model,
            input_tensor=tensor,
            original_image=image,
            target_class=target_class,
        )
    except Exception as exc:
        logger.warning("Grad-CAM generation failed ({}); returning None.", exc)
        return None


def create_app(
    cfg: AppConfig | None = None,
    runner: InferenceRunner | None = None,
    queue_manager: ReviewQueueManager | None = None,
) -> FastAPI:
    """Build and configure the FastAPI defect inspection microservice."""
    resolved_cfg = cfg if cfg is not None else load_config()
    resolved_queue = (
        queue_manager
        if queue_manager is not None
        else ReviewQueueManager(
            queue_dir=Path(resolved_cfg.active_learning.queue_dir),
            low_conf_min=resolved_cfg.active_learning.low_conf_min,
            low_conf_max=resolved_cfg.active_learning.low_conf_max,
            class_names=resolved_cfg.data.class_names,
        )
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.cfg = resolved_cfg
        application.state.queue_manager = resolved_queue
        application.state.batcher = None

        active_runner = runner
        if active_runner is None:
            model_path = Path(resolved_cfg.serving.onnx_model_path)
            if model_path.is_file():
                active_runner = ONNXInferenceRunner(model_path)
                logger.info("Loaded ONNX model from {}", model_path.as_posix())
            else:
                logger.warning(
                    "ONNX model not found at {}; /ready will return 503.",
                    model_path.as_posix(),
                )

        if active_runner is not None:
            batcher = AsyncMicroBatcher(
                runner=active_runner,
                max_batch_size=resolved_cfg.serving.max_batch_size,
                batch_timeout_ms=resolved_cfg.serving.batch_timeout_ms,
            )
            await batcher.start()
            application.state.batcher = batcher

        try:
            yield
        finally:
            batcher_to_stop: AsyncMicroBatcher | None = application.state.batcher
            if batcher_to_stop is not None:
                await batcher_to_stop.stop()
            application.state.batcher = None

    application = FastAPI(
        title="Industrial Defect Inspection API",
        version="0.1.0",
        lifespan=lifespan,
    )
    Instrumentator().instrument(application).expose(application, endpoint="/metrics")

    @application.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/ready")
    async def ready() -> dict[str, str]:
        if application.state.batcher is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="ONNX model session is not loaded.",
            )
        return {"status": "ready"}

    @application.post("/predict", response_model=PredictionResponse)
    async def predict(
        file: Annotated[UploadFile, File(...)],
        include_gradcam: Annotated[bool, Query()] = False,
    ) -> PredictionResponse:
        batcher: AsyncMicroBatcher | None = application.state.batcher
        if batcher is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="ONNX model session is not loaded.",
            )

        start = time.perf_counter()
        raw_bytes = await file.read()
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                pil_image = img.convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is not a valid image.",
            ) from exc

        cfg_state: AppConfig = application.state.cfg
        input_chw = preprocess_pil_to_chw(pil_image, cfg_state.data.img_size)
        logits = await batcher.submit(input_chw)
        probs = softmax(logits)

        class_names = cfg_state.data.class_names
        pred_idx = int(np.argmax(probs))
        predicted_class = class_names[pred_idx]
        confidence = float(probs[pred_idx])
        prob_map = {
            name: round(float(probs[idx]), 6) for idx, name in enumerate(class_names)
        }

        request_id = str(uuid.uuid4())
        qm: ReviewQueueManager = application.state.queue_manager
        routed = qm.should_route(confidence)
        if routed:
            qm.enqueue(
                request_id=request_id,
                image=pil_image,
                predicted_class=predicted_class,
                confidence=confidence,
            )
            ACTIVE_LEARNING_ROUTED_TOTAL.inc()

        gradcam_b64: str | None = None
        if include_gradcam:
            gradcam_b64 = await asyncio.to_thread(
                _try_generate_gradcam,
                cfg_state,
                pil_image,
                input_chw,
                pred_idx,
            )

        PREDICTIONS_TOTAL.labels(predicted_class=predicted_class).inc()
        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

        return PredictionResponse(
            request_id=request_id,
            predicted_class=predicted_class,
            confidence=round(confidence, 6),
            probabilities=prob_map,
            routed_to_review=routed,
            gradcam_base64=gradcam_b64,
            latency_ms=latency_ms,
        )

    @application.get("/review-queue", response_model=list[ReviewQueueItem])
    async def get_review_queue(
        pending_only: Annotated[bool, Query()] = True,
    ) -> list[ReviewQueueItem]:
        qm: ReviewQueueManager = application.state.queue_manager
        return qm.list_items(pending_only=pending_only)

    @application.post(
        "/review-queue/{request_id}/label",
        response_model=ReviewQueueItem,
    )
    async def label_review_item(
        request_id: str,
        payload: LabelRequest,
    ) -> ReviewQueueItem:
        qm: ReviewQueueManager = application.state.queue_manager
        try:
            return qm.label_item(request_id=request_id, human_label=payload.human_label)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc

    return application


app = create_app()
