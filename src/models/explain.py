"""Native PyTorch Grad-CAM explainability for ConvNeXt models."""

from __future__ import annotations

import base64
import io
from types import TracebackType

import matplotlib
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.hooks import RemovableHandle


class ConvNeXtGradCAM:
    """Dependency-free Grad-CAM targeting the final stage of a ConvNeXt model."""

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None) -> None:
        self.model = model
        if target_layer is None:
            stages = getattr(model, "stages", None)
            if stages is None:
                raise ValueError(
                    "Could not infer target_layer: model has no 'stages' attribute. "
                    "Pass target_layer explicitly."
                )
            target_layer = stages[-1]

        self.target_layer = target_layer
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handles: list[RemovableHandle] = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(
        self,
        _module: nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor | tuple[torch.Tensor, ...],
    ) -> None:
        tensor = output[0] if isinstance(output, tuple) else output
        self._activations = tensor.detach()

    def _save_gradient(
        self,
        _module: nn.Module,
        _grad_input: tuple[torch.Tensor | None, ...],
        grad_output: tuple[torch.Tensor | None, ...],
    ) -> None:
        grad = grad_output[0]
        if grad is not None:
            self._gradients = grad.detach()

    def remove_hooks(self) -> None:
        """Remove all registered forward and backward hooks."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self) -> ConvNeXtGradCAM:
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_val: BaseException | None,
        _exc_tb: TracebackType | None,
    ) -> None:
        self.remove_hooks()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int | None = None,
    ) -> tuple[np.ndarray, int]:
        """Compute a normalized [0, 1] Grad-CAM heatmap for a single input image.

        Args:
            input_tensor: Input tensor of shape ``(1, C, H, W)`` or ``(C, H, W)``.
            target_class: Optional class index to explain. Defaults to predicted argmax.

        Returns:
            Tuple of ``(heatmap, class_idx)`` where ``heatmap`` is float32 in ``[0, 1]``.
        """
        if input_tensor.ndim == 3:
            batch_tensor = input_tensor.unsqueeze(0)
        elif input_tensor.ndim == 4 and input_tensor.shape[0] == 1:
            batch_tensor = input_tensor
        else:
            raise ValueError(
                f"Expected input_tensor of shape (C, H, W) or (1, C, H, W), "
                f"got {tuple(input_tensor.shape)}."
            )

        self._activations = None
        self._gradients = None
        was_training = self.model.training
        self.model.eval()

        try:
            self.model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                logits = self.model(batch_tensor)
                class_idx = (
                    int(logits.argmax(dim=1).item())
                    if target_class is None
                    else int(target_class)
                )
                score = logits[0, class_idx]
                score.backward()

            if self._activations is None or self._gradients is None:
                raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

            # Global-average pool gradients over spatial dimensions (H, W).
            weights = self._gradients.mean(dim=(2, 3), keepdim=True)
            cam = (weights * self._activations).sum(dim=1).squeeze(0)
            cam = torch.relu(cam)

            cam_np = cam.cpu().numpy().astype(np.float32)
            cam_min = float(cam_np.min())
            cam_max = float(cam_np.max())
            if cam_max > cam_min:
                cam_np = (cam_np - cam_min) / (cam_max - cam_min)
            else:
                cam_np = np.zeros_like(cam_np, dtype=np.float32)
            return cam_np, class_idx
        finally:
            self.model.train(was_training)


def generate_gradcam_base64(
    model: nn.Module,
    input_tensor: torch.Tensor,
    original_image: Image.Image,
    target_class: int | None = None,
    alpha: float = 0.45,
) -> str:
    """Blend a Grad-CAM overlay onto ``original_image`` and return a base64 PNG string."""
    with ConvNeXtGradCAM(model) as gradcam:
        heatmap, _ = gradcam.generate(input_tensor, target_class=target_class)

    heatmap_uint8 = (np.clip(heatmap, 0.0, 1.0) * 255).astype(np.uint8)
    heatmap_resized = Image.fromarray(heatmap_uint8, mode="L").resize(
        original_image.size,
        resample=Image.Resampling.BILINEAR,
    )
    heatmap_norm = np.asarray(heatmap_resized, dtype=np.float32) / 255.0

    colormap = matplotlib.colormaps["jet"]
    colored_rgb = (colormap(heatmap_norm)[..., :3] * 255.0).astype(np.uint8)
    base_rgb = np.asarray(original_image.convert("RGB"), dtype=np.float32)

    blended = np.clip((1.0 - alpha) * base_rgb + alpha * colored_rgb.astype(np.float32), 0, 255)
    overlay_image = Image.fromarray(blended.astype(np.uint8), mode="RGB")

    buffer = io.BytesIO()
    overlay_image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")
