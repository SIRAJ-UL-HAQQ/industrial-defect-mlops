"""PyTorch dataset and transform builders for NEU-CLS defect classification."""

from __future__ import annotations

import csv
from collections.abc import Callable
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
REQUIRED_COLUMNS: frozenset[str] = frozenset({"image_path", "label", "class_idx"})


def build_transforms(img_size: int, is_train: bool) -> transforms.Compose:
    """Build image preprocessing transforms for training or evaluation.

    Args:
        img_size: Target spatial size (height and width).
        is_train: Whether to include data augmentation transforms.

    Returns:
        A torchvision ``Compose`` transform pipeline outputting normalized tensors.
    """
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.15, contrast=0.15),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class DefectDataset(Dataset[tuple[torch.Tensor, int]]):
    """Dataset reading ``image_path,label,class_idx`` rows from a CSV manifest."""

    def __init__(
        self,
        manifest_path: Path,
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
        root_dir: Path | None = None,
    ) -> None:
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

        self.manifest_path = manifest_path
        self.transform: Callable[[Image.Image], torch.Tensor] = (
            transform if transform is not None else transforms.ToTensor()
        )
        self.root_dir = root_dir
        self.samples: list[tuple[Path, int]] = []

        with manifest_path.open("r", encoding="utf-8", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            if reader.fieldnames is None:
                raise ValueError(f"Manifest file is empty: {manifest_path}")
            missing_cols = REQUIRED_COLUMNS - set(reader.fieldnames)
            if missing_cols:
                raise ValueError(
                    f"Manifest {manifest_path} is missing required columns: {sorted(missing_cols)}"
                )

            for row in reader:
                rel_path = Path(row["image_path"])
                img_path = rel_path if rel_path.is_absolute() or root_dir is None else (
                    root_dir / rel_path
                )
                class_idx = int(row["class_idx"])
                self.samples.append((img_path, class_idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        img_path, class_idx = self.samples[index]
        # Convert grayscale NEU-CLS images to 3-channel RGB for ConvNeXt.
        with Image.open(img_path) as image:
            rgb_image = image.convert("RGB")
        tensor = self.transform(rgb_image)
        return tensor, class_idx
