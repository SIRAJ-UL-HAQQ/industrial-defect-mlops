"""Modular ConvNeXt training pipeline with MLflow tracking."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import matplotlib
import mlflow
import numpy as np
import timm
import torch
from loguru import logger
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from src.models.dataset import DefectDataset, build_transforms
from src.schemas.contracts import DEFAULT_CONFIG_PATH, AppConfig, load_config

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CONFUSION_MATRIX_PATH: Path = Path("reports/confusion_matrix_val.png")
MLRUNS_DIR: Path = Path("mlruns")


def set_seed(seed: int) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _save_confusion_matrix(
    y_true: list[int],
    y_pred: list[int],
    class_names: list[str],
    output_path: Path,
) -> Path:
    """Render and save a validation confusion matrix PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(8, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=30, colorbar=False)
    ax.set_title("Validation Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _evaluate(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float, float, list[int], list[int]]:
    """Evaluate model loss, accuracy, macro-F1, and predictions on a DataLoader."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    y_true: list[int] = []
    y_pred: list[int] = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)

            batch_size = targets.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            preds = logits.argmax(dim=1)
            y_true.extend(targets.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

    avg_loss = total_loss / max(total_samples, 1)
    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return avg_loss, accuracy, macro_f1, y_true, y_pred


def train(
    cfg: AppConfig,
    train_manifest: Path,
    epochs_override: int | None = None,
    pretrained: bool = True,
    mlruns_dir: Path = MLRUNS_DIR,
    confusion_matrix_path: Path = CONFUSION_MATRIX_PATH,
) -> Path:
    """Train the configured ConvNeXt model and log metrics/artifacts to MLflow."""
    set_seed(cfg.data.seed)
    epochs = epochs_override if epochs_override is not None else cfg.train.epochs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    logger.info("Training device: {} (AMP enabled: {})", device, use_amp)

    val_manifest = Path(cfg.data.manifests_dir) / "val.csv"
    train_ds = DefectDataset(
        manifest_path=train_manifest,
        transform=build_transforms(cfg.data.img_size, is_train=True),
    )
    val_ds = DefectDataset(
        manifest_path=val_manifest,
        transform=build_transforms(cfg.data.img_size, is_train=False),
    )

    train_loader: DataLoader[tuple[torch.Tensor, int]] = DataLoader(
        train_ds,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=use_amp,
    )
    val_loader: DataLoader[tuple[torch.Tensor, int]] = DataLoader(
        val_ds,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=use_amp,
    )

    model = timm.create_model(
        cfg.train.model_name,
        pretrained=pretrained,
        num_classes=len(cfg.data.class_names),
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    checkpoint_path = Path(cfg.train.checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    mlruns_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(mlruns_dir.resolve().as_uri())
    mlflow.set_experiment("industrial-defect-inspection")

    best_f1 = -1.0
    best_y_true: list[int] = []
    best_y_pred: list[int] = []

    with mlflow.start_run():
        mlflow.log_params(
            {
                "model_name": cfg.train.model_name,
                "pretrained": pretrained,
                "epochs": epochs,
                "batch_size": cfg.train.batch_size,
                "lr": cfg.train.lr,
                "weight_decay": cfg.train.weight_decay,
                "img_size": cfg.data.img_size,
                "seed": cfg.data.seed,
                "num_classes": len(cfg.data.class_names),
                "train_manifest": train_manifest.as_posix(),
                "val_manifest": val_manifest.as_posix(),
                "device": str(device),
            }
        )

        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            total_train = 0

            for images, targets in train_loader:
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    logits = model(images)
                    loss = criterion(logits, targets)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                batch_size = targets.size(0)
                running_loss += float(loss.item()) * batch_size
                total_train += batch_size

            scheduler.step()
            train_loss = running_loss / max(total_train, 1)
            val_loss, val_acc, val_f1, y_true, y_pred = _evaluate(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                use_amp=use_amp,
            )

            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_accuracy": val_acc,
                    "val_macro_f1": val_f1,
                },
                step=epoch,
            )
            logger.info(
                "Epoch {}/{} | train_loss={:.4f} val_loss={:.4f} val_acc={:.4f} val_f1={:.4f}",
                epoch,
                epochs,
                train_loss,
                val_loss,
                val_acc,
                val_f1,
            )

            if val_f1 > best_f1:
                best_f1 = val_f1
                best_y_true = y_true
                best_y_pred = y_pred
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "model_name": cfg.train.model_name,
                        "class_names": cfg.data.class_names,
                        "img_size": cfg.data.img_size,
                        "val_macro_f1": best_f1,
                    },
                    checkpoint_path,
                )
                logger.info("Saved best checkpoint to {} (val_f1={:.4f})", checkpoint_path, best_f1)

        if best_y_true:
            cm_path = _save_confusion_matrix(
                y_true=best_y_true,
                y_pred=best_y_pred,
                class_names=cfg.data.class_names,
                output_path=confusion_matrix_path,
            )
            mlflow.log_artifact(str(cm_path))
            logger.info("Saved confusion matrix to {}", cm_path.as_posix())

        mlflow.log_metric("best_val_macro_f1", best_f1)

    return checkpoint_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ConvNeXt defect classifier.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to params.yaml configuration file.",
    )
    parser.add_argument(
        "--train-manifest",
        type=Path,
        default=None,
        help="Optional override path for training CSV manifest.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional epoch count override for fast dry runs.",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Disable ImageNet pretrained weights (useful for offline smoke tests).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point for model training."""
    args = _parse_args()
    cfg = load_config(args.config)
    train_manifest = (
        args.train_manifest
        if args.train_manifest is not None
        else Path(cfg.data.manifests_dir) / "train_seed.csv"
    )
    train(
        cfg=cfg,
        train_manifest=train_manifest,
        epochs_override=args.epochs,
        pretrained=not args.no_pretrained,
    )


if __name__ == "__main__":
    main()
