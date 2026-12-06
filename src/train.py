import argparse
import csv
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from sklearn.metrics import confusion_matrix, mean_absolute_error

from src.dataset import NUM_CLASSES, get_data_loaders
from src.evaluate import calculate_metrics, evaluate_model
from src.gradcam import create_gradcam_examples
from src.losses import ordinal_loss
from src.models import build_model


MODEL_NAMES = ("cnn", "resnet18", "efficientnet_b0")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def train_epoch(model, loader, optimizer, device, stage: str) -> float:
    model.train()
    if model.name != "cnn":
        model.backbone.eval()
        if stage == "finetune":
            last_block = model.backbone.layer4 if model.name == "resnet18" else model.backbone.features[-1]
            last_block.train()

    total_loss = 0.0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.reshape(-1).to(device=device, dtype=torch.long, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = ordinal_loss(logits, labels, num_classes=NUM_CLASSES)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
    return total_loss / len(loader.dataset)


def _training_stages(model_name: str, epochs: int, stage1_epochs: int):
    if model_name == "cnn":
        return [("finetune", epochs)]
    head_epochs = min(stage1_epochs, epochs)
    stages = []
    if head_epochs:
        stages.append(("head", head_epochs))
    if epochs > head_epochs:
        stages.append(("finetune", epochs - head_epochs))
    return stages


def train_model(
    model_name: str,
    loaders: dict,
    device: torch.device,
    args,
    checkpoint_dir: Path,
):
    model = build_model(model_name, pretrained=model_name != "cnn").to(device)
    checkpoint_path = checkpoint_dir / f"{model_name}_{args.size}_best.pt"
    best_val_mae = float("inf")
    saved_checkpoint = False
    history = []
    total_epoch = 0

    for stage, stage_epochs in _training_stages(model_name, args.epochs, args.stage1_epochs):
        model.configure_stage(stage)
        trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not trainable_parameters:
            raise RuntimeError(f"No trainable parameters were selected for {model_name} stage '{stage}'.")
        learning_rate = args.lr if stage == "head" or model_name == "cnn" else args.finetune_lr
        optimizer = torch.optim.Adam(trainable_parameters, lr=learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=args.scheduler_patience,
        )
        stale_epochs = 0
        print(f"\n{model_name} | stage={stage} | epochs={stage_epochs} | lr={learning_rate:g}")

        for stage_epoch in range(1, stage_epochs + 1):
            total_epoch += 1
            train_loss = train_epoch(model, loaders["train"], optimizer, device, stage)
            val_metrics, _, _ = evaluate_model(model, loaders["val"], device)
            val_mae = val_metrics["MAE"]
            scheduler.step(val_mae)
            history.append(
                {
                    "epoch": total_epoch,
                    "stage": stage,
                    "train_loss": train_loss,
                    "val_mae": val_mae,
                    "lr": optimizer.param_groups[0]["lr"],
                }
            )
            print(
                f"Epoch {total_epoch:02d}/{args.epochs} "
                f"({stage_epoch:02d}/{stage_epochs:02d}) | "
                f"train ordinal loss={train_loss:.4f} | val MAE={val_mae:.4f}"
            )

            if val_mae < best_val_mae:
                best_val_mae = val_mae
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "model_name": model_name,
                        "num_classes": NUM_CLASSES,
                        "image_size": args.size,
                        "seed": args.seed,
                        "best_val_mae": best_val_mae,
                        "training_config": {
                            "epochs": args.epochs,
                            "stage1_epochs": args.stage1_epochs,
                            "lr": args.lr,
                            "finetune_lr": args.finetune_lr,
                            "batch_size": args.batch_size,
                            "balanced_sampling": not args.no_balanced_sampling,
                        },
                    },
                    checkpoint_path,
                )
                saved_checkpoint = True
                stale_epochs = 0
            else:
                stale_epochs += 1

            if stale_epochs >= args.patience:
                print(f"Early stopping {model_name} at epoch {total_epoch}.")
                break

    if not saved_checkpoint:
        raise RuntimeError(f"Training produced no finite validation checkpoint for {model_name}.")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    return model, history, checkpoint_path


def _write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Cannot write an empty results table to {path}.")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _save_learning_curves(model_name: str, size: int, history: list[dict], results_dir: Path) -> None:
    epochs = [item["epoch"] for item in history]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [item["train_loss"] for item in history])
    axes[0].set_title("Ordinal training loss")
    axes[1].plot(epochs, [item["val_mae"] for item in history])
    axes[1].set_title("Validation MAE")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(results_dir / f"{model_name}_{size}_training.png", dpi=150)
    plt.close(figure)


def _save_test_diagnostics(
    model_name: str,
    size: int,
    predictions: np.ndarray,
    targets: np.ndarray,
    results_dir: Path,
) -> None:
    rounded = np.clip(np.floor(predictions + 0.5), 0, 4).astype(int)
    matrix = confusion_matrix(targets, rounded, labels=range(NUM_CLASSES))
    figure, axis = plt.subplots(figsize=(5, 4))
    axis.imshow(matrix, cmap="Blues")
    axis.set(
        title=f"{model_name} test confusion matrix",
        xlabel="Predicted severity",
        ylabel="True severity",
        xticks=range(NUM_CLASSES),
        yticks=range(NUM_CLASSES),
    )
    for row in range(NUM_CLASSES):
        for column in range(NUM_CLASSES):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center")
    figure.tight_layout()
    figure.savefig(results_dir / f"{model_name}_{size}_confusion.png", dpi=150)
    plt.close(figure)

    class_rows = []
    for level in range(NUM_CLASSES):
        mask = targets == level
        class_rows.append(
            {
                "severity": level,
                "test_samples": int(mask.sum()),
                "MAE": float(mean_absolute_error(targets[mask], predictions[mask])) if mask.any() else "",
            }
        )
    _write_rows(results_dir / f"{model_name}_{size}_class_metrics.csv", class_rows)


def _parse_args():
    parser = argparse.ArgumentParser(description="Train ordinal severity models on RetinaMNIST.")
    parser.add_argument("--model", choices=(*MODEL_NAMES, "all"), default="all")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--stage1-epochs", "--stage1_epochs", type=int, default=5)
    parser.add_argument("--size", type=int, choices=(128, 224), default=128)
    parser.add_argument("--batch-size", "--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3, help="Head learning rate during stage 1.")
    parser.add_argument("--finetune-lr", "--finetune_lr", type=float, default=1e-4)
    parser.add_argument("--data-root", "--data_root", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--scheduler-patience", type=int, default=2)
    parser.add_argument("--num-workers", "--num_workers", type=int, default=0)
    parser.add_argument("--results-dir", "--results_dir", type=Path, default=Path("results"))
    parser.add_argument("--checkpoint-dir", "--checkpoint_dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--no-balanced-sampling", action="store_true")
    parser.add_argument("--no-gradcam", action="store_true")
    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be at least 1.")
    if args.stage1_epochs < 0:
        parser.error("--stage1-epochs cannot be negative.")
    if args.batch_size < 1 or args.patience < 1 or args.scheduler_patience < 1:
        parser.error("Batch size and patience values must be positive.")
    if args.lr <= 0 or args.finetune_lr <= 0:
        parser.error("Learning rates must be positive.")
    if args.num_workers < 0:
        parser.error("--num-workers cannot be negative.")
    return args


def main() -> None:
    args = _parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "not available"
    print(f"Device: {device} | GPU: {gpu_name} | seed: {args.seed}")

    loaders, class_counts = get_data_loaders(
        size=args.size,
        batch_size=args.batch_size,
        data_root=args.data_root,
        seed=args.seed,
        balanced_sampling=not args.no_balanced_sampling,
        num_workers=args.num_workers,
    )
    print("Severity counts by split (levels 0-4):")
    for split, counts in class_counts.items():
        print(f"  {split}: {counts.tolist()}")

    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    run_metadata = {
        "dataset": "RetinaMNIST",
        "image_size": args.size,
        "seed": args.seed,
        "device": str(device),
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "class_counts": {split: counts.tolist() for split, counts in class_counts.items()},
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
    with (args.results_dir / f"run_metadata_{args.size}.json").open("w", encoding="utf-8") as file:
        json.dump(run_metadata, file, indent=2)
    selected_models = MODEL_NAMES if args.model == "all" else (args.model,)
    train_labels = np.asarray(loaders["train"].dataset.labels).reshape(-1).astype(int)
    test_targets = np.asarray(loaders["test"].dataset.labels).reshape(-1).astype(int)
    baseline_prediction = float(train_labels.mean())
    baseline_predictions = np.full(test_targets.shape, baseline_prediction, dtype=float)
    baseline_metrics = calculate_metrics(baseline_predictions, test_targets)
    comparison_rows = [{"Model": "mean_baseline", "Image size": args.size, **baseline_metrics}]
    trained_models = {}
    baseline_rows = [
        {
            "model": "mean_baseline",
            "true_score": int(target),
            "predicted_score": baseline_prediction,
            "predicted_class": int(np.floor(baseline_prediction + 0.5)),
            "absolute_error": float(abs(target - baseline_prediction)),
        }
        for target in test_targets
    ]
    _write_rows(args.results_dir / f"mean_baseline_{args.size}_predictions.csv", baseline_rows)

    for model_name in selected_models:
        model, history, checkpoint_path = train_model(
            model_name,
            loaders,
            device,
            args,
            args.checkpoint_dir,
        )
        metrics, predictions, targets = evaluate_model(model, loaders["test"], device)
        row = {"Model": model_name, "Image size": args.size, **metrics}
        comparison_rows.append(row)
        trained_models[model_name] = model
        _save_learning_curves(model_name, args.size, history, args.results_dir)
        _save_test_diagnostics(model_name, args.size, predictions, targets, args.results_dir)
        print(f"\n{model_name} test metrics: {metrics}")
        print(f"Best checkpoint: {checkpoint_path}")

        prediction_rows = [
            {
                "model": model_name,
                "true_score": int(target),
                "predicted_score": float(prediction),
                "predicted_class": int(np.floor(prediction + 0.5)),
                "absolute_error": float(abs(target - prediction)),
            }
            for target, prediction in zip(targets, predictions)
        ]
        _write_rows(args.results_dir / f"{model_name}_{args.size}_predictions.csv", prediction_rows)
        with (args.results_dir / f"{model_name}_{args.size}_history.json").open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(history, file, indent=2)

    comparison_path = args.results_dir / f"comparison_{args.size}.csv"
    _write_rows(comparison_path, comparison_rows)
    print("\nFinal test-set comparison:")
    print(f"{'Model':<20} {'MAE':>8} {'RMSE':>8} {'R2':>8} {'Accuracy':>10}")
    for row in comparison_rows:
        print(
            f"{row['Model']:<20} {row['MAE']:>8.4f} {row['RMSE']:>8.4f} "
            f"{row['R2']:>8.4f} {row['Accuracy']:>10.4f}"
        )
    print(f"Comparison saved to {comparison_path}")

    if "resnet18" in trained_models and not args.no_gradcam:
        cam_paths = create_gradcam_examples(
            trained_models["resnet18"],
            loaders["test"].dataset,
            device,
            output_dir=args.results_dir / "gradcam",
            seed=args.seed,
        )
        print(f"Grad-CAM examples saved to {args.results_dir / 'gradcam'} ({len(cam_paths)} images).")


if __name__ == "__main__":
    main()
