import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.losses import expected_severity


@torch.inference_mode()
def predict(model: torch.nn.Module, loader, device: torch.device):
    model.eval()
    predictions = []
    targets = []
    for images, labels in loader:
        logits = model(images.to(device, non_blocking=True))
        predictions.append(expected_severity(logits).cpu())
        targets.append(labels.reshape(-1).cpu())
    return torch.cat(predictions).numpy(), torch.cat(targets).numpy().astype(int)


def calculate_metrics(predictions: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    predictions = np.clip(np.asarray(predictions, dtype=float), 0, 4)
    targets = np.asarray(targets, dtype=int)
    rounded = np.floor(predictions + 0.5).astype(int)
    return {
        "MAE": float(mean_absolute_error(targets, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(targets, predictions))),
        "R2": float(r2_score(targets, predictions)),
        "Accuracy": float(np.mean(rounded == targets)),
    }


def evaluate_model(model: torch.nn.Module, loader, device: torch.device):
    predictions, targets = predict(model, loader, device)
    return calculate_metrics(predictions, targets), predictions, targets
