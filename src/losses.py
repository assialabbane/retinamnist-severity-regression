import torch
import torch.nn.functional as F


def ordinal_targets(labels: torch.Tensor, num_classes: int = 5) -> torch.Tensor:
    labels = labels.reshape(-1)
    if torch.any(labels < 0) or torch.any(labels >= num_classes):
        raise ValueError(f"Labels must be between 0 and {num_classes - 1}.")
    if labels.is_floating_point() and torch.any(labels != labels.round()):
        raise ValueError("Ordinal labels must be integers.")
    thresholds = torch.arange(num_classes - 1, device=labels.device)
    return (labels.unsqueeze(1) > thresholds).to(dtype=torch.float32)


def ordinal_loss(logits: torch.Tensor, labels: torch.Tensor, num_classes: int = 5) -> torch.Tensor:
    targets = ordinal_targets(labels, num_classes=num_classes)
    if logits.shape != targets.shape:
        raise ValueError(f"Expected logits with shape {tuple(targets.shape)}, got {tuple(logits.shape)}.")
    return F.binary_cross_entropy_with_logits(logits, targets)


def expected_severity(logits: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(logits).sum(dim=-1).clamp(min=0, max=logits.shape[-1])


def rounded_severity(scores: torch.Tensor) -> torch.Tensor:
    return torch.floor(scores + 0.5).clamp(min=0, max=4).to(dtype=torch.long)
