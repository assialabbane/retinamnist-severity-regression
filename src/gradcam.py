from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.dataset import build_transforms
from src.losses import expected_severity
from src.models import OrdinalImageModel


class GradCAM:
    def __init__(self, model: OrdinalImageModel, target_layer: torch.nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        self.handle = target_layer.register_forward_hook(self._capture_activations)

    def _capture_activations(self, _module, _inputs, output):
        self.activations = output
        output.register_hook(self._capture_gradients)

    def _capture_gradients(self, gradients):
        self.gradients = gradients

    def __call__(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.model.zero_grad(set_to_none=True)
        images = images.detach().requires_grad_(True)
        logits = self.model(images)
        scores = expected_severity(logits)
        scores.sum().backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        heatmaps = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        heatmaps = F.interpolate(heatmaps, size=images.shape[-2:], mode="bilinear", align_corners=False)
        heatmaps = heatmaps.squeeze(1)
        heatmaps = heatmaps / (heatmaps.amax(dim=(1, 2), keepdim=True) + 1e-8)
        return scores.detach(), heatmaps.detach()

    def close(self) -> None:
        self.handle.remove()


def create_gradcam_examples(
    model: OrdinalImageModel,
    test_dataset,
    device: torch.device,
    output_dir: str | Path = "results/gradcam",
    max_examples: int = 5,
    seed: int = 42,
) -> list[Path]:
    if model.name != "resnet18":
        raise ValueError("Grad-CAM examples are supported for ResNet18 only.")

    labels = np.asarray(test_dataset.labels).reshape(-1).astype(int)
    rng = np.random.default_rng(seed)
    selected = []
    for level in range(5):
        candidates = np.flatnonzero(labels == level)
        if candidates.size:
            selected.append(int(rng.choice(candidates)))
        if len(selected) == max_examples:
            break
    if not selected:
        raise ValueError("The test dataset contains no examples for Grad-CAM.")

    transform = build_transforms(train=False)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    model.to(device).eval()
    gradcam = GradCAM(model, model.target_layer())
    written = []
    try:
        for index in selected:
            image = Image.fromarray(np.asarray(test_dataset.imgs[index]).astype(np.uint8)).convert("RGB")
            model_input = transform(image).unsqueeze(0).to(device)
            scores, heatmaps = gradcam(model_input)
            score = float(scores.item())
            heatmap = heatmaps[0].cpu().numpy()
            original = np.asarray(image).astype(np.float32) / 255.0

            figure, axes = plt.subplots(1, 2, figsize=(8, 4))
            axes[0].imshow(original)
            axes[0].set_title(f"Original (true level {labels[index]})")
            axes[1].imshow(original)
            axes[1].imshow(heatmap, cmap="jet", alpha=0.4, vmin=0, vmax=1)
            axes[1].set_title(f"Grad-CAM (predicted {score:.2f})")
            for axis in axes:
                axis.axis("off")
            figure.tight_layout()
            output_path = destination / f"retina_level_{labels[index]}_index_{index}.png"
            figure.savefig(output_path, dpi=160, bbox_inches="tight")
            plt.close(figure)
            written.append(output_path)
    finally:
        gradcam.close()

    return written
