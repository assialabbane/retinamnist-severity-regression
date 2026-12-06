import argparse
from pathlib import Path

import torch
from PIL import Image

from src.dataset import build_transforms
from src.losses import expected_severity
from src.models import build_model


def _parse_args():
    parser = argparse.ArgumentParser(description="Predict RetinaMNIST severity from one retinal image.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--model", choices=("cnn", "resnet18", "efficientnet_b0"), default="resnet18")
    parser.add_argument("--size", type=int, choices=(128, 224), default=128)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"Image file does not exist: {args.image}")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available.")
    if args.checkpoint is None:
        args.checkpoint = Path("checkpoints") / f"{args.model}_{args.size}_best.pt"
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    return args


def main() -> None:
    args = _parse_args()
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if checkpoint.get("model_name") != args.model:
        raise ValueError(
            f"Checkpoint contains model {checkpoint.get('model_name')!r}, but --model={args.model!r}."
        )
    if checkpoint.get("image_size") != args.size:
        raise ValueError(
            f"Checkpoint expects image size {checkpoint.get('image_size')}, but --size={args.size}."
        )

    model = build_model(args.model, pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    image = Image.open(args.image).convert("RGB")
    model_input = build_transforms(train=False)(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        score = float(expected_severity(model(model_input)).item())
    rounded_class = int(torch.floor(torch.tensor(score) + 0.5).clamp(0, 4).item())

    print(f"Predicted severity score: {score:.3f}")
    print(f"Rounded severity class: {rounded_class}")


if __name__ == "__main__":
    main()
