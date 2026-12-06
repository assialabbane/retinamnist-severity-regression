from pathlib import Path

import medmnist
import numpy as np
import torch
import torchvision.transforms as transforms
from medmnist import INFO
from torch.utils.data import DataLoader, WeightedRandomSampler


NUM_CLASSES = 5
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(train: bool):
    operations = []
    if train:
        operations.extend(
            [
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(10),
                transforms.RandomAffine(degrees=0, translate=(0.03, 0.03), scale=(0.95, 1.05)),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02),
            ]
        )
    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return transforms.Compose(operations)


def get_data_loaders(
    size: int = 128,
    batch_size: int = 32,
    data_root: str | Path | None = None,
    seed: int = 42,
    balanced_sampling: bool = True,
    num_workers: int = 0,
):
    if size not in (128, 224):
        raise ValueError("RetinaMNIST image size must be 128 or 224.")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")

    root = Path(data_root) if data_root else Path.home() / ".medmnist"
    root.mkdir(parents=True, exist_ok=True)
    filename = f"retinamnist_{size}.npz"
    need_download = not (root / filename).is_file()
    dataset_info = INFO["retinamnist"]
    dataset_class = getattr(medmnist, dataset_info["python_class"])

    datasets = {
        split: dataset_class(
            split=split,
            transform=build_transforms(train=(split == "train")),
            download=need_download,
            size=size,
            root=str(root),
        )
        for split in ("train", "val", "test")
    }

    train_labels = np.asarray(datasets["train"].labels).reshape(-1).astype(int)
    class_counts = {
        split: np.bincount(np.asarray(dataset.labels).reshape(-1).astype(int), minlength=NUM_CLASSES)
        for split, dataset in datasets.items()
    }

    sampler = None
    if balanced_sampling:
        train_counts = class_counts["train"]
        if np.any(train_counts == 0):
            raise ValueError(f"Training split is missing a severity class: {train_counts.tolist()}")
        sample_weights = torch.as_tensor(1.0 / train_counts[train_labels], dtype=torch.double)
        sampler = WeightedRandomSampler(
            sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
            generator=torch.Generator().manual_seed(seed),
        )

    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            sampler=sampler,
            shuffle=sampler is None,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
    }
    return loaders, class_counts
