"""
Regression ordinale d'images medicales avec PyTorch (RetinaMNIST).

Objectif : predire un score de severite (0 a 4) a partir d'une image de fond d'oeil,
en le traitant comme un probleme de REGRESSION (comme predire une valeur continue
a partir d'une image) et comparer :
  - un petit CNN construit "a la main"
  - un ResNet18 pre-entraine (transfer learning)

Usage :
    pip install -r requirements.txt
    python train.py --model cnn --epochs 20
    python train.py --model resnet18 --epochs 20
"""
import argparse
import os
import random

import matplotlib.pyplot as plt
import medmnist
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from medmnist import INFO
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader
from torchvision import models


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_loaders(size, batch_size, root=None):
    info = INFO["retinamnist"]
    data_class = getattr(medmnist, info["python_class"])
    root = root or os.path.join(os.path.expanduser("~"), ".medmnist")
    fname = "retinamnist.npz" if size == 28 else f"retinamnist_{size}.npz"
    # Si le fichier .npz est deja present (ex. telecharge depuis Kaggle), on ne telecharge rien.
    need_download = not os.path.isfile(os.path.join(root, fname))
    print(f"Fichier de donnees : {os.path.join(root, fname)} (telechargement : {need_download})")
    norm = T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    tf_train = T.Compose([T.RandomHorizontalFlip(), T.RandomRotation(10), T.ToTensor(), norm])
    tf_eval = T.Compose([T.ToTensor(), norm])
    loaders = {}
    for split in ["train", "val", "test"]:
        ds = data_class(
            split=split,
            transform=tf_train if split == "train" else tf_eval,
            download=need_download,
            size=size,
            root=root,
        )
        loaders[split] = DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"))
    return loaders


class SmallCNN(nn.Module):
    """Petit CNN de reference : 3 blocs convolutifs + tete de regression."""

    def __init__(self):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), nn.AdaptiveAvgPool2d(1))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, x):
        return self.head(self.features(x)).view(-1)


class ResNetRegressor(nn.Module):
    """ResNet18 pre-entraine, derniere couche remplacee par une sortie de regression."""

    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.net = models.resnet18(weights=weights)
        self.net.fc = nn.Linear(self.net.fc.in_features, 1)

    def forward(self, x):
        return self.net(x).view(-1)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, targets = [], []
    for x, y in loader:
        out = model(x.to(device)).cpu().numpy()
        preds.append(out)
        targets.append(y.view(-1).numpy())
    return np.concatenate(preds), np.concatenate(targets).astype(float)


def metrics(preds, targets):
    preds = np.clip(preds, 0, 4)
    return {
        "MAE": mean_absolute_error(targets, preds),
        "RMSE": float(np.sqrt(mean_squared_error(targets, preds))),
        "R2": r2_score(targets, preds),
        "Accuracy (arrondie)": float(np.mean(np.round(preds) == targets)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["cnn", "resnet18"], default="cnn")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--size", type=int, default=64, help="28, 64, 128 ou 224 (MedMNIST+)")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data_root", default=None, help="Dossier contenant retinamnist*.npz (defaut : ~/.medmnist)")
    parser.add_argument("--seed", type=int, default=42, help="Graine aleatoire (defaut : 42)")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device} | seed : {args.seed}")
    loaders = get_loaders(args.size, args.batch_size, args.data_root)

    model = (SmallCNN() if args.model == "cnn" else ResNetRegressor()).to(device)
    criterion = nn.SmoothL1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    os.makedirs("results", exist_ok=True)
    best_val, history = float("inf"), {"train": [], "val_mae": []}
    ckpt = f"results/{args.model}_best.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.view(-1).float().to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
        train_loss = running / len(loaders["train"].dataset)

        val_preds, val_targets = predict(model, loaders["val"], device)
        val_mae = metrics(val_preds, val_targets)["MAE"]
        history["train"].append(train_loss)
        history["val_mae"].append(val_mae)
        print(f"Epoch {epoch:02d}/{args.epochs} | train loss {train_loss:.4f} | val MAE {val_mae:.4f}")

        if val_mae < best_val:
            best_val = val_mae
            torch.save(model.state_dict(), ckpt)

    # Evaluation finale sur le jeu de test avec le meilleur modele (selon la validation)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    test_preds, test_targets = predict(model, loaders["test"], device)
    res = metrics(test_preds, test_targets)
    print("\n=== Resultats sur le jeu de test ===")
    for k, v in res.items():
        print(f"{k}: {v:.4f}")

    # Courbes d'apprentissage
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(history["train"], label="train loss")
    ax[0].plot(history["val_mae"], label="val MAE")
    ax[0].set_xlabel("Epoch")
    ax[0].legend()
    ax[0].set_title("Courbes d'apprentissage")

    groups = [np.clip(test_preds, 0, 4)[test_targets == k] for k in range(5)]
    ax[1].boxplot(groups)
    ax[1].set_xticklabels([str(k) for k in range(5)])
    ax[1].set_xlabel("Score reel")
    ax[1].set_ylabel("Score predit")
    ax[1].set_title("Predictions par classe reelle")
    plt.tight_layout()
    plt.savefig(f"results/{args.model}_results.png", dpi=150)
    print(f"Figure enregistree dans results/{args.model}_results.png")


if __name__ == "__main__":
    main()
