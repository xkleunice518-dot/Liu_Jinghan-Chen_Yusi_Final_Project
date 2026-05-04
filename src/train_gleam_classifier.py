import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import timm

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

MODALITY_TO_COL = {
    "slo": "slo_path",
    "thickness": "thickness_path",
    "vf": "vf_path",
}

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class GleamDataset(Dataset):
    def __init__(self, df, modalities, img_size):
        self.df = df.reset_index(drop=True)
        self.modalities = modalities
        self.tf = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        x = {}
        for m in self.modalities:
            img = Image.open(r[MODALITY_TO_COL[m]]).convert("RGB")
            x[m] = self.tf(img)
        y = int(r["label"])
        sid = str(r["sample_id"])
        return x, y, sid

class MultiModalNet(nn.Module):
    def __init__(self, modalities, backbone, num_classes):
        super().__init__()
        self.modalities = modalities
        self.encoders = nn.ModuleDict()
        dims = []

        for m in modalities:
            enc = timm.create_model(
                backbone,
                pretrained=False,
                num_classes=0,
                global_pool="avg",
            )
            self.encoders[m] = enc
            dims.append(enc.num_features)

        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(sum(dims), num_classes),
        )

    def forward(self, x):
        feats = [self.encoders[m](x[m]) for m in self.modalities]
        z = torch.cat(feats, dim=1)
        return self.head(z)

@torch.no_grad()
def evaluate(model, loader, device, num_classes):
    model.eval()
    ys, logits_all, ids = [], [], []

    for x, y, sid in loader:
        x = {k: v.to(device, non_blocking=True) for k, v in x.items()}
        y = y.to(device, non_blocking=True)
        logits = model(x)
        ys.append(y.cpu())
        logits_all.append(logits.cpu())
        ids.extend(sid)

    y_true = torch.cat(ys).numpy()
    logits = torch.cat(logits_all).numpy()
    probs = torch.softmax(torch.tensor(logits), dim=1).numpy()
    y_pred = probs.argmax(axis=1)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
    }

    try:
        metrics["macro_auroc_ovr"] = float(
            roc_auc_score(y_true, probs, multi_class="ovr", average="macro")
        )
    except Exception:
        metrics["macro_auroc_ovr"] = None

    return metrics, y_true, y_pred, probs, ids

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--modalities", nargs="+", required=True,
                    choices=["slo", "thickness", "vf"])
    ap.add_argument("--backbone", default="resnet18")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--num-classes", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.manifest)
    df = df[df["complete_3modal"] == 1].copy()

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    print("modalities:", args.modalities)
    print("train/val/test:", len(train_df), len(val_df), len(test_df))
    print("output:", out)

    train_loader = DataLoader(
        GleamDataset(train_df, args.modalities, args.img_size),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        GleamDataset(val_df, args.modalities, args.img_size),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        GleamDataset(test_df, args.modalities, args.img_size),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultiModalNet(args.modalities, args.backbone, args.num_classes).to(device)

    counts = np.bincount(train_df["label"].values, minlength=args.num_classes)
    weights = counts.sum() / np.maximum(counts, 1)
    weights = weights / weights.mean()
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device)
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    best = -1
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, n = 0.0, 0

        for x, y, _ in train_loader:
            x = {k: v.to(device, non_blocking=True) for k, v in x.items()}
            y = y.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            bs = y.size(0)
            total_loss += loss.item() * bs
            n += bs

        val_metrics, _, _, _, _ = evaluate(model, val_loader, device, args.num_classes)
        row = {"epoch": epoch, "train_loss": total_loss / max(n, 1)}
        row.update({f"val_{k}": v for k, v in val_metrics.items()})
        history.append(row)

        print(json.dumps(row))

        if val_metrics["macro_f1"] > best:
            best = val_metrics["macro_f1"]
            torch.save({"model": model.state_dict(), "args": vars(args)}, out / "best.pt")

    pd.DataFrame(history).to_csv(out / "history.csv", index=False)

    ckpt = torch.load(out / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model"])

    summary = {}
    for split, loader in [("val", val_loader), ("test", test_loader)]:
        metrics, y_true, y_pred, probs, ids = evaluate(model, loader, device, args.num_classes)
        summary[split] = metrics

        pred = pd.DataFrame({
            "sample_id": ids,
            "y_true": y_true,
            "y_pred": y_pred,
        })
        for c in range(args.num_classes):
            pred[f"p{c}"] = probs[:, c]
        pred.to_csv(out / f"{split}_predictions.csv", index=False)

        (out / f"{split}_classification_report.txt").write_text(
            classification_report(y_true, y_pred, digits=4)
        )
        pd.DataFrame(confusion_matrix(y_true, y_pred)).to_csv(
            out / f"{split}_confusion_matrix.csv", index=False
        )

    with open(out / "metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("FINAL")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
