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
    def __init__(self, df, modalities, img_size, train=False):
        self.df = df.reset_index(drop=True)
        self.modalities = modalities

        if train:
            self.tf = T.Compose([
                T.Resize((img_size, img_size)),
                T.RandomHorizontalFlip(),
                T.RandomRotation(8),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
            ])
        else:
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
    def __init__(self, modalities, backbone, num_classes, dropout):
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
            nn.Dropout(dropout),
            nn.Linear(sum(dims), num_classes),
        )

    def forward(self, x):
        feats = [self.encoders[m](x[m]) for m in self.modalities]
        z = torch.cat(feats, dim=1)
        return self.head(z)

def clean_encoder_state(state):
    if isinstance(state, dict) and "model" in state:
        state = state["model"]

    cleaned = {}
    for k, v in state.items():
        kk = k
        for prefix in ["module.", "model.", "encoder."]:
            if kk.startswith(prefix):
                kk = kk[len(prefix):]

        if kk.startswith("fc.") or kk.startswith("head.") or kk.startswith("classifier."):
            continue

        cleaned[kk] = v

    return cleaned

def load_slo_encoder(model, path):
    path = Path(path)
    state = torch.load(path, map_location="cpu")
    state = clean_encoder_state(state)

    missing, unexpected = model.encoders["slo"].load_state_dict(state, strict=False)

    print(f"Loaded SLO encoder from: {path}")
    print(f"Loaded keys: {len(state)}")
    print(f"Missing keys: {len(missing)}")
    print(f"Unexpected keys: {len(unexpected)}")
    print("First missing keys:", missing[:10])
    print("First unexpected keys:", unexpected[:10])

@torch.no_grad()
def evaluate(model, loader, device, num_classes):
    model.eval()
    all_y, all_logits, all_ids = [], [], []

    for x, y, sid in loader:
        x = {k: v.to(device, non_blocking=True) for k, v in x.items()}
        y = y.to(device, non_blocking=True)

        logits = model(x)

        all_y.append(y.cpu())
        all_logits.append(logits.cpu())
        all_ids.extend(sid)

    y_true = torch.cat(all_y).numpy()
    logits = torch.cat(all_logits).numpy()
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

    pred_df = pd.DataFrame({
        "sample_id": all_ids,
        "y_true": y_true,
        "y_pred": y_pred,
    })
    for c in range(num_classes):
        pred_df[f"p{c}"] = probs[:, c]

    return metrics, pred_df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--modalities", nargs="+", required=True,
                    choices=["slo", "thickness", "vf"])
    ap.add_argument("--backbone", default="resnet50")
    ap.add_argument("--img-size", type=int, default=384)
    ap.add_argument("--num-classes", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--init-slo-encoder", default="")
    args = ap.parse_args()

    set_seed(args.seed)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.manifest, dtype={"sample_id": str})
    df = df[df["complete_3modal"] == 1].copy()

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    print("modalities:", args.modalities)
    print("backbone:", args.backbone)
    print("img_size:", args.img_size)
    print("train/val/test:", len(train_df), len(val_df), len(test_df))
    print("output:", out)

    train_loader = DataLoader(
        GleamDataset(train_df, args.modalities, args.img_size, train=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        GleamDataset(val_df, args.modalities, args.img_size, train=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        GleamDataset(test_df, args.modalities, args.img_size, train=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MultiModalNet(
        modalities=args.modalities,
        backbone=args.backbone,
        num_classes=args.num_classes,
        dropout=args.dropout,
    )

    if args.init_slo_encoder:
        if "slo" not in args.modalities:
            raise ValueError("--init-slo-encoder was supplied but modalities do not include slo.")
        load_slo_encoder(model, args.init_slo_encoder)

    model = model.to(device)

    counts = np.bincount(train_df["label"].values.astype(int), minlength=args.num_classes)
    weights = counts.sum() / np.maximum(counts, 1)
    weights = weights / weights.mean()
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device)
    )

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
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

        val_metrics, _ = evaluate(model, val_loader, device, args.num_classes)
        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(n, 1),
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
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
        metrics, pred_df = evaluate(model, loader, device, args.num_classes)
        summary[split] = metrics
        pred_df.to_csv(out / f"{split}_predictions.csv", index=False)

        (out / f"{split}_classification_report.txt").write_text(
            classification_report(
                pred_df["y_true"],
                pred_df["y_pred"],
                digits=4,
                zero_division=0,
            )
        )
        pd.DataFrame(
            confusion_matrix(pred_df["y_true"], pred_df["y_pred"])
        ).to_csv(out / f"{split}_confusion_matrix.csv", index=False)

    with open(out / "metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("FINAL")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
