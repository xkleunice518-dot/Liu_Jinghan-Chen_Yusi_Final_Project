import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

import timm
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def load_rnflt(path):
    z = np.load(path, allow_pickle=True)
    if "rnflt" in z.files:
        arr = np.asarray(z["rnflt"]).astype("float32")
    else:
        # fallback: first 2D array
        arr = None
        for k in z.files:
            a = np.asarray(z[k])
            if a.ndim == 2:
                arr = a.astype("float32")
                break
        if arr is None:
            raise ValueError(f"No 2D RNFLT-like array found in {path}; keys={z.files}")

    arr = np.nan_to_num(arr, nan=0.0)
    # robust per-sample normalization
    lo, hi = np.percentile(arr, [1, 99])
    arr = np.clip(arr, lo, hi)
    mean = arr.mean()
    std = arr.std() + 1e-6
    arr = (arr - mean) / std
    return arr

class HarvardRNFLTDataset(Dataset):
    def __init__(self, df, task, img_size):
        self.df = df.reset_index(drop=True)
        self.task = task
        self.img_size = img_size

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        arr = load_rnflt(r["rnflt_path"])
        x = torch.tensor(arr, dtype=torch.float32).unsqueeze(0)

        if x.shape[-1] != self.img_size or x.shape[-2] != self.img_size:
            x = torch.nn.functional.interpolate(
                x.unsqueeze(0),
                size=(self.img_size, self.img_size),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)

        if self.task == "glaucoma":
            y = torch.tensor(int(r["glaucoma"]), dtype=torch.long)
        elif self.task == "md":
            y = torch.tensor(float(r["md"]), dtype=torch.float32)
        elif self.task == "progression_any":
            y = torch.tensor(int(r["progression_any"]), dtype=torch.long)
        else:
            raise ValueError(self.task)

        return x, y, str(r["sample_id"])

class RNFLTModel(nn.Module):
    def __init__(self, backbone, task):
        super().__init__()
        self.task = task
        self.encoder = timm.create_model(
            backbone,
            pretrained=False,
            in_chans=1,
            num_classes=0,
            global_pool="avg",
        )
        dim = self.encoder.num_features
        if task in ["glaucoma", "progression_any"]:
            self.head = nn.Linear(dim, 2)
        else:
            self.head = nn.Linear(dim, 1)

    def forward(self, x):
        z = self.encoder(x)
        out = self.head(z)
        if self.task == "md":
            out = out.squeeze(1)
        return out

@torch.no_grad()
def evaluate(model, loader, device, task):
    model.eval()
    ys, preds, probs, ids = [], [], [], []

    for x, y, sid in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        out = model(x)

        ys.append(y.detach().cpu())
        ids.extend(sid)

        if task in ["glaucoma", "progression_any"]:
            p = torch.softmax(out, dim=1)[:, 1]
            pred = out.argmax(dim=1)
            preds.append(pred.detach().cpu())
            probs.append(p.detach().cpu())
        else:
            preds.append(out.detach().cpu())

    y_true = torch.cat(ys).numpy()
    y_pred = torch.cat(preds).numpy()

    if task in ["glaucoma", "progression_any"]:
        y_prob = torch.cat(probs).numpy()
        metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        }
        try:
            metrics["auroc"] = float(roc_auc_score(y_true, y_prob))
        except Exception:
            metrics["auroc"] = None
        pred_df = pd.DataFrame({
            "sample_id": ids,
            "y_true": y_true,
            "y_pred": y_pred,
            "p1": y_prob,
        })
    else:
        rmse = mean_squared_error(y_true, y_pred) ** 0.5
        metrics = {
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "rmse": float(rmse),
            "r2": float(r2_score(y_true, y_pred)),
        }
        pred_df = pd.DataFrame({
            "sample_id": ids,
            "y_true_md": y_true,
            "y_pred_md": y_pred,
        })

    return metrics, pred_df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--task", choices=["glaucoma", "md", "progression_any"], required=True)
    ap.add_argument("--backbone", default="resnet18")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--amp", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.manifest)

    if args.task == "glaucoma":
        df = df[df["glaucoma"].notna()].copy()
    elif args.task == "md":
        df = df[df["md"].notna()].copy()
    elif args.task == "progression_any":
        df = df[df["progression_any"].notna()].copy()

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    print("task:", args.task)
    print("train/val/test:", len(train_df), len(val_df), len(test_df))
    print("output:", out_dir)

    train_loader = DataLoader(
        HarvardRNFLTDataset(train_df, args.task, args.img_size),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        HarvardRNFLTDataset(val_df, args.task, args.img_size),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        HarvardRNFLTDataset(test_df, args.task, args.img_size),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RNFLTModel(args.backbone, args.task).to(device)

    if args.task in ["glaucoma", "progression_any"]:
        counts = np.bincount(train_df[args.task].astype(int).values, minlength=2)
        weights = counts.sum() / np.maximum(counts, 1)
        weights = weights / weights.mean()
        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(weights, dtype=torch.float32, device=device)
        )
        score_key = "auroc"
    else:
        criterion = nn.MSELoss()
        score_key = "r2"

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    best_score = -1e9
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, n = 0.0, 0

        for x, y, _ in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
                out = model(x)
                loss = criterion(out, y)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            bs = x.size(0)
            total_loss += loss.item() * bs
            n += bs

        val_metrics, _ = evaluate(model, val_loader, device, args.task)
        row = {"epoch": epoch, "train_loss": total_loss / max(n, 1)}
        row.update({f"val_{k}": v for k, v in val_metrics.items()})
        history.append(row)
        print(json.dumps(row))

        score = val_metrics.get(score_key)
        if score is None:
            score = -val_metrics.get("mae", 1e9)

        if score > best_score:
            best_score = score
            torch.save({"model": model.state_dict(), "args": vars(args)}, out_dir / "best.pt")

    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

    ckpt = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model"])

    summary = {}
    for split, loader in [("val", val_loader), ("test", test_loader)]:
        m, pred_df = evaluate(model, loader, device, args.task)
        summary[split] = m
        pred_df.to_csv(out_dir / f"{split}_predictions.csv", index=False)

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("FINAL")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
