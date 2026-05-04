import argparse, json, random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import timm

from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class AirogsDataset(Dataset):
    def __init__(self, df, img_size, train=False):
        self.df = df.reset_index(drop=True)
        if train:
            self.tf = T.Compose([
                T.Resize((img_size, img_size)),
                T.RandomHorizontalFlip(),
                T.RandomRotation(10),
                T.ToTensor(),
                T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
            ])
        else:
            self.tf = T.Compose([
                T.Resize((img_size, img_size)),
                T.ToTensor(),
                T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
            ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        img = Image.open(r["image_path"]).convert("RGB")
        x = self.tf(img)
        y = int(r["y_binary"])
        return x, y, str(r["image_id"])

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ys, ps, preds, ids = [], [], [], []
    for x, y, sid in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        prob = torch.softmax(logits, dim=1)[:,1]
        pred = logits.argmax(dim=1)
        ys.append(y.cpu())
        ps.append(prob.cpu())
        preds.append(pred.cpu())
        ids.extend(sid)
    y_true = torch.cat(ys).numpy()
    y_prob = torch.cat(ps).numpy()
    y_pred = torch.cat(preds).numpy()
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }
    try:
        out["auroc"] = float(roc_auc_score(y_true, y_prob))
    except Exception:
        out["auroc"] = None
    pred_df = pd.DataFrame({"image_id": ids, "y_true": y_true, "y_pred": y_pred, "p1": y_prob})
    return out, pred_df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--backbone", default="resnet50")
    ap.add_argument("--img-size", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--amp", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.manifest)
    train_df = df[df["split"]=="train"].copy()
    val_df = df[df["split"]=="val"].copy()
    test_df = df[df["split"]=="test"].copy()

    print("train/val/test:", len(train_df), len(val_df), len(test_df))
    print("label counts train:", train_df["y_binary"].value_counts().to_dict())

    train_loader = DataLoader(AirogsDataset(train_df, args.img_size, train=True),
                              batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(AirogsDataset(val_df, args.img_size, train=False),
                            batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=True)
    test_loader = DataLoader(AirogsDataset(test_df, args.img_size, train=False),
                             batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(args.backbone, pretrained=False, num_classes=2).to(device)

    counts = np.bincount(train_df["y_binary"].values.astype(int), minlength=2)
    weights = counts.sum() / np.maximum(counts, 1)
    weights = weights / weights.mean()
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type=="cuda")

    best = -1
    history = []

    for epoch in range(1, args.epochs+1):
        model.train()
        total, n = 0.0, 0
        for x, y, _ in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=args.amp and device.type=="cuda"):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * y.size(0)
            n += y.size(0)

        val_m, _ = evaluate(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": total/max(n,1), **{f"val_{k}":v for k,v in val_m.items()}}
        history.append(row)
        print(json.dumps(row))

        score = val_m["auroc"] if val_m["auroc"] is not None else val_m["macro_f1"]
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "args": vars(args), "val_score": best}, out/"best.pt")

    pd.DataFrame(history).to_csv(out/"history.csv", index=False)

    ckpt = torch.load(out/"best.pt", map_location=device)
    model.load_state_dict(ckpt["model"])

    summary = {}
    for split, loader in [("val", val_loader), ("test", test_loader)]:
        m, pred = evaluate(model, loader, device)
        summary[split] = m
        pred.to_csv(out/f"{split}_predictions.csv", index=False)

    with open(out/"metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Save encoder weights without classifier for transfer.
    encoder_state = {k:v for k,v in model.state_dict().items() if not k.startswith("fc.") and not k.startswith("head.")}
    torch.save(encoder_state, out/"encoder_state.pt")

    print("FINAL")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
