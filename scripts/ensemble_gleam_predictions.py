from pathlib import Path
import json
import os
import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

DATA = Path(os.environ.get("DATA", "/home/sskw/data/glaucoma"))
PROJECT = Path(os.environ.get("PROJECT", "/home/sskw/glaucoma_project"))

single_runs = {
    "slo": "gleam_slo_resnet18",
    "thickness": "gleam_thickness_resnet18",
    "vf": "gleam_vf_resnet18",
}

ensembles = {
    "ensemble_slo_thickness": ["slo", "thickness"],
    "ensemble_slo_vf": ["slo", "vf"],
    "ensemble_thickness_vf": ["thickness", "vf"],
    "ensemble_full": ["slo", "thickness", "vf"],
}

pcols = ["p0", "p1", "p2", "p3"]

def load_pred(run, split):
    p = DATA / "outputs" / run / f"{split}_predictions.csv"
    df = pd.read_csv(p)
    df["sample_id"] = df["sample_id"].astype(str)
    return df[["sample_id", "y_true"] + pcols].copy()

def metrics(y_true, probs):
    pred = probs.argmax(axis=1)
    out = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, pred, average="weighted")),
    }
    try:
        out["macro_auroc_ovr"] = float(
            roc_auc_score(y_true, probs, multi_class="ovr", average="macro")
        )
    except Exception:
        out["macro_auroc_ovr"] = None
    return out, pred

summary = []

out_root = DATA / "outputs" / "ensembles"
out_root.mkdir(parents=True, exist_ok=True)

for ens_name, mods in ensembles.items():
    ens_dir = out_root / ens_name
    ens_dir.mkdir(parents=True, exist_ok=True)

    ens_metrics = {}

    for split in ["val", "test"]:
        dfs = [load_pred(single_runs[m], split) for m in mods]

        base = dfs[0][["sample_id", "y_true"]].copy()
        probs = np.zeros((len(base), 4), dtype=np.float64)

        for df in dfs:
            merged = base.merge(df, on=["sample_id", "y_true"], how="left")
            probs += merged[pcols].values

        probs /= len(dfs)
        y_true = base["y_true"].values
        m, pred = metrics(y_true, probs)

        ens_metrics[split] = m

        pred_df = base.copy()
        pred_df["y_pred"] = pred
        for i, c in enumerate(pcols):
            pred_df[c] = probs[:, i]

        pred_df.to_csv(ens_dir / f"{split}_predictions.csv", index=False)
        (ens_dir / f"{split}_classification_report.txt").write_text(
            classification_report(y_true, pred, digits=4, zero_division=0)
        )
        pd.DataFrame(confusion_matrix(y_true, pred)).to_csv(
            ens_dir / f"{split}_confusion_matrix.csv", index=False
        )

    with open(ens_dir / "metrics.json", "w") as f:
        json.dump(ens_metrics, f, indent=2)

    row = {
        "ensemble": ens_name,
        "modalities": "+".join(mods),
    }
    for split, vals in ens_metrics.items():
        for k, v in vals.items():
            row[f"{split}_{k}"] = v
    summary.append(row)

df = pd.DataFrame(summary)
df.to_csv(PROJECT / "reports" / "gleam_ensemble_summary.csv", index=False)

print(df.to_string(index=False))
print()
print("Saved:", PROJECT / "reports" / "gleam_ensemble_summary.csv")
