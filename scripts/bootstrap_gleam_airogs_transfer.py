from pathlib import Path
import os
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)

DATA = Path(os.environ.get("DATA", "/home/sskw/data/glaucoma"))
PROJECT = Path(os.environ.get("PROJECT", "/home/sskw/glaucoma_project"))

pairs = [
    (
        "SLO ResNet50 AIROGS - SLO ResNet50 random",
        "gleam_slo_resnet50_384_airogs",
        "gleam_slo_resnet50_384_random",
    ),
    (
        "SLO+VF ResNet50 AIROGS - SLO+VF ResNet50 random",
        "gleam_slo_vf_resnet50_384_airogs",
        "gleam_slo_vf_resnet50_384",
    ),
    (
        "Full ResNet50 AIROGS - Full ResNet50 random",
        "gleam_full_resnet50_384_airogs",
        "gleam_full_resnet50_384",
    ),
]

pcols = ["p0", "p1", "p2", "p3"]

def load(run):
    p = DATA / "outputs" / run / "test_predictions.csv"
    if not p.exists():
        raise FileNotFoundError(p)
    df = pd.read_csv(p)
    df["sample_id"] = df["sample_id"].astype(str)
    return df[["sample_id", "y_true", "y_pred"] + pcols].copy()

def metric_value(metric, y, pred, probs):
    if metric == "accuracy":
        return accuracy_score(y, pred)
    if metric == "balanced_accuracy":
        return balanced_accuracy_score(y, pred)
    if metric == "macro_f1":
        return f1_score(y, pred, average="macro")
    if metric == "macro_auroc_ovr":
        return roc_auc_score(y, probs, multi_class="ovr", average="macro")
    raise ValueError(metric)

rng = np.random.default_rng(42)
B = 2000
rows = []

for comp, run_a, run_b in pairs:
    a = load(run_a)
    b = load(run_b)

    merged = a.merge(
        b,
        on=["sample_id", "y_true"],
        suffixes=("_a", "_b"),
        how="inner",
    )

    y = merged["y_true"].values
    pred_a = merged["y_pred_a"].values
    pred_b = merged["y_pred_b"].values

    probs_a = merged[[f"{c}_a" for c in pcols]].values
    probs_b = merged[[f"{c}_b" for c in pcols]].values

    n = len(merged)

    for metric in ["accuracy", "balanced_accuracy", "macro_f1", "macro_auroc_ovr"]:
        obs = metric_value(metric, y, pred_a, probs_a) - metric_value(metric, y, pred_b, probs_b)

        boots = []
        for _ in range(B):
            idx = rng.integers(0, n, size=n)
            try:
                d = metric_value(metric, y[idx], pred_a[idx], probs_a[idx]) - metric_value(metric, y[idx], pred_b[idx], probs_b[idx])
                boots.append(d)
            except Exception:
                continue

        boots = np.array(boots)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        pval = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
        pval = min(float(pval), 1.0)

        rows.append({
            "comparison": comp,
            "metric": metric,
            "observed_diff": float(obs),
            "ci_low": float(lo),
            "ci_high": float(hi),
            "bootstrap_p_approx": pval,
            "n_boot": int(len(boots)),
        })

out = pd.DataFrame(rows)

out_dir = PROJECT / "reports"
out_dir.mkdir(parents=True, exist_ok=True)

out_csv = out_dir / "gleam_airogs_transfer_bootstrap.csv"
out_txt = out_dir / "gleam_airogs_transfer_bootstrap.txt"

out.to_csv(out_csv, index=False)
out_txt.write_text(out.to_string(index=False))

print(out.to_string(index=False))
print()
print("Saved:", out_csv)
print("Saved:", out_txt)
