from pathlib import Path
import os
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score

DATA = Path(os.environ.get("DATA", "/home/sskw/data/glaucoma"))
PROJECT = Path(os.environ.get("PROJECT", "/home/sskw/glaucoma_project"))

runs = {
    "SLO": "gleam_slo_resnet18",
    "Thickness": "gleam_thickness_resnet18",
    "VF": "gleam_vf_resnet18",
    "SLO+Thickness": "gleam_slo_thickness_resnet18",
    "SLO+VF": "gleam_slo_vf_resnet18",
    "Thickness+VF": "gleam_thickness_vf_resnet18",
    "Full": "gleam_full_resnet18",
}

comparisons = [
    ("SLO+VF", "VF"),
    ("Thickness+VF", "VF"),
    ("Full", "SLO+VF"),
    ("Full", "Thickness+VF"),
    ("Full", "SLO+Thickness"),
]

def load_pred(name):
    run = runs[name]
    p = DATA / "outputs" / run / "test_predictions.csv"
    df = pd.read_csv(p)
    df["sample_id"] = df["sample_id"].astype(str)
    return df[["sample_id", "y_true", "y_pred"]].rename(columns={"y_pred": f"pred_{name}"})

dfs = []
base = None

for name in runs:
    d = load_pred(name)
    if base is None:
        base = d[["sample_id", "y_true"]].copy()
    base = base.merge(d[["sample_id", f"pred_{name}"]], on="sample_id", how="left")

df = base.copy()
y = df["y_true"].values
n = len(df)

rng = np.random.default_rng(42)
B = 2000

rows = []

def metric_value(metric, y_true, y_pred):
    if metric == "macro_f1":
        return f1_score(y_true, y_pred, average="macro")
    if metric == "balanced_accuracy":
        return balanced_accuracy_score(y_true, y_pred)
    if metric == "accuracy":
        return accuracy_score(y_true, y_pred)
    raise ValueError(metric)

for a, b in comparisons:
    pred_a = df[f"pred_{a}"].values
    pred_b = df[f"pred_{b}"].values

    for metric in ["macro_f1", "balanced_accuracy", "accuracy"]:
        observed = metric_value(metric, y, pred_a) - metric_value(metric, y, pred_b)

        boots = []
        for _ in range(B):
            idx = rng.integers(0, n, size=n)
            boots.append(
                metric_value(metric, y[idx], pred_a[idx])
                - metric_value(metric, y[idx], pred_b[idx])
            )

        boots = np.array(boots)
        lo, hi = np.percentile(boots, [2.5, 97.5])

        # two-sided bootstrap p-value around zero
        p_value = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
        p_value = min(float(p_value), 1.0)

        rows.append({
            "comparison": f"{a} - {b}",
            "metric": metric,
            "observed_diff": float(observed),
            "ci_low": float(lo),
            "ci_high": float(hi),
            "bootstrap_p_approx": p_value,
        })

out = pd.DataFrame(rows)

out_dir = PROJECT / "reports"
out_dir.mkdir(parents=True, exist_ok=True)

out.to_csv(out_dir / "gleam_bootstrap_comparisons.csv", index=False)
(out_dir / "gleam_bootstrap_comparisons.txt").write_text(out.to_string(index=False))

print(out.to_string(index=False))
print()
print("Saved:", out_dir / "gleam_bootstrap_comparisons.csv")
