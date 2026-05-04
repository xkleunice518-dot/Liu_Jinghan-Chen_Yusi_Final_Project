from pathlib import Path
import os
import json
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

# Sequential pathway:
# SLO -> SLO+Thickness -> Full
stage_runs = {
    "stage1_slo": "gleam_slo_resnet18",
    "stage2_slo_thickness": "gleam_slo_thickness_resnet18",
    "stage3_full": "gleam_full_resnet18",
}

costs = {
    "stage1_slo": 1,
    "stage2_slo_thickness": 4,
    "stage3_full": 9,
}

pcols = ["p0", "p1", "p2", "p3"]

def load(split, run):
    p = DATA / "outputs" / run / f"{split}_predictions.csv"
    df = pd.read_csv(p)
    df["sample_id"] = df["sample_id"].astype(str)
    return df[["sample_id", "y_true", "y_pred"] + pcols].copy()

def merge_stages(split):
    s1 = load(split, stage_runs["stage1_slo"])
    s2 = load(split, stage_runs["stage2_slo_thickness"])
    s3 = load(split, stage_runs["stage3_full"])

    out = s1[["sample_id", "y_true"]].copy()

    for prefix, df in [("s1", s1), ("s2", s2), ("s3", s3)]:
        tmp = df[["sample_id", "y_true", "y_pred"] + pcols].copy()
        tmp = tmp.rename(columns={
            "y_pred": f"{prefix}_pred",
            **{c: f"{prefix}_{c}" for c in pcols}
        })
        out = out.merge(tmp, on=["sample_id", "y_true"], how="left")

    return out

def evaluate_policy(df, t1, t2):
    y_true = df["y_true"].values

    s1_probs = df[[f"s1_{c}" for c in pcols]].values
    s2_probs = df[[f"s2_{c}" for c in pcols]].values
    s3_probs = df[[f"s3_{c}" for c in pcols]].values

    s1_conf = s1_probs.max(axis=1)
    s2_conf = s2_probs.max(axis=1)

    y_pred = np.empty(len(df), dtype=int)
    used_stage = np.empty(len(df), dtype=object)
    cost = np.empty(len(df), dtype=float)

    for i in range(len(df)):
        if s1_conf[i] >= t1:
            y_pred[i] = int(s1_probs[i].argmax())
            used_stage[i] = "SLO"
            cost[i] = costs["stage1_slo"]
        elif s2_conf[i] >= t2:
            y_pred[i] = int(s2_probs[i].argmax())
            used_stage[i] = "SLO+Thickness"
            cost[i] = costs["stage2_slo_thickness"]
        else:
            y_pred[i] = int(s3_probs[i].argmax())
            used_stage[i] = "Full"
            cost[i] = costs["stage3_full"]

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "avg_cost": float(cost.mean()),
        "slo_only_rate": float((used_stage == "SLO").mean()),
        "slo_thickness_rate": float((used_stage == "SLO+Thickness").mean()),
        "full_rate": float((used_stage == "Full").mean()),
    }

    try:
        # Policy does not have a single calibrated probability vector after hard switching;
        # AUROC is therefore omitted for the policy.
        metrics["macro_auroc_ovr"] = None
    except Exception:
        metrics["macro_auroc_ovr"] = None

    pred_df = df[["sample_id", "y_true"]].copy()
    pred_df["y_pred"] = y_pred
    pred_df["used_stage"] = used_stage
    pred_df["cost"] = cost

    return metrics, pred_df

val = merge_stages("val")
test = merge_stages("test")

full_metrics = json.loads(
    (DATA / "outputs" / stage_runs["stage3_full"] / "metrics.json").read_text()
)
full_val_macro_f1 = full_metrics["val"]["macro_f1"]
full_test_macro_f1 = full_metrics["test"]["macro_f1"]

thresholds = np.round(np.arange(0.25, 0.951, 0.025), 3)

grid_rows = []
for t1 in thresholds:
    for t2 in thresholds:
        m, _ = evaluate_policy(val, t1, t2)
        row = {"t1": t1, "t2": t2, **m}
        grid_rows.append(row)

grid = pd.DataFrame(grid_rows)

# Constraint: allow at most 0.02 macro-F1 drop relative to full model on validation.
tolerance = 0.02
feasible = grid[grid["macro_f1"] >= full_val_macro_f1 - tolerance].copy()

if len(feasible):
    chosen = feasible.sort_values(
        ["avg_cost", "macro_f1"],
        ascending=[True, False]
    ).iloc[0]
    selection_rule = f"min cost subject to val macro-F1 >= full - {tolerance}"
else:
    chosen = grid.sort_values(
        ["macro_f1", "avg_cost"],
        ascending=[False, True]
    ).iloc[0]
    selection_rule = "no feasible policy under tolerance; selected best val macro-F1"

test_metrics, test_pred = evaluate_policy(test, chosen["t1"], chosen["t2"])
val_metrics, val_pred = evaluate_policy(val, chosen["t1"], chosen["t2"])

out_dir = PROJECT / "reports"
out_dir.mkdir(parents=True, exist_ok=True)

grid.to_csv(out_dir / "gleam_policy_val_grid.csv", index=False)
val_pred.to_csv(out_dir / "gleam_policy_val_predictions.csv", index=False)
test_pred.to_csv(out_dir / "gleam_policy_test_predictions.csv", index=False)

report = []
report.append("=== GLEAM selective testing policy ===")
report.append("")
report.append(f"Policy: SLO -> SLO+Thickness -> Full")
report.append("Illustrative costs: SLO=1, Thickness=3, VF=5; Full=9")
report.append(f"Selection rule: {selection_rule}")
report.append("")
report.append(f"Full val macro-F1:  {full_val_macro_f1:.4f}")
report.append(f"Full test macro-F1: {full_test_macro_f1:.4f}")
report.append("")
report.append(f"Chosen thresholds: t1={chosen['t1']}, t2={chosen['t2']}")
report.append("")
report.append("Validation policy metrics:")
for k, v in val_metrics.items():
    report.append(f"  {k}: {v}")
report.append("")
report.append("Test policy metrics:")
for k, v in test_metrics.items():
    report.append(f"  {k}: {v}")
report.append("")
report.append("Interpretation:")
report.append("- slo_only_rate is the fraction of cases stopped after fundus/SLO only.")
report.append("- slo_thickness_rate is the fraction stopped after adding OCT thickness.")
report.append("- full_rate is the fraction requiring all modalities including VF.")
report.append("- This is a predictive workflow simulation, not a clinical replacement recommendation.")

txt = "\n".join(report)
(out_dir / "gleam_policy_summary.txt").write_text(txt)

print(txt)
print()
print("Saved:")
print(out_dir / "gleam_policy_val_grid.csv")
print(out_dir / "gleam_policy_summary.txt")
