from pathlib import Path
import os
import json
import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

DATA = Path(os.environ.get("DATA", "/home/sskw/data/glaucoma"))
PROJECT = Path(os.environ.get("PROJECT", "/home/sskw/glaucoma_project"))

run_map = {
    "SLO": "gleam_slo_resnet18",
    "Thickness": "gleam_thickness_resnet18",
    "VF": "gleam_vf_resnet18",
    "SLO+Thickness": "gleam_slo_thickness_resnet18",
    "SLO+VF": "gleam_slo_vf_resnet18",
    "Thickness+VF": "gleam_thickness_vf_resnet18",
    "Full": "gleam_full_resnet18",
}

cost_map = {
    "SLO": 1,
    "Thickness": 3,
    "VF": 5,
    "SLO+Thickness": 4,
    "SLO+VF": 6,
    "Thickness+VF": 8,
    "Full": 9,
}

policies = {
    "SLO_to_SLOThickness_to_Full": ["SLO", "SLO+Thickness", "Full"],
    "SLO_to_SLOVF_to_Full": ["SLO", "SLO+VF", "Full"],
    "Thickness_to_ThicknessVF_to_Full": ["Thickness", "Thickness+VF", "Full"],
    "VF_to_SLOVF_to_Full": ["VF", "SLO+VF", "Full"],
    "VF_to_ThicknessVF_to_Full": ["VF", "Thickness+VF", "Full"],
    "SLOThickness_to_Full": ["SLO+Thickness", "Full"],
    "VF_to_Full": ["VF", "Full"],
}

pcols = ["p0", "p1", "p2", "p3"]

def load_pred(model_name, split):
    run = run_map[model_name]
    p = DATA / "outputs" / run / f"{split}_predictions.csv"
    df = pd.read_csv(p)
    df["sample_id"] = df["sample_id"].astype(str)
    return df[["sample_id", "y_true"] + pcols].copy()

def merge_policy(policy_models, split):
    base = load_pred(policy_models[0], split)[["sample_id", "y_true"]].copy()
    for i, model_name in enumerate(policy_models):
        df = load_pred(model_name, split)
        df = df.rename(columns={c: f"s{i}_{c}" for c in pcols})
        base = base.merge(df[["sample_id", "y_true"] + [f"s{i}_{c}" for c in pcols]],
                          on=["sample_id", "y_true"],
                          how="left")
    return base

def eval_policy(df, policy_models, thresholds):
    y = df["y_true"].values
    n = len(df)

    y_pred = np.zeros(n, dtype=int)
    used_stage = np.empty(n, dtype=object)
    costs = np.zeros(n, dtype=float)

    for j in range(n):
        decided = False
        for i, model_name in enumerate(policy_models):
            probs = df.loc[j, [f"s{i}_{c}" for c in pcols]].values.astype(float)
            conf = probs.max()
            pred = int(probs.argmax())

            if i < len(policy_models) - 1:
                if conf >= thresholds[i]:
                    y_pred[j] = pred
                    used_stage[j] = model_name
                    costs[j] = cost_map[model_name]
                    decided = True
                    break
            else:
                y_pred[j] = pred
                used_stage[j] = model_name
                costs[j] = cost_map[model_name]
                decided = True

        if not decided:
            raise RuntimeError("Undecided sample.")

    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, y_pred)),
        "macro_f1": float(f1_score(y, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y, y_pred, average="weighted")),
        "avg_cost": float(costs.mean()),
        "final_stage_rate": float((used_stage == policy_models[-1]).mean()),
        **{f"rate_{m.replace('+','_')}": float((used_stage == m).mean()) for m in policy_models}
    }

full_metrics = json.loads((DATA / "outputs" / run_map["Full"] / "metrics.json").read_text())
full_val_f1 = full_metrics["val"]["macro_f1"]
full_test_f1 = full_metrics["test"]["macro_f1"]

thresholds = np.round(np.arange(0.25, 0.951, 0.025), 3)
tolerance_list = [0.02, 0.04, 0.06]

all_rows = []
chosen_rows = []

for pname, models in policies.items():
    val = merge_policy(models, "val")
    test = merge_policy(models, "test")

    if len(models) == 2:
        grid = [(t,) for t in thresholds]
    elif len(models) == 3:
        grid = [(t1, t2) for t1 in thresholds for t2 in thresholds]
    else:
        raise ValueError("Only 2-stage or 3-stage policies supported.")

    for th in grid:
        val_m = eval_policy(val, models, th)
        row = {
            "policy": pname,
            "models": " -> ".join(models),
            "thresholds": ",".join(map(str, th)),
            **{f"val_{k}": v for k, v in val_m.items()},
        }
        all_rows.append(row)

    policy_grid = pd.DataFrame([r for r in all_rows if r["policy"] == pname])

    for tol in tolerance_list:
        feasible = policy_grid[
            policy_grid["val_macro_f1"] >= full_val_f1 - tol
        ].copy()

        if len(feasible):
            selected = feasible.sort_values(
                ["val_avg_cost", "val_macro_f1"],
                ascending=[True, False]
            ).iloc[0]
            rule = f"min cost subject to val macro-F1 >= full - {tol}"
        else:
            selected = policy_grid.sort_values(
                ["val_macro_f1", "val_avg_cost"],
                ascending=[False, True]
            ).iloc[0]
            rule = f"no feasible under tol={tol}; selected best val macro-F1"

        th = tuple(float(x) for x in str(selected["thresholds"]).split(","))
        test_m = eval_policy(test, models, th)

        chosen = {
            "policy": pname,
            "models": " -> ".join(models),
            "tolerance": tol,
            "selection_rule": rule,
            "thresholds": selected["thresholds"],
            "full_val_macro_f1": full_val_f1,
            "full_test_macro_f1": full_test_f1,
            **{f"selected_val_{k}": selected[f"val_{k}"] for k in test_m.keys() if f"val_{k}" in selected},
            **{f"test_{k}": v for k, v in test_m.items()},
        }
        chosen["test_cost_saving_vs_full"] = cost_map["Full"] - chosen["test_avg_cost"]
        chosen["test_cost_saving_pct_vs_full"] = chosen["test_cost_saving_vs_full"] / cost_map["Full"]
        chosen["test_macro_f1_drop_vs_full"] = full_test_f1 - chosen["test_macro_f1"]
        chosen_rows.append(chosen)

all_df = pd.DataFrame(all_rows)
chosen_df = pd.DataFrame(chosen_rows)

out_dir = PROJECT / "reports"
out_dir.mkdir(parents=True, exist_ok=True)

all_df.to_csv(out_dir / "gleam_all_policy_grid.csv", index=False)
chosen_df.to_csv(out_dir / "gleam_all_policy_selected.csv", index=False)

cols = [
    "policy", "models", "tolerance", "thresholds",
    "test_macro_f1", "test_balanced_accuracy", "test_accuracy",
    "test_avg_cost", "test_cost_saving_pct_vs_full",
    "test_macro_f1_drop_vs_full", "test_final_stage_rate",
]

report = chosen_df[cols].sort_values(
    ["tolerance", "test_macro_f1_drop_vs_full", "test_avg_cost"]
)

txt = []
txt.append("=== Selected policy comparison ===")
txt.append(report.to_string(index=False))
txt.append("")
txt.append("Full model reference:")
txt.append(f"  full_val_macro_f1={full_val_f1}")
txt.append(f"  full_test_macro_f1={full_test_f1}")
txt.append("  full_cost=9")

(out_dir / "gleam_all_policy_selected.txt").write_text("\n".join(txt))

print("\n".join(txt))
print()
print("Saved:")
print(out_dir / "gleam_all_policy_grid.csv")
print(out_dir / "gleam_all_policy_selected.csv")
print(out_dir / "gleam_all_policy_selected.txt")
