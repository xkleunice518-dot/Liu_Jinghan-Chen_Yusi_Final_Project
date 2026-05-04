from pathlib import Path
import json
import os
import pandas as pd

DATA = Path(os.environ.get("DATA", "/home/sskw/data/glaucoma"))
PROJECT = Path(os.environ.get("PROJECT", "/home/sskw/glaucoma_project"))

runs = {
    "SLO": {
        "run": "gleam_slo_resnet18",
        "modalities": ["slo"],
    },
    "Thickness": {
        "run": "gleam_thickness_resnet18",
        "modalities": ["thickness"],
    },
    "VF": {
        "run": "gleam_vf_resnet18",
        "modalities": ["vf"],
    },
    "SLO+Thickness": {
        "run": "gleam_slo_thickness_resnet18",
        "modalities": ["slo", "thickness"],
    },
    "SLO+VF": {
        "run": "gleam_slo_vf_resnet18",
        "modalities": ["slo", "vf"],
    },
    "Thickness+VF": {
        "run": "gleam_thickness_vf_resnet18",
        "modalities": ["thickness", "vf"],
    },
    "Full": {
        "run": "gleam_full_resnet18",
        "modalities": ["slo", "thickness", "vf"],
    },
}

# Illustrative burden only. We are not claiming real clinical prices.
cost_map = {
    "slo": 1,
    "thickness": 3,
    "vf": 5,
}

rows = []

for name, spec in runs.items():
    p = DATA / "outputs" / spec["run"] / "metrics.json"
    if not p.exists():
        rows.append({"model": name, "status": "missing"})
        continue

    m = json.loads(p.read_text())
    mods = spec["modalities"]
    row = {
        "model": name,
        "run": spec["run"],
        "status": "ok",
        "modalities": "+".join(mods),
        "n_modalities": len(mods),
        "exam_cost": sum(cost_map[x] for x in mods),
    }

    for split in ["val", "test"]:
        for k, v in m[split].items():
            row[f"{split}_{k}"] = v

    rows.append(row)

df = pd.DataFrame(rows)
df = df.sort_values(["exam_cost", "model"]).reset_index(drop=True)

full = df[df["model"] == "Full"].iloc[0]
for metric in ["accuracy", "balanced_accuracy", "macro_f1", "macro_auroc_ovr"]:
    df[f"delta_test_{metric}_vs_full"] = df[f"test_{metric}"] - full[f"test_{metric}"]

# Pareto frontier under test macro-F1 and exam cost.
def is_dominated(i, metric):
    row = df.iloc[i]
    for j in range(len(df)):
        if i == j:
            continue
        other = df.iloc[j]
        if (
            other["exam_cost"] <= row["exam_cost"]
            and other[f"test_{metric}"] >= row[f"test_{metric}"]
            and (
                other["exam_cost"] < row["exam_cost"]
                or other[f"test_{metric}"] > row[f"test_{metric}"]
            )
        ):
            return True
    return False

df["pareto_macro_f1"] = [
    not is_dominated(i, "macro_f1") for i in range(len(df))
]
df["pareto_balanced_accuracy"] = [
    not is_dominated(i, "balanced_accuracy") for i in range(len(df))
]

# Leave-one-modality-out relative to full.
lookup = df.set_index("model")
loo_rows = []
comparisons = [
    ("Drop SLO", "Full", "Thickness+VF"),
    ("Drop Thickness", "Full", "SLO+VF"),
    ("Drop VF", "Full", "SLO+Thickness"),
]

for label, full_name, reduced_name in comparisons:
    a = lookup.loc[full_name]
    b = lookup.loc[reduced_name]
    row = {
        "comparison": label,
        "full_model": full_name,
        "reduced_model": reduced_name,
        "full_cost": a["exam_cost"],
        "reduced_cost": b["exam_cost"],
        "cost_saved": a["exam_cost"] - b["exam_cost"],
    }
    for metric in ["accuracy", "balanced_accuracy", "macro_f1", "macro_auroc_ovr"]:
        row[f"full_test_{metric}"] = a[f"test_{metric}"]
        row[f"reduced_test_{metric}"] = b[f"test_{metric}"]
        row[f"full_minus_reduced_{metric}"] = a[f"test_{metric}"] - b[f"test_{metric}"]
    loo_rows.append(row)

loo = pd.DataFrame(loo_rows)

out_dir = PROJECT / "reports"
out_dir.mkdir(parents=True, exist_ok=True)

df.to_csv(out_dir / "gleam_ablation_analysis.csv", index=False)
loo.to_csv(out_dir / "gleam_leave_one_modality_out.csv", index=False)

report = []
report.append("=== GLEAM ablation analysis ===")
report.append("")
report.append(df[[
    "model", "modalities", "exam_cost",
    "test_accuracy", "test_balanced_accuracy",
    "test_macro_f1", "test_macro_auroc_ovr",
    "pareto_macro_f1", "pareto_balanced_accuracy"
]].to_string(index=False))

report.append("")
report.append("=== Leave-one-modality-out relative to Full ===")
report.append(loo.to_string(index=False))

report.append("")
report.append("Interpretation notes:")
report.append("- VF-only is the strongest single modality in this first baseline.")
report.append("- Adding SLO or Thickness to VF improves several metrics.")
report.append("- Full fusion is not uniformly best; this is likely a modeling/fusion issue, not evidence that full clinical testing is harmful.")
report.append("- The next step is decision-level fusion and selective testing policy.")

txt = "\n".join(report)
(out_dir / "gleam_ablation_analysis.txt").write_text(txt)

print(txt)
print()
print("Saved:")
print(out_dir / "gleam_ablation_analysis.csv")
print(out_dir / "gleam_leave_one_modality_out.csv")
print(out_dir / "gleam_ablation_analysis.txt")
