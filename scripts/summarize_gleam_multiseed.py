from pathlib import Path
import json
import os
import pandas as pd

DATA = Path(os.environ.get("DATA", "/home/sskw/data/glaucoma"))
TMPDATA = Path(os.environ.get("TMPDATA", "/dev/shm/sskw_glaucoma"))
PROJECT = Path(os.environ.get("PROJECT", "/home/sskw/glaucoma_project"))

# model_name, seed, run_dir
runs = [
    ("VF", 42, "gleam_vf_resnet18"),
    ("SLO+VF", 42, "gleam_slo_vf_resnet18"),
    ("Thickness+VF", 42, "gleam_thickness_vf_resnet18"),
    ("Full", 42, "gleam_full_resnet18"),

    ("VF", 2024, "gleam_vf_resnet18_seed2024"),
    ("SLO+VF", 2024, "gleam_slo_vf_resnet18_seed2024"),
    ("Thickness+VF", 2024, "gleam_thickness_vf_resnet18_seed2024"),
    ("Full", 2024, "gleam_full_resnet18_seed2024"),

    ("VF", 2026, "gleam_vf_resnet18_seed2026"),
    ("SLO+VF", 2026, "gleam_slo_vf_resnet18_seed2026"),
    ("Thickness+VF", 2026, "gleam_thickness_vf_resnet18_seed2026"),
    ("Full", 2026, "gleam_full_resnet18_seed2026"),
]

def find_metrics(run):
    candidates = [
        DATA / "outputs" / run / "metrics.json",
        TMPDATA / "outputs" / run / "metrics.json",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None

rows = []
missing = []

for model, seed, run in runs:
    p = find_metrics(run)
    if p is None:
        missing.append(run)
        continue

    m = json.loads(p.read_text())
    row = {
        "model": model,
        "seed": seed,
        "run": run,
    }
    for split in ["val", "test"]:
        for k, v in m[split].items():
            row[f"{split}_{k}"] = v
    rows.append(row)

df = pd.DataFrame(rows)

if len(df) == 0:
    raise RuntimeError("No multiseed metrics found.")

summary_rows = []
metrics = [
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "weighted_f1",
    "macro_auroc_ovr",
]

for model, g in df.groupby("model"):
    row = {"model": model, "n_seeds": len(g)}
    for split in ["val", "test"]:
        for metric in metrics:
            col = f"{split}_{metric}"
            if col in g.columns:
                row[f"{col}_mean"] = g[col].mean()
                row[f"{col}_std"] = g[col].std(ddof=1) if len(g) > 1 else 0.0
    summary_rows.append(row)

summary = pd.DataFrame(summary_rows)

# Pairwise differences by seed: Full minus each reduced model.
pair_rows = []
for seed, g in df.groupby("seed"):
    lookup = g.set_index("model")
    if "Full" not in lookup.index:
        continue
    for reduced in ["VF", "SLO+VF", "Thickness+VF"]:
        if reduced not in lookup.index:
            continue
        row = {
            "seed": seed,
            "comparison": f"Full - {reduced}",
        }
        for metric in metrics:
            col = f"test_{metric}"
            row[f"diff_{metric}"] = lookup.loc["Full", col] - lookup.loc[reduced, col]
        pair_rows.append(row)

pair_df = pd.DataFrame(pair_rows)

pair_summary_rows = []
if len(pair_df):
    for comp, g in pair_df.groupby("comparison"):
        row = {"comparison": comp, "n_seeds": len(g)}
        for metric in metrics:
            col = f"diff_{metric}"
            row[f"{col}_mean"] = g[col].mean()
            row[f"{col}_std"] = g[col].std(ddof=1) if len(g) > 1 else 0.0
        pair_summary_rows.append(row)

pair_summary = pd.DataFrame(pair_summary_rows)

out_dir = PROJECT / "reports"
out_dir.mkdir(parents=True, exist_ok=True)

df.to_csv(out_dir / "gleam_multiseed_raw.csv", index=False)
summary.to_csv(out_dir / "gleam_multiseed_summary.csv", index=False)
pair_df.to_csv(out_dir / "gleam_multiseed_pairwise_raw.csv", index=False)
pair_summary.to_csv(out_dir / "gleam_multiseed_pairwise_summary.csv", index=False)

report = []
report.append("=== Raw multiseed results ===")
report.append(df.to_string(index=False))
report.append("")
report.append("=== Multiseed mean ± std ===")
report.append(summary.to_string(index=False))
report.append("")
report.append("=== Pairwise differences: Full minus reduced model ===")
report.append(pair_summary.to_string(index=False) if len(pair_summary) else "No pairwise summary available.")

if missing:
    report.append("")
    report.append("=== Missing runs ===")
    report.extend(missing)

txt = "\n".join(report)
(out_dir / "gleam_multiseed_report.txt").write_text(txt)

print(txt)
print()
print("Saved:")
print(out_dir / "gleam_multiseed_raw.csv")
print(out_dir / "gleam_multiseed_summary.csv")
print(out_dir / "gleam_multiseed_pairwise_summary.csv")
print(out_dir / "gleam_multiseed_report.txt")
