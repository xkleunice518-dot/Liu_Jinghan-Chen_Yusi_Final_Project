from pathlib import Path
import json
import os
import pandas as pd

DATA = Path(os.environ.get("DATA", "/home/sskw/data/glaucoma"))
PROJECT = Path(os.environ.get("PROJECT", "/home/sskw/glaucoma_project"))

runs = [
    # Existing high-res random-init baselines.
    ("SLO ResNet18 random", "gleam_slo_resnet18"),
    ("SLO ResNet50 random", "gleam_slo_resnet50_384_random"),
    ("SLO ResNet50 AIROGS", "gleam_slo_resnet50_384_airogs"),

    ("SLO+VF ResNet50 random", "gleam_slo_vf_resnet50_384"),
    ("SLO+VF ResNet50 AIROGS", "gleam_slo_vf_resnet50_384_airogs"),

    ("Full ResNet50 random", "gleam_full_resnet50_384"),
    ("Full ResNet50 AIROGS", "gleam_full_resnet50_384_airogs"),
]

rows = []

for label, run in runs:
    p = DATA / "outputs" / run / "metrics.json"
    if not p.exists():
        rows.append({"model": label, "run": run, "status": "missing"})
        continue

    m = json.loads(p.read_text())
    row = {"model": label, "run": run, "status": "ok"}

    for split in ["val", "test"]:
        for k, v in m[split].items():
            row[f"{split}_{k}"] = v

    rows.append(row)

df = pd.DataFrame(rows)

# Compute paired differences for matched random vs AIROGS settings.
lookup = df[df["status"] == "ok"].set_index("model")
diff_rows = []

pairs = [
    ("SLO ResNet50 AIROGS", "SLO ResNet50 random"),
    ("SLO+VF ResNet50 AIROGS", "SLO+VF ResNet50 random"),
    ("Full ResNet50 AIROGS", "Full ResNet50 random"),
]

for a, b in pairs:
    if a in lookup.index and b in lookup.index:
        row = {"comparison": f"{a} - {b}"}
        for metric in ["accuracy", "balanced_accuracy", "macro_f1", "macro_auroc_ovr"]:
            col = f"test_{metric}"
            row[f"diff_{metric}"] = lookup.loc[a, col] - lookup.loc[b, col]
        diff_rows.append(row)

diff = pd.DataFrame(diff_rows)

out_csv = PROJECT / "reports" / "gleam_airogs_transfer_summary.csv"
out_txt = PROJECT / "reports" / "gleam_airogs_transfer_summary.txt"
out_diff = PROJECT / "reports" / "gleam_airogs_transfer_differences.csv"

df.to_csv(out_csv, index=False)
diff.to_csv(out_diff, index=False)

txt = []
txt.append("=== GLEAM AIROGS transfer summary ===")
txt.append(df.to_string(index=False))
txt.append("")
txt.append("=== AIROGS minus random-init differences ===")
txt.append(diff.to_string(index=False) if len(diff) else "No paired differences available.")

out_txt.write_text("\n".join(txt))

print("\n".join(txt))
print()
print("Saved:", out_csv)
print("Saved:", out_txt)
print("Saved:", out_diff)
