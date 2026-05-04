from pathlib import Path
import json
import os
import pandas as pd

DATA = Path(os.environ.get("DATA", "/home/sskw/data/glaucoma"))
PROJECT = Path(os.environ.get("PROJECT", "/home/sskw/glaucoma_project"))

runs = [
    "gleam_slo_resnet18",
    "gleam_thickness_resnet18",
    "gleam_vf_resnet18",
    "gleam_slo_thickness_resnet18",
    "gleam_slo_vf_resnet18",
    "gleam_thickness_vf_resnet18",
    "gleam_full_resnet18",
]

rows = []
for r in runs:
    p = DATA / "outputs" / r / "metrics.json"
    if not p.exists():
        rows.append({"run": r, "status": "missing"})
        continue

    metrics = json.loads(p.read_text())
    row = {"run": r, "status": "ok"}

    for split, vals in metrics.items():
        for k, v in vals.items():
            row[f"{split}_{k}"] = v

    rows.append(row)

df = pd.DataFrame(rows)

out_csv = DATA / "outputs" / "gleam_baseline_summary.csv"
out_txt = PROJECT / "reports" / "gleam_baseline_summary.txt"

df.to_csv(out_csv, index=False)
out_txt.write_text(df.to_string(index=False))

print(df.to_string(index=False))
print()
print("Saved:", out_csv)
print("Saved:", out_txt)
