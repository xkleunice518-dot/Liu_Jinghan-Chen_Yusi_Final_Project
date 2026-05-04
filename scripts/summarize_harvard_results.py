from pathlib import Path
import json
import os
import pandas as pd

DATA = Path(os.environ.get("DATA", "/home/sskw/data/glaucoma"))
PROJECT = Path(os.environ.get("PROJECT", "/home/sskw/glaucoma_project"))

runs = [
    "harvard_rnflt_glaucoma_resnet18",
    "harvard_rnflt_md_resnet18",
    "harvard_rnflt_progression_resnet18",
]

rows = []
for r in runs:
    p = DATA / "outputs" / r / "metrics.json"
    if not p.exists():
        rows.append({"run": r, "status": "missing"})
        continue

    m = json.loads(p.read_text())
    row = {"run": r, "status": "ok"}
    for split, vals in m.items():
        for k, v in vals.items():
            row[f"{split}_{k}"] = v
    rows.append(row)

df = pd.DataFrame(rows)
out_csv = PROJECT / "reports" / "harvard_gdp_summary.csv"
out_txt = PROJECT / "reports" / "harvard_gdp_summary.txt"

df.to_csv(out_csv, index=False)
out_txt.write_text(df.to_string(index=False))

print(df.to_string(index=False))
print("Saved:", out_txt)
