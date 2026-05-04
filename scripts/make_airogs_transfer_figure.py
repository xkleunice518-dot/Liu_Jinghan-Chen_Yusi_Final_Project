from pathlib import Path
import json
import os
import pandas as pd
import matplotlib.pyplot as plt

PROJECT = Path(os.environ.get("PROJECT", "/home/sskw/glaucoma_project"))
DATA = Path(os.environ.get("DATA", "/home/sskw/data/glaucoma"))

fig_dir = PROJECT / "reports" / "figures"
fig_dir.mkdir(parents=True, exist_ok=True)

runs = [
    ("SLO\nRandom", "gleam_slo_resnet50_384_random"),
    ("SLO\nAIROGS", "gleam_slo_resnet50_384_airogs"),
    ("SLO+VF\nRandom", "gleam_slo_vf_resnet50_384"),
    ("SLO+VF\nAIROGS", "gleam_slo_vf_resnet50_384_airogs"),
    ("Full\nRandom", "gleam_full_resnet50_384"),
    ("Full\nAIROGS", "gleam_full_resnet50_384_airogs"),
]

rows = []
for label, run in runs:
    p = DATA / "outputs" / run / "metrics.json"
    m = json.loads(p.read_text())
    rows.append({
        "label": label,
        "run": run,
        "test_macro_f1": m["test"]["macro_f1"],
        "test_balanced_accuracy": m["test"]["balanced_accuracy"],
        "test_auroc": m["test"]["macro_auroc_ovr"],
    })

df = pd.DataFrame(rows)
df.to_csv(PROJECT / "reports" / "gleam_airogs_transfer_plot_data.csv", index=False)

plt.figure(figsize=(9, 5))
plt.bar(df["label"], df["test_macro_f1"])
plt.ylabel("Test Macro-F1")
plt.xlabel("Model")
plt.title("AIROGS fundus pretraining transfer to GLEAM")
plt.tight_layout()
plt.savefig(fig_dir / "fig7_airogs_transfer_macro_f1.png", dpi=200)
plt.close()

plt.figure(figsize=(9, 5))
plt.bar(df["label"], df["test_auroc"])
plt.ylabel("Test Macro-AUROC")
plt.xlabel("Model")
plt.title("AIROGS transfer: macro-AUROC")
plt.tight_layout()
plt.savefig(fig_dir / "fig8_airogs_transfer_auroc.png", dpi=200)
plt.close()

print(df.to_string(index=False))
print("Saved figures:")
for p in sorted(fig_dir.glob("fig7_*.png")) + sorted(fig_dir.glob("fig8_*.png")):
    print(p)
