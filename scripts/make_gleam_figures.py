from pathlib import Path
import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

PROJECT = Path(os.environ.get("PROJECT", "/home/sskw/glaucoma_project"))
DATA = Path(os.environ.get("DATA", "/home/sskw/data/glaucoma"))

fig_dir = PROJECT / "reports" / "figures"
fig_dir.mkdir(parents=True, exist_ok=True)

baseline_path = DATA / "outputs" / "gleam_baseline_summary.csv"
baseline = pd.read_csv(baseline_path)

name_map = {
    "gleam_slo_resnet18": "SLO",
    "gleam_thickness_resnet18": "Thickness",
    "gleam_vf_resnet18": "VF",
    "gleam_slo_thickness_resnet18": "SLO+Thickness",
    "gleam_slo_vf_resnet18": "SLO+VF",
    "gleam_thickness_vf_resnet18": "Thickness+VF",
    "gleam_full_resnet18": "Full",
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

baseline["model"] = baseline["run"].map(name_map)
baseline["exam_cost"] = baseline["model"].map(cost_map)

order = ["SLO", "Thickness", "VF", "SLO+Thickness", "SLO+VF", "Thickness+VF", "Full"]
baseline["model"] = pd.Categorical(baseline["model"], categories=order, ordered=True)
baseline = baseline.sort_values("model")

# Figure 1: Test macro-F1 by modality
plt.figure(figsize=(9, 5))
plt.bar(baseline["model"].astype(str), baseline["test_macro_f1"])
plt.ylabel("Test Macro-F1")
plt.xlabel("Modality set")
plt.xticks(rotation=30, ha="right")
plt.title("GLEAM modality ablation: Test Macro-F1")
plt.tight_layout()
plt.savefig(fig_dir / "fig1_modality_ablation_macro_f1.png", dpi=200)
plt.close()

# Figure 2: Test AUROC by modality
plt.figure(figsize=(9, 5))
plt.bar(baseline["model"].astype(str), baseline["test_macro_auroc_ovr"])
plt.ylabel("Test Macro-AUROC")
plt.xlabel("Modality set")
plt.xticks(rotation=30, ha="right")
plt.title("GLEAM modality ablation: Test Macro-AUROC")
plt.tight_layout()
plt.savefig(fig_dir / "fig2_modality_ablation_auroc.png", dpi=200)
plt.close()

# Figure 3: Pareto frontier cost vs Macro-F1
plt.figure(figsize=(7, 5))
plt.scatter(baseline["exam_cost"], baseline["test_macro_f1"])
for _, r in baseline.iterrows():
    plt.annotate(str(r["model"]), (r["exam_cost"], r["test_macro_f1"]), xytext=(4, 4), textcoords="offset points")
plt.xlabel("Illustrative exam burden")
plt.ylabel("Test Macro-F1")
plt.title("Performance–burden trade-off")
plt.tight_layout()
plt.savefig(fig_dir / "fig3_pareto_cost_macro_f1.png", dpi=200)
plt.close()

# Figure 4: Confusion matrix for SLO+VF
pred_path = DATA / "outputs" / "gleam_slo_vf_resnet18" / "test_predictions.csv"
pred = pd.read_csv(pred_path)
cm = confusion_matrix(pred["y_true"], pred["y_pred"])
disp = ConfusionMatrixDisplay(cm)
disp.plot(values_format="d")
plt.title("Confusion matrix: SLO+VF")
plt.tight_layout()
plt.savefig(fig_dir / "fig4_confusion_slo_vf.png", dpi=200)
plt.close()

# Figure 5: Confusion matrix for Full
pred_path = DATA / "outputs" / "gleam_full_resnet18" / "test_predictions.csv"
pred = pd.read_csv(pred_path)
cm = confusion_matrix(pred["y_true"], pred["y_pred"])
disp = ConfusionMatrixDisplay(cm)
disp.plot(values_format="d")
plt.title("Confusion matrix: Full")
plt.tight_layout()
plt.savefig(fig_dir / "fig5_confusion_full.png", dpi=200)
plt.close()

# Figure 6: Multiseed if available
multiseed_path = PROJECT / "reports" / "gleam_multiseed_summary.csv"
if multiseed_path.exists():
    ms = pd.read_csv(multiseed_path)
    if "test_macro_f1_mean" in ms.columns:
        plt.figure(figsize=(8, 5))
        x = np.arange(len(ms))
        y = ms["test_macro_f1_mean"].values
        yerr = ms["test_macro_f1_std"].fillna(0).values
        plt.bar(ms["model"], y, yerr=yerr, capsize=4)
        plt.ylabel("Test Macro-F1, mean ± std")
        plt.xlabel("Model")
        plt.xticks(rotation=30, ha="right")
        plt.title("Multiseed stability")
        plt.tight_layout()
        plt.savefig(fig_dir / "fig6_multiseed_macro_f1.png", dpi=200)
        plt.close()

print("Saved figures to:", fig_dir)
for p in sorted(fig_dir.glob("*.png")):
    print(p)
