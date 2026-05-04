from pathlib import Path
import pandas as pd
import json
import os

PROJECT = Path(os.environ.get("PROJECT", "/home/sskw/glaucoma_project"))
DATA = Path(os.environ.get("DATA", "/home/sskw/data/glaucoma"))

out = []

out.append("# Final Tables for Report\n")

# Baseline
baseline = pd.read_csv(DATA / "outputs" / "gleam_baseline_summary.csv")
name_map = {
    "gleam_slo_resnet18": "SLO",
    "gleam_thickness_resnet18": "Thickness",
    "gleam_vf_resnet18": "VF",
    "gleam_slo_thickness_resnet18": "SLO+Thickness",
    "gleam_slo_vf_resnet18": "SLO+VF",
    "gleam_thickness_vf_resnet18": "Thickness+VF",
    "gleam_full_resnet18": "Full",
}
baseline["Model"] = baseline["run"].map(name_map)
baseline = baseline[[
    "Model",
    "test_accuracy",
    "test_balanced_accuracy",
    "test_macro_f1",
    "test_macro_auroc_ovr",
]]
baseline = baseline.rename(columns={
    "test_accuracy": "Test Accuracy",
    "test_balanced_accuracy": "Test Balanced Acc",
    "test_macro_f1": "Test Macro-F1",
    "test_macro_auroc_ovr": "Test Macro-AUROC",
})
out.append("## Table 1. Modality ablation on GLEAM\n")
out.append(baseline.to_markdown(index=False, floatfmt=".3f"))
out.append("\n")

# Multiseed
ms_path = PROJECT / "reports" / "gleam_multiseed_summary.csv"
if ms_path.exists():
    ms = pd.read_csv(ms_path)
    cols = [
        "model",
        "n_seeds",
        "test_accuracy_mean",
        "test_accuracy_std",
        "test_balanced_accuracy_mean",
        "test_balanced_accuracy_std",
        "test_macro_f1_mean",
        "test_macro_f1_std",
        "test_macro_auroc_ovr_mean",
        "test_macro_auroc_ovr_std",
    ]
    ms = ms[cols].copy()
    ms["Test Macro-F1"] = ms.apply(
        lambda r: f"{r['test_macro_f1_mean']:.3f} ± {r['test_macro_f1_std']:.3f}", axis=1
    )
    ms["Test Balanced Acc"] = ms.apply(
        lambda r: f"{r['test_balanced_accuracy_mean']:.3f} ± {r['test_balanced_accuracy_std']:.3f}", axis=1
    )
    ms["Test AUROC"] = ms.apply(
        lambda r: f"{r['test_macro_auroc_ovr_mean']:.3f} ± {r['test_macro_auroc_ovr_std']:.3f}", axis=1
    )
    ms2 = ms[["model", "n_seeds", "Test Macro-F1", "Test Balanced Acc", "Test AUROC"]]
    ms2 = ms2.rename(columns={"model": "Model", "n_seeds": "Seeds"})
    out.append("## Table 2. Multiseed robustness\n")
    out.append(ms2.to_markdown(index=False))
    out.append("\n")

# Bootstrap
boot_path = PROJECT / "reports" / "gleam_bootstrap_comparisons.csv"
if boot_path.exists():
    boot = pd.read_csv(boot_path)
    boot = boot[boot["metric"].isin(["macro_f1", "balanced_accuracy"])].copy()
    boot["95% CI"] = boot.apply(
        lambda r: f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]", axis=1
    )
    boot = boot.rename(columns={
        "comparison": "Comparison",
        "metric": "Metric",
        "observed_diff": "Observed Diff",
        "bootstrap_p_approx": "Approx. p",
    })
    boot = boot[["Comparison", "Metric", "Observed Diff", "95% CI", "Approx. p"]]
    out.append("## Table 3. Paired bootstrap comparisons\n")
    out.append(boot.to_markdown(index=False, floatfmt=".3f"))
    out.append("\n")

# Policy
policy_path = PROJECT / "reports" / "gleam_all_policy_selected.csv"
if policy_path.exists():
    pol = pd.read_csv(policy_path)
    pol = pol[pol["tolerance"] == 0.02].copy()
    pol = pol[[
        "policy",
        "models",
        "thresholds",
        "test_macro_f1",
        "test_balanced_accuracy",
        "test_accuracy",
        "test_avg_cost",
        "test_cost_saving_pct_vs_full",
        "test_macro_f1_drop_vs_full",
        "test_final_stage_rate",
    ]]
    pol = pol.rename(columns={
        "policy": "Policy",
        "models": "Pathway",
        "thresholds": "Thresholds",
        "test_macro_f1": "Test Macro-F1",
        "test_balanced_accuracy": "Test Balanced Acc",
        "test_accuracy": "Test Accuracy",
        "test_avg_cost": "Avg Cost",
        "test_cost_saving_pct_vs_full": "Cost Saving vs Full",
        "test_macro_f1_drop_vs_full": "Macro-F1 Drop vs Full",
        "test_final_stage_rate": "Full Workflow Rate",
    })
    out.append("## Table 4. Selected reduced-workflow policies, tolerance = 0.02\n")
    out.append(pol.to_markdown(index=False, floatfmt=".3f"))
    out.append("\n")

final = "\n".join(out)
path = PROJECT / "reports" / "final_report_tables.md"
path.write_text(final)
print(path)
print(final)
