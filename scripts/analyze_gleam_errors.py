from pathlib import Path
import os
import pandas as pd

DATA = Path(os.environ.get("DATA", "/home/sskw/data/glaucoma"))
PROJECT = Path(os.environ.get("PROJECT", "/home/sskw/glaucoma_project"))

runs = {
    "SLO": "gleam_slo_resnet18",
    "Thickness": "gleam_thickness_resnet18",
    "VF": "gleam_vf_resnet18",
    "SLO+VF": "gleam_slo_vf_resnet18",
    "Thickness+VF": "gleam_thickness_vf_resnet18",
    "Full": "gleam_full_resnet18",
}

reports = []

for name, run in runs.items():
    pred_path = DATA / "outputs" / run / "test_predictions.csv"
    df = pd.read_csv(pred_path)
    df["correct"] = (df["y_true"] == df["y_pred"]).astype(int)
    pcols = ["p0", "p1", "p2", "p3"]
    df["confidence"] = df[pcols].max(axis=1)

    reports.append(f"=== {name} ===")
    reports.append("")
    reports.append("Accuracy by true class:")
    reports.append(df.groupby("y_true")["correct"].mean().to_string())
    reports.append("")
    reports.append("Mean confidence by correctness:")
    reports.append(df.groupby("correct")["confidence"].mean().to_string())
    reports.append("")
    reports.append("Most confident mistakes:")
    reports.append(
        df[df["correct"] == 0]
        .sort_values("confidence", ascending=False)
        [["sample_id", "y_true", "y_pred", "confidence"]]
        .head(15)
        .to_string(index=False)
    )
    reports.append("")

# Disagreement analysis among VF, SLO+VF, Full
base = None
for name in ["VF", "SLO+VF", "Full"]:
    run = runs[name]
    df = pd.read_csv(DATA / "outputs" / run / "test_predictions.csv")
    df["sample_id"] = df["sample_id"].astype(str)
    sub = df[["sample_id", "y_true", "y_pred"]].rename(columns={"y_pred": f"pred_{name}"})
    if base is None:
        base = sub
    else:
        base = base.merge(sub, on=["sample_id", "y_true"], how="inner")

base["VF_correct"] = (base["pred_VF"] == base["y_true"])
base["SLOVF_correct"] = (base["pred_SLO+VF"] == base["y_true"])
base["Full_correct"] = (base["pred_Full"] == base["y_true"])

reports.append("=== Disagreement analysis: VF vs SLO+VF vs Full ===")
reports.append("")
reports.append("Counts:")
reports.append(base[["VF_correct", "SLOVF_correct", "Full_correct"]].value_counts().to_string())
reports.append("")
reports.append("Cases where SLO+VF corrects VF:")
reports.append(
    base[(~base["VF_correct"]) & (base["SLOVF_correct"])]
    .head(20)
    .to_string(index=False)
)
reports.append("")
reports.append("Cases where Full corrects SLO+VF:")
reports.append(
    base[(~base["SLOVF_correct"]) & (base["Full_correct"])]
    .head(20)
    .to_string(index=False)
)

out = PROJECT / "reports" / "gleam_error_analysis.txt"
out.write_text("\n".join(reports))
print(out)
print(out.read_text())
