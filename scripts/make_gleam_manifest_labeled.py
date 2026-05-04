from pathlib import Path
import os
import pandas as pd
from PIL import Image

PROJECT = Path(os.environ.get("PROJECT", "/home/sskw/glaucoma_project"))
DATA = Path(os.environ.get("DATA", "/home/sskw/data/glaucoma"))

gleam_root = DATA / "gleam" / "GLEAM"
all_samples = gleam_root / "all_samples"
split_dir = gleam_root / "split"

out_dir = PROJECT / "manifests"
out_dir.mkdir(parents=True, exist_ok=True)

split_files = {
    "train": split_dir / "trainsetlabel.csv",
    "val": split_dir / "valsetlabel.csv",
    "test": split_dir / "testsetlabel.csv",
}

def normalize_id(x):
    s = str(x).strip().replace("_mis", "")
    if s.endswith(".0"):
        s = s[:-2]
    return f"{int(s):04d}"

rows = []

for split, path in split_files.items():
    df = pd.read_csv(path)
    for _, r in df.iterrows():
        sid = normalize_id(r["ID"])
        label = int(r["Label"])
        sample_dir = all_samples / sid

        slo = sample_dir / "SLO.jpg"
        thickness = sample_dir / "Thickness.jpg"
        vf = sample_dir / "VF.jpg"

        rows.append({
            "sample_id": sid,
            "id_int": int(sid),
            "split": split,
            "label": label,
            "sample_dir": str(sample_dir),
            "slo_path": str(slo),
            "thickness_path": str(thickness),
            "vf_path": str(vf),
            "has_slo": int(slo.exists()),
            "has_thickness": int(thickness.exists()),
            "has_vf": int(vf.exists()),
        })

manifest = pd.DataFrame(rows)
manifest["complete_3modal"] = (
    (manifest["has_slo"] == 1)
    & (manifest["has_thickness"] == 1)
    & (manifest["has_vf"] == 1)
).astype(int)

out_path = out_dir / "gleam_manifest_labeled.csv"
manifest.to_csv(out_path, index=False)

print("Saved:", out_path)
print("Shape:", manifest.shape)
print()
print("Split counts:")
print(manifest["split"].value_counts().sort_index())
print()
print("Label counts by split:")
print(pd.crosstab(manifest["split"], manifest["label"]))
print()
print("Completeness:")
print(manifest[["has_slo", "has_thickness", "has_vf", "complete_3modal"]].sum())
print()
print("Image size check:")
for _, r in manifest.head(3).iterrows():
    print("sample_id:", r["sample_id"])
    for col in ["slo_path", "thickness_path", "vf_path"]:
        p = Path(r[col])
        with Image.open(p) as img:
            print(f"  {col}: {img.size}, {img.mode}")
