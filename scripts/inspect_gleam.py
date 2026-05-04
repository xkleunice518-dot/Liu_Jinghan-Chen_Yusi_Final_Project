from pathlib import Path
import os
import json
import pandas as pd
from PIL import Image

PROJECT = Path(os.environ.get("PROJECT", "/home/sskw/glaucoma_project"))
DATA = Path(os.environ.get("DATA", "/home/sskw/data/glaucoma"))
root = DATA / "gleam"

manifest_dir = PROJECT / "manifests"
manifest_dir.mkdir(parents=True, exist_ok=True)

print(f"PROJECT={PROJECT}")
print(f"DATA={DATA}")
print(f"GLEAM root={root}")
print()

print("========== Top-level directories ==========")
for p in sorted(root.glob("*"))[:50]:
    print(p)
print()

print("========== Searching sample directories ==========")

sample_dirs = []
for p in root.rglob("*"):
    if not p.is_dir():
        continue
    has_any = any((p / name).exists() for name in ["SLO.jpg", "Thickness.jpg", "VF.jpg"])
    if has_any:
        sample_dirs.append(p)

sample_dirs = sorted(sample_dirs)
print(f"Number of candidate sample dirs: {len(sample_dirs)}")

rows = []
for d in sample_dirs:
    row = {
        "sample_id": d.name,
        "sample_dir": str(d),
        "slo_path": str(d / "SLO.jpg") if (d / "SLO.jpg").exists() else "",
        "thickness_path": str(d / "Thickness.jpg") if (d / "Thickness.jpg").exists() else "",
        "vf_path": str(d / "VF.jpg") if (d / "VF.jpg").exists() else "",
        "has_slo": int((d / "SLO.jpg").exists()),
        "has_thickness": int((d / "Thickness.jpg").exists()),
        "has_vf": int((d / "VF.jpg").exists()),
    }
    rows.append(row)

df = pd.DataFrame(rows)
manifest_path = manifest_dir / "gleam_manifest_unlabeled.csv"
df.to_csv(manifest_path, index=False)

print()
print("========== Manifest summary ==========")
print(df[["has_slo", "has_thickness", "has_vf"]].sum() if len(df) else "No samples found")
print(f"Saved manifest: {manifest_path}")
print()

print("========== First rows ==========")
print(df.head(10).to_string(index=False) if len(df) else "No rows")
print()

print("========== Check image sizes for first 5 samples ==========")
for _, row in df.head(5).iterrows():
    print(f"sample_id={row['sample_id']}")
    for col in ["slo_path", "thickness_path", "vf_path"]:
        path = row[col]
        if path and Path(path).exists():
            try:
                with Image.open(path) as img:
                    print(f"  {col}: {img.size}, mode={img.mode}")
            except Exception as e:
                print(f"  {col}: failed to open -> {e}")
    print()

print("========== Searching possible label/split files ==========")
candidate_suffixes = {".csv", ".tsv", ".xlsx", ".xls", ".json", ".txt"}
candidate_files = []
for p in root.rglob("*"):
    if p.is_file() and p.suffix.lower() in candidate_suffixes:
        candidate_files.append(p)

candidate_files = sorted(candidate_files)
print(f"Number of candidate metadata files: {len(candidate_files)}")

label_report = []
for p in candidate_files:
    rel = p.relative_to(root)
    size = p.stat().st_size
    print(f"\n--- {rel} | {size} bytes ---")
    label_report.append(f"{rel}\t{size}")

    try:
        if p.suffix.lower() in [".csv", ".tsv"]:
            sep = "\t" if p.suffix.lower() == ".tsv" else ","
            tmp = pd.read_csv(p, sep=sep)
            print(f"shape={tmp.shape}")
            print(f"columns={list(tmp.columns)[:30]}")
            print(tmp.head(5).to_string(index=False))
        elif p.suffix.lower() in [".xlsx", ".xls"]:
            xls = pd.ExcelFile(p)
            print(f"sheets={xls.sheet_names}")
            for s in xls.sheet_names[:3]:
                tmp = pd.read_excel(p, sheet_name=s)
                print(f"sheet={s}, shape={tmp.shape}")
                print(f"columns={list(tmp.columns)[:30]}")
                print(tmp.head(5).to_string(index=False))
        elif p.suffix.lower() == ".json":
            obj = json.loads(p.read_text(errors="ignore"))
            if isinstance(obj, dict):
                print(f"json dict keys={list(obj.keys())[:30]}")
            elif isinstance(obj, list):
                print(f"json list length={len(obj)}; first={obj[0] if obj else None}")
            else:
                print(f"json type={type(obj)}")
        else:
            text = p.read_text(errors="ignore").splitlines()
            print("\n".join(text[:20]))
    except Exception as e:
        print(f"failed to preview: {e}")

(PROJECT / "reports" / "gleam_label_candidates.txt").write_text("\n".join(label_report))
print()
print(f"Saved label candidate list: {PROJECT / 'reports' / 'gleam_label_candidates.txt'}")
