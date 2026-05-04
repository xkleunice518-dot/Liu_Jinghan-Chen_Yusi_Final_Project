from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

TMPDATA = Path("/dev/shm/sskw_glaucoma")
PROJECT = Path("/home/sskw/glaucoma_project")

image_root = TMPDATA / "airogs_images"
label_path = TMPDATA / "airogs_zips" / "train_labels.csv"

out_dir = PROJECT / "manifests"
out_dir.mkdir(parents=True, exist_ok=True)

print("image_root:", image_root)
print("label_path:", label_path)
print("label exists:", label_path.exists())

labels = pd.read_csv(label_path)
print("columns:", labels.columns.tolist())
print(labels.head())

image_files = []
for ext in ["*.jpg", "*.jpeg", "*.png", "*.tif", "*.tiff"]:
    image_files.extend(image_root.rglob(ext))

print("n image files:", len(image_files))

# Build map by filename stem.
image_map = {}
for p in image_files:
    image_map[p.stem] = str(p)
    image_map[p.name] = str(p)

# Guess id and label columns.
id_candidates = ["challenge_id", "image_id", "id", "filename", "file", "name", "ImageID"]
label_candidates = ["class", "label", "target", "diagnosis", "Label", "Class"]

id_col = next((c for c in id_candidates if c in labels.columns), labels.columns[0])
label_col = next((c for c in label_candidates if c in labels.columns and c != id_col), labels.columns[1])

print("id_col:", id_col)
print("label_col:", label_col)

def normalize_label(x):
    s = str(x).strip().lower()
    if s in ["rg", "referable glaucoma", "referable_glaucoma", "1", "true", "yes"]:
        return 1
    if s in ["nrg", "no referable glaucoma", "no_referable_glaucoma", "0", "false", "no"]:
        return 0
    if s in ["ug", "ungradable", "2"]:
        return -1
    # Fallback: try numeric.
    try:
        v = int(float(s))
        if v in [0, 1]:
            return v
        if v == 2:
            return -1
    except Exception:
        pass
    return None

rows = []
missing = 0

for _, r in labels.iterrows():
    raw_id = str(r[id_col]).strip()
    stem = Path(raw_id).stem
    path = image_map.get(raw_id) or image_map.get(stem) or image_map.get(stem + ".jpg")

    if path is None:
        missing += 1

    y = normalize_label(r[label_col])

    rows.append({
        "image_id": raw_id,
        "image_stem": stem,
        "image_path": path if path is not None else "",
        "label_raw": r[label_col],
        "y_binary": y,
        "has_image": int(path is not None),
    })

df = pd.DataFrame(rows)
df = df[df["has_image"] == 1].copy()

# Drop ungradable or unknown for binary referable-glaucoma pretraining.
binary = df[df["y_binary"].isin([0, 1])].copy()
binary["y_binary"] = binary["y_binary"].astype(int)

train_idx, tmp_idx = train_test_split(
    binary.index,
    test_size=0.20,
    random_state=42,
    stratify=binary["y_binary"]
)
val_idx, test_idx = train_test_split(
    tmp_idx,
    test_size=0.50,
    random_state=42,
    stratify=binary.loc[tmp_idx, "y_binary"]
)

binary["split"] = "none"
binary.loc[train_idx, "split"] = "train"
binary.loc[val_idx, "split"] = "val"
binary.loc[test_idx, "split"] = "test"

out_all = out_dir / "airogs_manifest_all.csv"
out_bin = out_dir / "airogs_manifest_binary.csv"

df.to_csv(out_all, index=False)
binary.to_csv(out_bin, index=False)

print("missing image count:", missing)
print("all manifest:", out_all, df.shape)
print("binary manifest:", out_bin, binary.shape)
print("binary label counts:")
print(pd.crosstab(binary["split"], binary["y_binary"]))
print(binary.head().to_string(index=False))
