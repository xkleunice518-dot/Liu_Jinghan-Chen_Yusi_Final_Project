from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

root = Path("/dev/shm/sskw_glaucoma/harvard_gdp/Dataset/unzipped")
rnflt_dir = root / "RNFLT"
bscan_dir = root / "Bscan"

out_dir = Path("/home/sskw/glaucoma_project/manifests")
out_dir.mkdir(parents=True, exist_ok=True)

def get_key(z, candidates):
    lower = {k.lower(): k for k in z.files}
    for c in candidates:
        if c.lower() in lower:
            return lower[c.lower()]
    return None

def get_scalar(z, candidates):
    k = get_key(z, candidates)
    if k is None:
        return np.nan
    arr = np.asarray(z[k])
    if arr.size == 1:
        try:
            return arr.reshape(-1)[0].item()
        except Exception:
            return arr.reshape(-1)[0]
    return np.nan

def get_vector(z, candidates):
    k = get_key(z, candidates)
    if k is None:
        return None
    return np.asarray(z[k]).reshape(-1)

def get_rnflt_key(z):
    k = get_key(z, ["rnflt", "rnfl", "rnflt_map", "rnfl_map", "thickness", "map"])
    if k is not None:
        return k
    for kk in z.files:
        arr = np.asarray(z[kk])
        if arr.ndim == 2:
            return kk
    return None

rows = []

rnflt_files = sorted(rnflt_dir.glob("data_*.npz"))
print("Found RNFLT files:", len(rnflt_files))

for p in rnflt_files:
    sid = p.stem.replace("data_", "")
    bscan = bscan_dir / f"data_{sid}.npz"

    z = np.load(p, allow_pickle=True)
    rnflt_key = get_rnflt_key(z)

    row = {
        "sample_id": sid,
        "rnflt_path": str(p),
        "bscan_path": str(bscan),
        "has_bscan": int(bscan.exists()),
        "rnflt_key": rnflt_key if rnflt_key is not None else "",
        "keys": "|".join(z.files),
    }

    if rnflt_key is not None:
        arr = np.asarray(z[rnflt_key])
        row["rnflt_shape"] = str(arr.shape)
    else:
        row["rnflt_shape"] = ""

    row["glaucoma"] = get_scalar(z, ["glaucoma", "glaucoma_label", "label", "y"])
    row["md"] = get_scalar(z, ["md", "vf_md", "mean_deviation"])
    row["age"] = get_scalar(z, ["age"])
    row["male"] = get_scalar(z, ["male", "sex", "gender"])
    row["race"] = get_scalar(z, ["race"])
    row["hispanic"] = get_scalar(z, ["hispanic", "ethnicity"])

    prog = get_vector(z, ["progression", "progressions", "prog"])
    if prog is not None and prog.size > 0:
        for i, v in enumerate(prog):
            try:
                row[f"progression_{i}"] = int(v)
            except Exception:
                row[f"progression_{i}"] = v
        try:
            row["progression_any"] = int(np.nanmax(prog.astype(float)) > 0)
        except Exception:
            row["progression_any"] = np.nan
    else:
        row["progression_any"] = np.nan

    tds = get_vector(z, ["tds", "td", "total_deviation", "vf_tds"])
    if tds is not None and tds.size > 0:
        for i, v in enumerate(tds):
            try:
                row[f"td_{i:02d}"] = float(v)
            except Exception:
                row[f"td_{i:02d}"] = np.nan

    rows.append(row)

df = pd.DataFrame(rows)

# Convert common columns to numeric when possible.
for c in ["glaucoma", "md", "age", "male", "hispanic", "progression_any"]:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

# Drop rows without an RNFLT-like array.
df = df[df["rnflt_key"].astype(str).str.len() > 0].copy()

# Build split. Prefer stratifying by glaucoma if possible.
def can_stratify(s):
    s = s.dropna()
    if len(s) != len(df):
        return False
    counts = s.astype(int).value_counts()
    return len(counts) >= 2 and counts.min() >= 4

if "glaucoma" in df.columns and can_stratify(df["glaucoma"]):
    y = df["glaucoma"].astype(int)
    train_idx, tmp_idx = train_test_split(
        df.index, test_size=0.30, random_state=42, stratify=y
    )
    y_tmp = y.loc[tmp_idx]
    val_idx, test_idx = train_test_split(
        tmp_idx, test_size=0.50, random_state=42, stratify=y_tmp
    )
    split_note = "stratified by glaucoma"
else:
    train_idx, tmp_idx = train_test_split(
        df.index, test_size=0.30, random_state=42
    )
    val_idx, test_idx = train_test_split(
        tmp_idx, test_size=0.50, random_state=42
    )
    split_note = "random split; glaucoma not available for stratification"

df["split"] = "none"
df.loc[train_idx, "split"] = "train"
df.loc[val_idx, "split"] = "val"
df.loc[test_idx, "split"] = "test"

out = out_dir / "harvard_gdp_manifest.csv"
df.to_csv(out, index=False)

print("Saved:", out)
print("Shape:", df.shape)
print("Split note:", split_note)
print("\nSplit counts:")
print(df["split"].value_counts())

print("\nColumns:")
print(df.columns.tolist())

print("\nRNFLT keys:")
print(df["rnflt_key"].value_counts())

if "glaucoma" in df.columns:
    print("\nGlaucoma counts by split:")
    print(pd.crosstab(df["split"], df["glaucoma"], dropna=False))

if "progression_any" in df.columns:
    print("\nProgression_any counts by split:")
    print(pd.crosstab(df["split"], df["progression_any"], dropna=False))

if "md" in df.columns:
    print("\nMD summary:")
    print(df.groupby("split")["md"].describe())

td_cols = [c for c in df.columns if c.startswith("td_")]
print("\nNumber of TD columns:", len(td_cols))

print("\nFirst rows:")
show_cols = ["sample_id", "split", "glaucoma", "md", "progression_any", "rnflt_key", "rnflt_shape", "has_bscan"]
show_cols = [c for c in show_cols if c in df.columns]
print(df[show_cols].head(10).to_string(index=False))
