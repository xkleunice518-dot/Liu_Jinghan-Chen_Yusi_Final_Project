from pathlib import Path
import numpy as np
import pandas as pd
import zipfile
import os

TMPDATA = Path("/dev/shm/sskw_glaucoma")
root = TMPDATA / "harvard_gdp"
unzipped = root / "Dataset" / "unzipped"

print("Root:", root)
print("Unzipped:", unzipped)
print("Exists:", unzipped.exists())

print("\nTop-level dirs:")
for p in sorted(unzipped.glob("*"))[:50]:
    print(p)

print("\nCSV/TXT/JSON files:")
for p in sorted(unzipped.rglob("*")):
    if p.is_file() and p.suffix.lower() in [".csv", ".txt", ".json", ".xlsx"]:
        print(p, p.stat().st_size)
        try:
            if p.suffix.lower() == ".csv":
                df = pd.read_csv(p)
                print("  shape:", df.shape)
                print("  columns:", list(df.columns)[:30])
                print(df.head(3).to_string(index=False))
        except Exception as e:
            print("  preview failed:", e)

print("\nNPZ files:")
npz_files = sorted(unzipped.rglob("*.npz"))
print("n npz:", len(npz_files))
for p in npz_files[:10]:
    print(p)
    try:
        z = np.load(p)
        print("  keys:", z.files)
        for k in z.files[:5]:
            arr = z[k]
            print(" ", k, arr.shape, arr.dtype)
    except Exception as e:
        print("  failed:", e)
