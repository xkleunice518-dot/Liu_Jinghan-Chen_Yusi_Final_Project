from pathlib import Path
import numpy as np
from collections import Counter

root = Path("/dev/shm/sskw_glaucoma/harvard_gdp/Dataset/unzipped")
rnflt_dir = root / "RNFLT"
bscan_dir = root / "Bscan"

print("Root:", root)
print("RNFLT dir:", rnflt_dir)
print("Bscan dir:", bscan_dir)
print("RNFLT exists:", rnflt_dir.exists())
print("Bscan exists:", bscan_dir.exists())

rnflt_files = sorted(rnflt_dir.glob("data_*.npz"))
bscan_files = sorted(bscan_dir.glob("data_*.npz"))

print("n RNFLT:", len(rnflt_files))
print("n Bscan:", len(bscan_files))

key_counter = Counter()

print("\n=== First 10 RNFLT files ===")
for p in rnflt_files[:10]:
    z = np.load(p, allow_pickle=True)
    key_counter.update(z.files)

    print("\n", p.name)
    print("keys:", z.files)

    for k in z.files:
        arr = z[k]
        try:
            print(
                " ", k,
                "shape=", arr.shape,
                "dtype=", arr.dtype,
                "min=", np.nanmin(arr),
                "max=", np.nanmax(arr),
            )
        except Exception:
            print(
                " ", k,
                "shape=", getattr(arr, "shape", None),
                "dtype=", getattr(arr, "dtype", None),
                "value=", arr,
            )

print("\n=== Key count across first 10 files ===")
print(key_counter)
