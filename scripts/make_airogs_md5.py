import json
import urllib.request
from pathlib import Path

record_id = "5793241"
out_dir = Path("/dev/shm/sskw_glaucoma/airogs_zips")
url = f"https://zenodo.org/api/records/{record_id}"

rec = json.load(urllib.request.urlopen(url))

lines = []
print("Files from Zenodo:")
for f in rec["files"]:
    key = f["key"]
    size = f.get("size")
    checksum = f.get("checksum", "")
    print(key, size, checksum)
    if checksum.startswith("md5:"):
        lines.append(f"{checksum.replace('md5:', '')}  {key}")

(out_dir / "airogs_md5.txt").write_text("\n".join(lines) + "\n")
print("Saved:", out_dir / "airogs_md5.txt")
