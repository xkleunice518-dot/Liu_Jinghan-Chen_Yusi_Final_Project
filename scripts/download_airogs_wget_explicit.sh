#!/usr/bin/env bash
set -euo pipefail

OUT=/dev/shm/sskw_glaucoma/airogs_zips
mkdir -p "$OUT"

BASE="https://zenodo.org/records/5793241/files"

FILES=(
  "0.zip"
  "1.zip"
  "2.zip"
  "3.zip"
  "4.zip"
  "5.zip"
  "train_labels.csv"
)

for f in "${FILES[@]}"; do
  echo
  echo "============================================================"
  echo "$(date) Downloading $f"
  echo "Output: $OUT/$f"
  echo "============================================================"

  wget -c \
    --tries=0 \
    --retry-connrefused \
    --waitretry=30 \
    --timeout=120 \
    --read-timeout=120 \
    --show-progress \
    --progress=bar:force:noscroll \
    -O "$OUT/$f" \
    "$BASE/$f?download=1"
done

echo
echo "All AIROGS files downloaded."
ls -lh "$OUT"
du -sh "$OUT"
