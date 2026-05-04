#!/usr/bin/env bash
set -e

source ~/miniconda3/etc/profile.d/conda.sh
conda activate glaucoma
hash -r

export PROJECT=/home/sskw/glaucoma_project
export DATA=/home/sskw/data/glaucoma
export TMPDATA=/dev/shm/sskw_glaucoma

mkdir -p $PROJECT/logs/harvard_rnflt
mkdir -p $TMPDATA/outputs

echo "Python: $(which python)"
python -V

CUDA_VISIBLE_DEVICES=0 python $PROJECT/src/train_harvard_rnflt.py \
  --manifest $PROJECT/manifests/harvard_gdp_manifest.csv \
  --task glaucoma \
  --backbone resnet18 \
  --img-size 224 \
  --batch-size 64 \
  --epochs 30 \
  --workers 4 \
  --amp \
  --output $TMPDATA/outputs/harvard_rnflt_glaucoma_resnet18 \
  > $PROJECT/logs/harvard_rnflt/glaucoma.log 2>&1 &

CUDA_VISIBLE_DEVICES=1 python $PROJECT/src/train_harvard_rnflt.py \
  --manifest $PROJECT/manifests/harvard_gdp_manifest.csv \
  --task md \
  --backbone resnet18 \
  --img-size 224 \
  --batch-size 64 \
  --epochs 30 \
  --workers 4 \
  --amp \
  --output $TMPDATA/outputs/harvard_rnflt_md_resnet18 \
  > $PROJECT/logs/harvard_rnflt/md.log 2>&1 &

# Progression is optional. This launches only if the manifest has two progression classes.
python - <<'PY'
import pandas as pd
from pathlib import Path

p = Path("/home/sskw/glaucoma_project/manifests/harvard_gdp_manifest.csv")
df = pd.read_csv(p)

ok = (
    "progression_any" in df.columns
    and df["progression_any"].dropna().nunique() >= 2
)

Path("/home/sskw/glaucoma_project/reports/run_progression_flag.txt").write_text("1" if ok else "0")
print("run progression:", ok)
PY

if [ "$(cat $PROJECT/reports/run_progression_flag.txt)" = "1" ]; then
  CUDA_VISIBLE_DEVICES=2 python $PROJECT/src/train_harvard_rnflt.py \
    --manifest $PROJECT/manifests/harvard_gdp_manifest.csv \
    --task progression_any \
    --backbone resnet18 \
    --img-size 224 \
    --batch-size 64 \
    --epochs 30 \
    --workers 4 \
    --amp \
    --output $TMPDATA/outputs/harvard_rnflt_progression_resnet18 \
    > $PROJECT/logs/harvard_rnflt/progression.log 2>&1 &
fi

wait

echo "All Harvard RNFLT experiments finished."

for r in harvard_rnflt_glaucoma_resnet18 harvard_rnflt_md_resnet18 harvard_rnflt_progression_resnet18; do
  if [ -d "$TMPDATA/outputs/$r" ]; then
    mkdir -p $DATA/outputs/$r

    cp $TMPDATA/outputs/$r/metrics.json \
       $TMPDATA/outputs/$r/history.csv \
       $TMPDATA/outputs/$r/test_predictions.csv \
       $TMPDATA/outputs/$r/val_predictions.csv \
       $DATA/outputs/$r/
  fi
done

echo "Copied small Harvard result files back to $DATA/outputs."
df -hT /
df -hT /dev/shm
