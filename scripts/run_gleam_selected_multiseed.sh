#!/usr/bin/env bash
set -e

source ~/miniconda3/etc/profile.d/conda.sh
conda activate glaucoma
hash -r

export PROJECT=/home/sskw/glaucoma_project
export DATA=/home/sskw/data/glaucoma
export TMPDATA=/dev/shm/sskw_glaucoma

mkdir -p $PROJECT/logs/gleam_multiseed
mkdir -p $TMPDATA/outputs

run_exp () {
  GPU=$1
  NAME=$2
  SEED=$3
  BATCH=$4
  shift 4

  echo "Launching $NAME seed=$SEED GPU=$GPU modalities=$@"

  CUDA_VISIBLE_DEVICES=$GPU python $PROJECT/src/train_gleam_classifier.py \
    --manifest $PROJECT/manifests/gleam_manifest_labeled.csv \
    --modalities "$@" \
    --backbone resnet18 \
    --img-size 224 \
    --batch-size $BATCH \
    --epochs 30 \
    --workers 4 \
    --seed $SEED \
    --amp \
    --output $TMPDATA/outputs/$NAME \
    > $PROJECT/logs/gleam_multiseed/$NAME.log 2>&1 &
}

# Run two additional seeds. Seed 42 is already your current baseline.
run_exp 0 gleam_vf_resnet18_seed2024 2024 32 vf
run_exp 1 gleam_slo_vf_resnet18_seed2024 2024 32 slo vf
run_exp 2 gleam_thickness_vf_resnet18_seed2024 2024 32 thickness vf
run_exp 3 gleam_full_resnet18_seed2024 2024 24 slo thickness vf

run_exp 4 gleam_vf_resnet18_seed2026 2026 32 vf
run_exp 5 gleam_slo_vf_resnet18_seed2026 2026 32 slo vf
run_exp 6 gleam_thickness_vf_resnet18_seed2026 2026 32 thickness vf
run_exp 7 gleam_full_resnet18_seed2026 2026 24 slo thickness vf

wait

for r in \
  gleam_vf_resnet18_seed2024 \
  gleam_slo_vf_resnet18_seed2024 \
  gleam_thickness_vf_resnet18_seed2024 \
  gleam_full_resnet18_seed2024 \
  gleam_vf_resnet18_seed2026 \
  gleam_slo_vf_resnet18_seed2026 \
  gleam_thickness_vf_resnet18_seed2026 \
  gleam_full_resnet18_seed2026
do
  mkdir -p $DATA/outputs/$r

  cp $TMPDATA/outputs/$r/metrics.json \
     $TMPDATA/outputs/$r/history.csv \
     $TMPDATA/outputs/$r/test_predictions.csv \
     $TMPDATA/outputs/$r/val_predictions.csv \
     $TMPDATA/outputs/$r/test_classification_report.txt \
     $TMPDATA/outputs/$r/val_classification_report.txt \
     $TMPDATA/outputs/$r/test_confusion_matrix.csv \
     $TMPDATA/outputs/$r/val_confusion_matrix.csv \
     $DATA/outputs/$r/
done

echo "Selected multiseed runs finished."
