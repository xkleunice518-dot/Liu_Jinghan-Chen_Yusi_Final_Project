#!/usr/bin/env bash
set -e

source ~/miniconda3/etc/profile.d/conda.sh
conda activate glaucoma
hash -r

export PROJECT=/home/sskw/glaucoma_project
export DATA=/home/sskw/data/glaucoma
export TMPDATA=/dev/shm/sskw_glaucoma

mkdir -p $PROJECT/logs/gleam_transfer
mkdir -p $TMPDATA/outputs

ENCODER=$DATA/outputs/airogs_resnet50_384_supervised/encoder_state.pt

echo "Python: $(which python)"
python -V
echo "Encoder: $ENCODER"
ls -lh $ENCODER

run_exp () {
  GPU=$1
  NAME=$2
  BATCH=$3
  INIT=$4
  shift 4

  echo "Launching $NAME on GPU $GPU; init=$INIT; modalities=$@"

  if [ "$INIT" = "airogs" ]; then
    CUDA_VISIBLE_DEVICES=$GPU python $PROJECT/src/train_gleam_transfer.py \
      --manifest $PROJECT/manifests/gleam_manifest_labeled.csv \
      --modalities "$@" \
      --backbone resnet50 \
      --img-size 384 \
      --batch-size $BATCH \
      --epochs 30 \
      --workers 4 \
      --amp \
      --init-slo-encoder $ENCODER \
      --output $TMPDATA/outputs/$NAME \
      > $PROJECT/logs/gleam_transfer/$NAME.log 2>&1 &
  else
    CUDA_VISIBLE_DEVICES=$GPU python $PROJECT/src/train_gleam_transfer.py \
      --manifest $PROJECT/manifests/gleam_manifest_labeled.csv \
      --modalities "$@" \
      --backbone resnet50 \
      --img-size 384 \
      --batch-size $BATCH \
      --epochs 30 \
      --workers 4 \
      --amp \
      --output $TMPDATA/outputs/$NAME \
      > $PROJECT/logs/gleam_transfer/$NAME.log 2>&1 &
  fi
}

# Random-init SLO ResNet50 baseline, needed for direct comparison.
run_exp 0 gleam_slo_resnet50_384_random 32 random slo

# AIROGS-pretrained SLO encoder.
run_exp 1 gleam_slo_resnet50_384_airogs 32 airogs slo
run_exp 2 gleam_slo_vf_resnet50_384_airogs 16 airogs slo vf
run_exp 3 gleam_full_resnet50_384_airogs 8 airogs slo thickness vf

wait

echo "All GLEAM transfer runs finished."

for r in \
  gleam_slo_resnet50_384_random \
  gleam_slo_resnet50_384_airogs \
  gleam_slo_vf_resnet50_384_airogs \
  gleam_full_resnet50_384_airogs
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

echo "Copied small transfer result files back to $DATA/outputs."
df -hT /
