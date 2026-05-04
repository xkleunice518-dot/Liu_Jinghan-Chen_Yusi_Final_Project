#!/usr/bin/env bash
set -e

source ~/miniconda3/etc/profile.d/conda.sh
conda activate glaucoma
hash -r

export PROJECT=/home/sskw/glaucoma_project
export DATA=/home/sskw/data/glaucoma
export TMPDATA=/dev/shm/sskw_glaucoma

mkdir -p $PROJECT/logs/gleam_highres
mkdir -p $TMPDATA/outputs

echo "Python: $(which python)"
python -V

run_exp () {
  GPU=$1
  NAME=$2
  BACKBONE=$3
  IMGSIZE=$4
  BATCH=$5
  shift 5

  echo "Launching $NAME on GPU $GPU, backbone=$BACKBONE, img=$IMGSIZE, modalities=$@"

  CUDA_VISIBLE_DEVICES=$GPU python $PROJECT/src/train_gleam_classifier.py \
    --manifest $PROJECT/manifests/gleam_manifest_labeled.csv \
    --modalities "$@" \
    --backbone $BACKBONE \
    --img-size $IMGSIZE \
    --batch-size $BATCH \
    --epochs 30 \
    --workers 4 \
    --amp \
    --output $TMPDATA/outputs/$NAME \
    > $PROJECT/logs/gleam_highres/$NAME.log 2>&1 &
}

run_exp 0 gleam_vf_resnet50_384 resnet50 384 24 vf
run_exp 1 gleam_slo_vf_resnet50_384 resnet50 384 16 slo vf
run_exp 2 gleam_thickness_vf_resnet50_384 resnet50 384 12 thickness vf
run_exp 3 gleam_full_resnet50_384 resnet50 384 8 slo thickness vf

run_exp 4 gleam_thickness_vf_convnext_tiny_384 convnext_tiny 384 8 thickness vf
run_exp 5 gleam_full_convnext_tiny_384 convnext_tiny 384 6 slo thickness vf

wait

echo "All high-resolution sensitivity runs finished."

for r in \
  gleam_vf_resnet50_384 \
  gleam_slo_vf_resnet50_384 \
  gleam_thickness_vf_resnet50_384 \
  gleam_full_resnet50_384 \
  gleam_thickness_vf_convnext_tiny_384 \
  gleam_full_convnext_tiny_384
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

echo "Copied small result files back to $DATA/outputs."
df -hT /
