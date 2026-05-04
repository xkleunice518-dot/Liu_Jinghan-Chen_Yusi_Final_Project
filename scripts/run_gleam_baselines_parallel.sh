#!/usr/bin/env bash
set -e

source ~/miniconda3/etc/profile.d/conda.sh
conda activate glaucoma
hash -r

export PROJECT=/home/sskw/glaucoma_project
export DATA=/home/sskw/data/glaucoma
export TMPDATA=/dev/shm/sskw_glaucoma

mkdir -p $PROJECT/logs/gleam_baselines
mkdir -p $TMPDATA/outputs

echo "Python: $(which python)"
python -V

run_exp () {
  GPU=$1
  NAME=$2
  BATCH=$3
  shift 3

  echo "Launching $NAME on GPU $GPU with modalities: $@"

  CUDA_VISIBLE_DEVICES=$GPU python $PROJECT/src/train_gleam_classifier.py \
    --manifest $PROJECT/manifests/gleam_manifest_labeled.csv \
    --modalities "$@" \
    --backbone resnet18 \
    --img-size 224 \
    --batch-size $BATCH \
    --epochs 30 \
    --workers 4 \
    --amp \
    --output $TMPDATA/outputs/$NAME \
    > $PROJECT/logs/gleam_baselines/$NAME.log 2>&1 &
}

run_exp 0 gleam_slo_resnet18 64 slo
run_exp 1 gleam_thickness_resnet18 32 thickness
run_exp 2 gleam_vf_resnet18 32 vf
run_exp 3 gleam_slo_thickness_resnet18 32 slo thickness
run_exp 4 gleam_slo_vf_resnet18 32 slo vf
run_exp 5 gleam_thickness_vf_resnet18 32 thickness vf
run_exp 6 gleam_full_resnet18 24 slo thickness vf

wait

echo "All baseline runs finished."

for r in \
  gleam_slo_resnet18 \
  gleam_thickness_resnet18 \
  gleam_vf_resnet18 \
  gleam_slo_thickness_resnet18 \
  gleam_slo_vf_resnet18 \
  gleam_thickness_vf_resnet18 \
  gleam_full_resnet18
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
