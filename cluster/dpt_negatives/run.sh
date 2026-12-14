#!/bin/bash
# usage: run.sh <gpu> <cpu-list> <train_arms.py args>
cd /home/jovyan/work/nnunet_baseline_v1 || exit 1
G=$1; C=$2; shift 2
export CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c "$C" venv/bin/python -W ignore dpt/e1/code/train_arms.py \
  --tisage dpt/tisage \
  --weights /home/jovyan/work/.torch/hub/checkpoints/dinov2_vitb14_pretrain.pth \
  --case-map work/nnUNet_raw/Dataset702_nnUNetBaselineFull/case_map.json \
  --splits frozen/tisage_clinical_v8_results/splits/pad_ufes_valid_splits.csv \
  --exclusions dpt/e1/code/review_exclusions.json \
  --crops dpt/e1 "$@"
