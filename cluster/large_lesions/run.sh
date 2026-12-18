#!/bin/bash
# usage: run.sh <gpu> <cpu-list> <arm>[,<arm>...]   e.g. run.sh 0 0-3 CE,EC
# Trains the arms of docs/67 section 13d in order (seeds 42, 43, 44), then evaluates each on validation.
cd /home/jovyan/work/nnunet_baseline_v1 || exit 1
G=$1; C=$2; ARMS=$3
export CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for ARM in ${ARMS//,/ }; do
  taskset -c "$C" venv/bin/python -W ignore dpt/large/code/train_large.py "$ARM" 42,43,44 || exit 1
  taskset -c "$C" venv/bin/python -W ignore dpt/large/code/eval_large.py val "$ARM" || exit 1
done
