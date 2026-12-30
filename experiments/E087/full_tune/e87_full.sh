#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../../code/e56"
out=$(realpath ../../current/E*/e56_1000*/e87)/body_r030/full_tune_v1
mkdir -p "$out"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1 DM_SIM_SCRATCH=/dev/shm
py="$HOME/miniconda3/envs/dm_env_py311/bin/python"
case "$1" in
 data) CUDA_VISIBLE_DEVICES='' exec nice -n 9 "$py" -u e87_full_data.py >>"$out/data.log" 2>&1 ;;
 train) CUDA_VISIBLE_DEVICES="${2:-0}" exec nice -n 9 "$py" -u e87_full_train.py >>"$out/train.log" 2>&1 ;;
 eval) CUDA_VISIBLE_DEVICES='' exec nice -n 9 "$py" -u e87_full_eval.py >>"$out/eval.log" 2>&1 ;;
 *) exit 2 ;;
esac
