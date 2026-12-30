#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../../code/legacy_runs"
out=$(python3 ../../experiments/E087/locations.py joint_teacher)
mkdir -p "$out"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1 DM_SIM_SCRATCH=/dev/shm
py="$HOME/miniconda3/envs/dm_env_py311/bin/python"
case "$1" in
 maps) CUDA_VISIBLE_DEVICES='' exec nice -n 9 "$py" -u e87_scale_maps.py >>"$out/maps.log" 2>&1 ;;
 collect) CUDA_VISIBLE_DEVICES='' exec nice -n 9 "$py" -u e87_scale_collect.py --workers "${2:-72}" >>"$out/collect.log" 2>&1 ;;
 train) CUDA_VISIBLE_DEVICES="${2:-1}" exec nice -n 8 "$py" -u e87_scale_train.py >>"$out/train.log" 2>&1 ;;
 eval) CUDA_VISIBLE_DEVICES='' exec nice -n 9 "$py" -u e87_scale_eval.py >>"$out/eval.log" 2>&1 ;;
 *) exit 2 ;;
esac
