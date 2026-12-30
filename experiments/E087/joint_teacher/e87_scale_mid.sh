#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../../code/legacy_runs"
out=$(python3 ../../experiments/E087/locations.py joint_teacher)
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1 DM_SIM_SCRATCH=/dev/shm CUDA_VISIBLE_DEVICES=''
exec nice -n 11 "$HOME/miniconda3/envs/dm_env_py311/bin/python" -u e87_scale_mid.py >>"$out/mid.log" 2>&1
