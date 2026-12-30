#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../../code/e56"
case "$1" in P0|P1|refine) ;; *) exit 2 ;; esac
out=$(realpath ../../current/E*/e56_1000*/e87)/body_r030/followup_v1/"$1"
mkdir -p "$out"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' DM_SIM_SCRATCH=/dev/shm
py="$HOME/miniconda3/envs/dm_env_py311/bin/python"
exec >>"$out/batch.log" 2>&1
nice -n 8 "$py" -u e87_follow.py "$1" "$2"
nice -n 12 "$py" -u e87_follow_report.py "$1"
