#!/bin/bash
set -eu
cd /data1/sjc/decision_making/code/e56
env=$HOME/miniconda3/envs/decision-making
export PATH=$env/bin:$PATH PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1 DM_SIM_SCRATCH=/dev/shm
export E85_FAST_CPU=1 CUDA_VISIBLE_DEVICES=${GPU:-0} PYTHONPATH=$env/lib/decision-making-cu128
exec python -u "$@"
