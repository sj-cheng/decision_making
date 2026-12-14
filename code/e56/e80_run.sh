#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset CUDA_VISIBLE_DEVICES
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PATH=/home/sjc/miniconda3/envs/dm_env_py311/bin:$PATH
cores=$1
shift
exec taskset -c "$cores" python -u "$@"
