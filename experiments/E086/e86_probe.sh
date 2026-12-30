#!/bin/bash
set -eu
cd "$(dirname "$(realpath -- "$0")")/../../code/legacy_runs"
[[ $PWD == /data1/* ]]
env=$HOME/miniconda3/envs/decision-making
export PATH=$env/bin:$PATH PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1 DM_SIM_SCRATCH=/dev/shm
export E85_FAST_CPU=1 CUDA_VISIBLE_DEVICES=${GPU:-0} PYTHONPATH=$env/lib/decision-making-cu128
if [[ ${1:-} == experiments/*.py && -f "../../$1" ]]; then
    set -- "../../$1" "${@:2}"
fi
if [[ ${1:-} =~ ^e86_[[:alnum:]_]+\.py$ && -f "../../experiments/E086/$1" ]]; then
    set -- "../../experiments/E086/$1" "${@:2}"
fi
exec python -u "$@"
