#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../code/legacy_runs"
export CUDA_VISIBLE_DEVICES=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PATH=/home/sjc/miniconda3/envs/dm_env_py311/bin:$PATH
cores=$1
shift
if [[ ${1:-} == experiments/*.py && -f "../../$1" ]]; then
    set -- "../../$1" "${@:2}"
fi
if [[ ${1:-} =~ ^e79_[[:alnum:]_]+\.py$ && -f "../../experiments/E079/$1" ]]; then
    set -- "../../experiments/E079/$1" "${@:2}"
fi
exec taskset -c "$cores" python -u "$@"
