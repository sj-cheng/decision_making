#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath -- "$0")")/../../code/legacy_runs"
unset CUDA_VISIBLE_DEVICES
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PATH=/home/sjc/miniconda3/envs/dm_env_py311/bin:$PATH
cores=$1
shift
if [[ ${1:-} == experiments/*.py && -f "../../$1" ]]; then
    set -- "../../$1" "${@:2}"
fi
if [[ ${1:-} =~ ^e(8[0-4])_[[:alnum:]_]+\.py$ ]]; then
    script="../../experiments/E0${BASH_REMATCH[1]}/$1"
    if [[ -f "$script" ]]; then set -- "$script" "${@:2}"; fi
fi
exec taskset -c "$cores" python -u "$@"
