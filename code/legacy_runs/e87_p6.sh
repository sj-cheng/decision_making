#!/bin/bash
set -eu
cd "$(dirname "$0")"
base=$(realpath ../../current/E*/e56_1000*)/e87/body_r030
env=dm_env_py311
if [[ "$base" == /data1/* ]]; then
 env=decision-making
 export PYTHONPATH=$base/parallel3/libs:$HOME/miniconda3/envs/$env/lib/decision-making-cu128
fi
export PATH=$HOME/miniconda3/envs/$env/bin:$PATH PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 DM_SIM_SCRATCH=/dev/shm PYTHONDONTWRITEBYTECODE=1
v=$base/parallel6
mkdir -p "$v/logs"
name=$1; export CUDA_VISIBLE_DEVICES="$2"; shift 2
exec 9>"$v/$name.lock"
flock -n 9
exec >>"$v/logs/$name.log" 2>&1
echo "$(date) $*"
if [[ $name == data || $name == checkdata* ]]; then
    export ATEN_CPU_CAPABILITY=avx2 MKL_ENABLE_INSTRUCTIONS=AVX2 OPENBLAS_CORETYPE=Haswell NUMBA_CPU_NAME=broadwell
    if [[ $base == /data2/* ]]; then
        export NPY_DISABLE_CPU_FEATURES=AVX512F,AVX512CD,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL
    fi
fi
exec nice -n 8 python -u "$@"
