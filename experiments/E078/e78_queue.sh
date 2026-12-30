#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../code/e56"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
out=../../current/E系列实验输出/e56_1000_cruise/e78_zero_comm/learned_hmcts32
while [[ ! -s "$out/audit.json" ]]; do sleep 10; done
if [[ $3 != now ]]; then
    while tmux list-windows -t train -F '#{window_name}' | grep -Fxq "$3"; do sleep 30; done
fi
exec taskset -c "$1" /home/sjc/miniconda3/envs/dm_env_py311/bin/python -u ../../experiments/E078/e78_zero_comm.py "$2"
