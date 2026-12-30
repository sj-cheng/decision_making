#!/bin/bash
# Launch after the first dev runner or resume any stage after interruption.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' DM_SIM_SCRATCH=/dev/shm
PY="$HOME/miniconda3/envs/dm_env_py311/bin/python"
X=$(realpath ../../current/E*/e56_1000*/e87/body_r030/parallel6/external)
exec 9>"$X/queue.lock"
flock -n 9
printf '%s\n' "$$" > "$X/queue.pid"
stage=dev
state() {
    printf '{"time":%s,"pid":%s,"stage":"%s","state":"%s","exit_code":%s}\n' "$(date +%s)" "$$" "$stage" "$1" "$2" >"$X/queue.json.tmp"
    mv "$X/queue.json.tmp" "$X/queue.json"
    printf '%s %s %s %s\n' "$(date -Iseconds)" "$stage" "$1" "$2"
}
finish() {
    local code=$?
    if (( code != 0 )); then state failed "$code"; else state complete 0; fi
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
state waiting_for_dev null
flock "$X/run.lock" true
run_stage() {
    stage=$1
    state running null
    if [[ ! -s "$X/$stage/scores.json" ]]; then
        "$PY" -u e87_p6_ext.py "$@" --workers 10 >>"$X/$stage.log" 2>&1
    fi
    "$PY" - "$X/$stage" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
def read(name):
    return json.loads((root/(name+'.json')).read_bytes())
counts=read('plan')['counts']
progress=read('progress')
scores=read('scores')
assert scores==progress['scores']
assert {g:d['games'] for g,d in scores.items()}==counts
assert progress['completed']==progress['total']==sum(counts.values())
print(root.name,progress['completed'],'verified')
PY
    state verified 0
}
run_stage dev development A5F16 A5F64 A1C A2C A4M
run_stage repair development A5R
run_stage holdout holdout A5R A1C A2C A4M --seeds 771 772 773
stage=all
