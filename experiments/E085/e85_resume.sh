#!/bin/bash
# Run on either host after reboot. Each Python queue takes its own exclusive lock.
set -euo pipefail
cd "$(dirname "$0")/../../code/legacy_runs"
start() {
    local session=$1
    shift
    if tmux has-session -t "=$session" 2>/dev/null; then
        echo "$session already running"
    else
        tmux new-session -d -s "$session" -c "$PWD" "bash ../../experiments/E085/e85_run.sh $*"
        echo "$session started"
    fi
}
if [[ $PWD == /data1/* ]]; then
    # One collector owns the complete manifest and skips all published samples.
    if tmux has-session -t '=E85-A-fill' 2>/dev/null; then
        echo 'Legacy supplementary collector still active' >&2
        exit 1
    fi
    start E85-A A2data 0-55 e85_data.py A
    for i in 0 1 2; do
        seed=$((771+i))
        if ! tmux has-session -t "=E85-fit$seed" 2>/dev/null; then
            tmux new-session -d -s "E85-fit$seed" -c "$PWD" \
                "CUDA_VISIBLE_DEVICES=$i bash ../../experiments/E085/e85_run.sh fit$seed $((53+i)) e85_offline.py train $seed"
        fi
    done
    exit 0
fi
[[ $PWD == /data2/* ]]
start E84-A restore-E84A 94,95 ../../experiments/E084/e84_train.py A
start E85-D D 0-35 e85_data.py D
start E85-E E 36-83 e85_rl.py
start E85-eval eval 84-93 e85_eval.py
# Wait without holding a GPU, then share one of the D CPUs for GPU dispatch.
start E85-value value 0 ../../experiments/E085/e85_value.py
start E85-live live 0-93 ../../experiments/E085/e85_dispatch.py run
if ! tmux has-session -t '=E85-pull' 2>/dev/null; then
    tmux new-session -d -s E85-pull -c "$PWD" 'taskset -c 84 bash ../../experiments/E085/e85_pull.sh'
fi
