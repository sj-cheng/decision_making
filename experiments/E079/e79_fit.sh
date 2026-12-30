#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../code/legacy_runs"
out=$(python3 experiment_paths.py E079)
for phase in archive expanded; do
    if [[ $phase == expanded ]]; then
        until [[ -s $out/branches_done.json ]]; do sleep 45; done
    fi
    bash ../../experiments/E079/e79_run.sh "$((100+$1))" ../../experiments/E079/e79_value.py "$phase" "$1" 3
done
