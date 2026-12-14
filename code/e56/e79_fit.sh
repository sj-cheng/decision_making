#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=../../current/E系列实验输出/e56_1000_cruise/e79/learned_hmcts32
for phase in archive expanded; do
    if [[ $phase == expanded ]]; then
        until [[ -s $out/branches_done.json ]]; do sleep 45; done
    fi
    bash e79_run.sh "$((100+$1))" e79_value.py "$phase" "$1" 3
done
