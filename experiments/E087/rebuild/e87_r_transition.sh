#!/bin/bash
set -eu
cd "$(dirname "$0")/../../../code/legacy_runs"
out=$(python3 ../../experiments/E087/locations.py rebuild_trial --historical)
host=main; n=88
if [[ $out == /data1/* ]];then host=titan; n=50; fi
while tmux has-session -t '=e87Rcollect' 2>/dev/null || ! grep -q '"initial": false' "$out/${host}_queue.json"; do sleep 3; done
exec bash ../../experiments/E087/rebuild_trial/e87_r.sh collect e87_r_speed.py "$n"
