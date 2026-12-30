#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../../code/legacy_runs"
root=$(python3 ../../experiments/E087/locations.py point --historical)
test "${root:0:7}" = /data2/
exec >>"$root/logs/merge.log" 2>&1
until test -s "$root/report.json"; do sleep 60; done
# Fetch just the final verified aggregates and paired outcomes from the other owner.
for i in {1..144};do
 if ssh -oBatchMode=yes -oStrictHostKeyChecking=yes -oUserKnownHostsFile="$HOME/.ssh/e80_known_hosts" -oConnectTimeout=15 "${DM_TITAN_HOST:-dm-titan}" "test -s '${root/data2/data1}/report.json' && cat '${root/data2/data1}/report.json'" >"$root/titan.tmp"; then
    mv "$root/titan.tmp" "$root/titan.json"
    exec "$HOME/miniconda3/envs/dm_env_py311/bin/python" ../../experiments/E087/point/e87_audit.py merge <"$root/titan.json"
 fi
 sleep 300
done
exit 1
