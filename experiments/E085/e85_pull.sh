#!/bin/bash
# One bulk transfer after all three seeds finish. The waiting loop runs on Titan.
set -euo pipefail
cd "$(dirname "$(realpath -- "$0")")/../../code/legacy_runs"
[[ $PWD == /data2/* ]]
root=$(python3 experiment_paths.py E085 --historical)
cd "$root"
exec 9>pull.lock
flock -n 9
exec >>logs/pull.log 2>&1
peer="${DM_TITAN_HOST:-dm-titan}"
opts=(-oBatchMode=yes -oStrictHostKeyChecking=yes -oUserKnownHostsFile="$HOME/.ssh/e80_known_hosts" -oConnectTimeout=15 -oServerAliveInterval=60 -oServerAliveCountMax=3)
for g in A2 A4 A5 A6 A3; do
    if [[ -d $g ]]; then
        for s in 771 772 773;do test -s "$g/$s.pt" && test -s "$g/$s.done.json" || exit 1;done
        continue
    fi
    tmp=$(mktemp -d "$root/.pull-XXXXXX")
    echo "$(date) waiting $g"
    until ssh "${opts[@]}" "$peer" "cd '${root/data2/data1}' || exit 1
        for s in 771 772 773;do
            until test -s $g/\$s.done.json && test -s $g/\$s.pt;do sleep 60;done
        done
        sha256sum $g/*.pt $g/*.done.json" >"$tmp/manifest" &&
        [[ $(wc -l <"$tmp/manifest") -eq 6 ]] &&
        scp -q -r "${opts[@]}" "$peer:${root/data2/data1}/$g" "$tmp/" &&
        (cd "$tmp" && sha256sum --check --strict manifest); do
        echo "$(date) retry $g"
        sleep 180
    done
    mv -T "$tmp/$g" "$g"
    mv "$tmp/manifest" "logs/$g.sha256"
    rmdir "$tmp"
    echo "$(date) ready $g"
done
