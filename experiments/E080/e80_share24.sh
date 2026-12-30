#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath -- "$0")")/../../code/legacy_runs"
T="${DM_TITAN_HOST:-dm-titan}"
D=/data1/sjc/decision_making
local_out=$(python3 experiment_paths.py E080 --historical)
sub=${local_out#"$(cd ../.. && pwd -P)/"}
V=$D/$sub/E
R=$local_out/E
S="ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$HOME/.ssh/e80_known_hosts -o ConnectTimeout=10 -o ServerAliveInterval=30"
if [[ $1 == send ]]; then
  rsync -ac -e "$S" e80_split24.py "$T:$D/code/e56/"
  rsync -ac -e "$S" "$R/split24.json" "$T:$V/"
  rsync -ac -e "$S" "$R"/checkpoints/E{9,10,11,12}_77{1,2,3}_24.pt "$T:$V/checkpoints/"
  $S "$T" "tmux has-session -t =split24 2>/dev/null || tmux new-session -d -s split24 'cd $D && OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 ~/miniconda3/envs/decision-making/bin/python -u code/e56/e80_split24.py peer >>$V/../logs/split24.log 2>&1'"
fi
$S "$T" "cd $V && while ! test -f peerSplit24.json; do sleep 10; done; cat peerSplit24.json" > "$R/peerSplit24.tmp"
cd "$R"
python - <<'PY' > split24.files
import json
expected={f'results/E{i}_{s}/{c}.json' for i in range(9,13) for s in (771,772,773) for c in json.load(open('split24.json'))['peer']}
assert len(expected)==816 and expected==set(json.load(open('peerSplit24.tmp')))
print(*sorted(expected),sep='\n')
PY
rsync -az --ignore-existing --files-from=split24.files -e "$S" "$T:$V/" ./
python - <<'PY'
import json,hashlib,pathlib
for name,h in json.load(open('peerSplit24.tmp')).items():
    assert hashlib.sha256(pathlib.Path(name).read_bytes()).hexdigest()==h,name
pathlib.Path('peerSplit24.tmp').replace('verifiedSplit24.json')
print('verified 816 secondary evaluations')
PY
