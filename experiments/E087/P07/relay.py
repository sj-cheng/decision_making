"""Stream committed P07 cases to TITAN for independent replay and collect per-case diagnostics."""
import fcntl
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time
import traceback

root=Path(__file__).resolve().parent.parent
remote=str(root).replace('/data2/','/data1/',1)
audit=root/'analysis'
out=audit/'batches'
target=audit/'progress.json'
digest=lambda data:hashlib.sha256(data).hexdigest()
version=digest((root/'meta/plan.json').read_bytes())
worker=digest((root/'post/review.py').read_bytes())
plan=json.loads((root/'meta/plan.json').read_bytes())
expected={(a,c) for a,v in plan['assignment'].items() for c in v}
command=['ssh','-oBatchMode=yes','-oStrictHostKeyChecking=yes','-oConnectTimeout=8',
         '-oUserKnownHostsFile='+str(Path.home()/'.ssh/e80_known_hosts'),sys.argv[1],
         'cd '+shlex.quote(remote)+' && export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 '
         'NUMBA_NUM_THREADS=1 NUMBA_CACHE_DIR="$PWD/cache/titan" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 '
         '&& exec "$HOME/miniconda3/envs/decision-making/bin/python" post/review.py']


def save(path,obj):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,allow_nan=False)+'\n')
    tmp.replace(path)


def process(batch):
    raw=bytearray()
    expected_hashes=[]
    for a,c in batch:
        d=root/'eval'/a/c
        x=(d/'run.json').read_bytes()
        y=(d/'motion.npz').read_bytes()
        raw.extend(f'{len(x)} {len(y)}\n'.encode())
        raw.extend(x)
        raw.extend(y)
        expected_hashes.append((a,c,digest(x),digest(y)))
    p=subprocess.run(command,input=raw,stdout=subprocess.PIPE,check=True,timeout=420)
    result=json.loads(p.stdout)
    assert result['revision']==version and result['review']==worker
    assert [(r['arm'],r['case'],r['run_sha'],r['motion_sha']) for r in result['rows']]==expected_hashes
    return result


def main():
    out.mkdir(exist_ok=True,parents=True)
    lock=(root/'logs/relay.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    completed=set()
    n=0
    for f in sorted(out.glob('*.json')):
        data=json.loads(f.read_bytes())
        assert data['revision']==version and data['review']==worker
        for row in data['rows']:
            key=(row['arm'],row['case'])
            assert key not in completed and key in expected
            completed.add(key)
        n+=1
    failures=0
    while completed!=expected:
        progress=json.loads((root/'meta/main-progress.json').read_bytes())
        count=progress['completed']
        if count==len(completed) or (n and count-len(completed)<48 and progress['state']=='running'):
            time.sleep(10)
            continue
        ready={(a,d.name) for a in plan['arms'] for d in (root/'eval'/a).glob('e87p4d*')
               if d.is_dir() and (a,d.name) not in completed}
        assert ready<=expected
        batch=sorted(ready)[:80]
        if not batch:
            if progress['state']=='failed':
                raise RuntimeError('Incomplete production queue')
            time.sleep(5)
            continue
        def status(state):
            save(target,dict(state=state,time=time.time(),host='titan',revision=version,
                             completed=len(completed),total=len(expected),failures=failures,batches=n))
        status('reviewing')
        try:
            rows=process(batch)
        except Exception:
            traceback.print_exc()
            failures+=1
            status('retrying')
            if failures>=6:
                raise
            time.sleep(25)
            continue
        save(out/f'{n:04}.json',rows)
        completed.update(batch)
        n+=1
        failures=0
        status('complete' if completed==expected else 'running')
        print(time.ctime(),n,'verified',len(completed),flush=True)


if __name__=='__main__':
    main()
