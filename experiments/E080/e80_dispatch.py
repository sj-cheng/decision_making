"""Leader-side remote evaluation. D tasks ordered from the tail, never overwrite local results."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess as sp
import tempfile
import sys

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

from e80_peer import OUT,CASES,digest

def receive(key,r,case,signature):
    arm,name=key
    if (r['arm'],r['case'],r['layout'])!=(arm,name,case['layout']):
        raise ValueError(key)
    if not (0<r['cycles']<=80 and len(r['latency'])==2*r['cycles'] and r['captures'] in (0,1,2)
            and len(r['views'])==r['cycles'] and 0<=r['first']<=r['double']<=80
            and all(t>=0 and math.isfinite(t) for t in r['latency'])):
        raise ValueError(key)
    dest=OUT/'results'/arm/(name+'.json')
    dest.parent.mkdir(exist_ok=True,parents=True)
    r.update(host='secondary',package=signature)
    with tempfile.NamedTemporaryFile(mode='w',dir=dest.parent,delete=False) as fp:
        json.dump(r,fp,allow_nan=False)
    try:
        os.link(fp.name,dest)
    except FileExistsError:
        return False
    finally:os.unlink(fp.name)
    return True


def dispatch(args):
    cs=json.loads((CASES/'cases.json').read_text())
    names={c['case']:c for c in cs}
    arms=[f'{k}_{s}' for s in (771,772,773) for k in ('control','gate','attention','temporal','dual','drop','predict')]
    signature=digest(Path(args.bundle)/'peer.json')
    command=['ssh','-o','BatchMode=yes','-o','ServerAliveInterval=20','-o','ServerAliveCountMax=3',
             '-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+args.known_hosts,args.host,
             'cd /data1/sjc/decision_making && source ~/miniconda3/etc/profile.d/conda.sh && conda activate decision-making && export PYTHONNOUSERSITE=1 '
             'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 && '
             'exec nice -n 5 python -u code/e56/e80_peer.py serve '+str(args.workers)]
    tasks=[(arm,c['case']) for c in cs for arm in arms]
    def exists(key):return (OUT/'results'/key[0]/(key[1]+'.json')).exists()
    low=0
    active=set()
    with sp.Popen(command,stdin=sp.PIPE,stdout=sp.PIPE,text=True,bufsize=1) as p:
        if json.loads(p.stdout.readline())!={'ready':signature}:raise ValueError('package mismatch')
        def offer():
            nonlocal low
            while low<len(tasks) and exists(tasks[low]):low+=1
            while len(tasks)>low+max(300,6*args.workers):
                key=tasks.pop()
                if exists(key):continue
                active.add(key)
                print(json.dumps(key),file=p.stdin,flush=True)
                return
            print('null',file=p.stdin,flush=True)
        for _ in range(args.workers):offer()
        print('ready',len(active),'workers',flush=True)
        while active:
            result=json.loads(p.stdout.readline())
            key=tuple(result['key'])
            active.remove(key)
            added=receive(key,result['row'],names[key[1]],signature)
            print('saved' if added else 'duplicate',*key,flush=True)
            offer()
        p.stdin.close()
        if p.wait():raise RuntimeError('SSH disconnected')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('host')
    parser.add_argument('bundle')
    parser.add_argument('--workers',type=int,required=True)
    parser.add_argument('--known-hosts',default=str(Path.home()/'.ssh/e80_known_hosts'))
    args=parser.parse_args()
    if args.workers<1:parser.error('positive worker count required')
    with (OUT/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dispatch(args)
        (OUT/'dispatch_done.json').write_text('{"finished":true}\n')
