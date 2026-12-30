"""Collect the first complete generation crossing each budget. Validation only, same host for all six."""
import json,subprocess,shlex,time,os,sys,math
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from collections import deque,Counter
from pathlib import Path
from unittest.mock import patch
import multiprocessing as mp
import random
import torch

# Older modules still read their source lists relative to the runtime directory.
_CODE = Path(__file__).resolve().parents[3] / "code/legacy_runs"
sys.path.insert(1, str(_CODE))
if __name__ == "__main__":
    os.chdir(_CODE)

from e87_r_cpu import usage,apply
import e87_ext_validation as ev
from e87_ext_roll import ROOT,PREV,resolve,sha,read,write

REMOTE=ROOT.as_posix().replace('/data2/','/data1/',1)
HOST=os.environ.get("DM_TITAN_HOST", "dm-titan")
SSH=['ssh','-oBatchMode=yes','-oStrictHostKeyChecking=yes','-oUserKnownHostsFile='+str(Path.home()/'.ssh/e80_known_hosts'),'-oConnectTimeout=8']
ARMS=['A'+str(i) for i in range(1,7)]
MILESTONES=(10000,30000,100000)
def pull():
    # All progress and policy files are atomically published by their producers.
    args=['rsync','-a','--exclude=*.tmp','--exclude=*.writing','--include=*/','--include=*.json','--include=policy_*.pt','--exclude=*','-e',shlex.join(SSH)]
    subprocess.run(args+[HOST+':'+REMOTE+'/A[1-6]',str(ROOT)+'/'],check=True,timeout=100)
    (ROOT/'titan').mkdir(exist_ok=True)
    subprocess.run(['rsync','-a','-e',shlex.join(SSH),HOST+':'+REMOTE+'/validation/A7/',str(ROOT/'titan')+'/',
                    '--exclude=P1-local-disc-common-v1'],check=True,timeout=65)
    data={}
    for a in ARMS:
        path=ROOT/a/'771'
        if (path/'collect.json').exists():
            data[a]=[read(path/'collect.json'),read(path/'fit.json') if (path/'fit.json').exists() else None]
    write(ROOT/'titan'/'snapshot.json',dict(time=time.time(),status=data))

def compare(target,arms):
    ev.FOLDER=ROOT/'validation'/str(target)
    folder=ev.FOLDER
    folder.mkdir(exist_ok=True,parents=True)
    val=[resolve(c) for c in read(PREV/'schedule.json')[:50]]
    assert len({c['map_hash'] for c in val})==5
    jobs=[(a,k) for k in val for a in arms]
    random.Random(870912).shuffle(jobs)
    q=deque(jobs)
    results={a:[] for a in arms}
    limit=32
    prev=usage()
    last=time.time()
    n=len(os.sched_getaffinity(0))
    def status(phase):
        write(folder/'progress.json',dict(phase=phase,total=len(jobs),done=sum(map(len,results.values())),time=time.time(),arms=arms))
    status('evaluating')
    with patch.object(ev.b2.lidar,'raycast_lidar',ev.b2.fast_scan),ProcessPoolExecutor(80,mp_context=mp.get_context('fork')) as pool:
        live=set()
        while q or live:
            while q and len(live)<limit:
                live.add(pool.submit(ev.test,q.popleft()))
            done,live=wait(live,timeout=2,return_when=FIRST_COMPLETED)
            for f in done:
                r=f.result()
                results[r['arm']].append(r)
            if time.time()-last>3:
                cur=usage()
                load=1-(cur[1]-prev[1])/(cur[0]-prev[0])
                limit=max(2,min(80,limit+min(4,round((.96-load)*n))))
                for i in pool._processes:
                    try:os.sched_setaffinity(i,set(sorted(os.sched_getaffinity(0))[:limit if len(live)>limit else n]))
                    except ProcessLookupError:pass
                prev=cur
                last=time.time()
                status('evaluating')
    scores={}
    for a,rows in results.items():
        assert len(rows)==len({r['case'] for r in rows})==50
        scores[a]={k:sum(r[k] for r in rows) for k in ['first','double','clean','veto','cycles']}
    write(folder/'scores.json',scores)
    status('complete')

def candidates(step):
    names=[]
    for a in ARMS:
        path=ROOT/a/'771'
        for p in sorted((path/'ready').glob('*.json')):
            info=read(p)
            if info['steps']>=step:
                idx=info['batch']+1
                f=path/f'policy_{idx:05}.pt'
                if f.exists():
                    model=torch.load(f,weights_only=True,map_location='cpu')
                    assert model['arm']==a and model['seed']==771 and model['steps']==info['steps']
                    names.append(f'{a}_771_{idx:05}')
                break
    return names

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    while True:
        try:
            pull()
        except (subprocess.SubprocessError,OSError) as exc:
            print(time.ctime(),exc)
            time.sleep(90)
            continue
        if read(ROOT/'safety/progress.json')['phase']=='complete':
            for step in MILESTONES:
                if (ROOT/'validation'/str(step)/'scores.json').exists():continue
                names=candidates(step)
                if len(names)==len(ARMS):
                    print(time.ctime(),'paired evaluation',step,names)
                    compare(step,names)
                break
            else:
                break
        time.sleep(90)
