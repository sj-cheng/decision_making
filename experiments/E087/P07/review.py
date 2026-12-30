"""TITAN postprocessing. Only recorded trajectories enter this worker, no re-planning."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

root=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(root/'snapshot/code/e56'),str(root/'snapshot/experiments/E087/P07')]
from e87_body_replay import load_run
from e87_body_motion import clearance
from comm_plan import LINKS, channel

digest=lambda data:hashlib.sha256(data).hexdigest()
revision=digest((root/'meta/plan.json').read_bytes())
plan=json.loads((root/'meta/plan.json').read_bytes())
cases={c['case']:c for c in json.loads((root/'inputs/panel.json').read_bytes())}


def radio(c, name, cycles, link):
    hz=LINKS[name][0]
    assert link['packets']==2*hz*cycles and link['bytes_sent']==link['packets']*71
    # Independent reconstruction at planner read times, from original send ticks.
    timelines=[channel(c,i,name) for i in (1,0)]
    observed=[]
    for tick in range(10,10*cycles,10):
        for packets in timelines:
            send=max((sent for sent,at in packets if at is not None and at<=tick),default=-1000)
            observed.append(tick-send if tick-send<=40 else None)
    assert observed==link['age_ticks']
    assert observed.count(None)==link['missing']
    assert sum(t<10*cycles and at is None for side in timelines for t,at in side)==link['dropped']


def gaps(g):
    return dict(static=min(g['static'][x] for x in ('P0','P1')), peer=g['pairs']['P0-P1'],
                opponent=min(v for k,v in g['pairs'].items() if k.startswith('E') and '-P' in k))


def inspect(source):
    run=source/'run.json'
    trace=source/'motion.npz'
    obj=json.loads(run.read_bytes())
    s,logs=obj['summary'],obj['logs']
    arm=s['arm']
    case=s['case']
    c=cases[case]
    assert s['revision']==revision and s['world_sha256']==c['sha'] and s['map_hash']==c['map_hash']
    assert s['seed']==771 and s['case_seed']==c['seed'] and s['host']==plan['assignment'][arm][case]
    assert s['line']==plan['arms'][arm]['line'] and s['protocol']==plan['protocol']
    with redirect_stdout(sys.stderr):
        load_run(source)
    with np.load(trace,allow_pickle=False) as f:
        h,boxes=f['history'],f['boxes']
    init=json.loads((root/'inputs/worlds'/(case+'.json')).read_bytes())['worlds'][0]['initial']
    np.testing.assert_allclose(h[0,:,0].ravel(),init[:8],rtol=0,atol=1e-9)
    start=gaps(clearance([h[:1,j] for j in range(4)],boxes))
    worst=gaps(s['gaps'])
    v=Counter(k for row in logs for k in row['vetoed'])
    assert v==s['vetoes'] and len(logs)==s['cycles']
    veto=v['P0']+v['P1']
    peer=sum('P'+str(1-i) in row['conflicts'].get('P'+str(i),{}) for i in (0,1) for row in logs)
    caps=len(s['events'])
    assert caps==2 or len(logs)==80
    clean=int(caps==2 and veto==0)
    link=s['link']
    if s['line']=='communication':
        radio(c,plan['arms'][arm]['link'],len(logs),link)
    else:
        assert link['bytes_sent']==710*len(logs)
    local=[row['local'][p] for row in logs for p in ('P0','P1')]
    record=dict(arm=arm,case=case,line=s['line'],cycles=len(logs),first=int(caps>0),double=int(caps==2),
                double_s=s['events'][-1]['time'] if caps==2 else 80,clean=clean,veto=veto,peer_veto=peer,
                clean20=clean*int(min(worst.values())>=.02),start=start,worst=worst,
                new_low20=int(min(start.values())>=.02>min(worst.values())),
                reserve=sum(x['choice']=='reserve' for x in local),missing=link.get('missing',0),
                slots=2*(len(logs)-1),bytes_sent=link['bytes_sent'],dropped=link.get('dropped',0),
                mapping=Counter(x['ppo']['mapping'] for x in local if 'ppo' in x),
                substituted=sum(bool(x.get('substituted')) for x in local),
                run_sha=digest(run.read_bytes()),motion_sha=digest(trace.read_bytes()))
    return record


def receive():
    data=sys.stdin.buffer
    with TemporaryDirectory(dir='/dev/shm',prefix='p07-inspect-') as tmp:
        dirs=[]
        for line in iter(data.readline,b''):
            sz1,sz2=map(int,line.split())
            assert 0<sz1<100000000 and 0<sz2<100000000
            folder=Path(tmp)/str(len(dirs))
            folder.mkdir()
            for n,name in ((sz1,'run.json'),(sz2,'motion.npz')):
                raw=data.read(n)
                assert len(raw)==n
                (folder/name).write_bytes(raw)
            dirs.append(folder)
        assert dirs
        with ProcessPoolExecutor(min(32,len(dirs)),mp_context=multiprocessing.get_context('fork')) as pool:
            results=list(pool.map(inspect,dirs))
        print(json.dumps(dict(revision=revision,review=digest(Path(__file__).read_bytes()),rows=results),
                         allow_nan=False))


if __name__=='__main__':
    receive()
