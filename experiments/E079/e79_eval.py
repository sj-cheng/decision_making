"""Matched E79 capture tests. Fixed action scoring for every decision and every net."""
import fcntl
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import torch
from torch import nn
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

import e79_comm as m
import e79_value as v
from e79_batch import batch,report
from e79_comm import e,OUT,MAIN,SEEDS


class Combined(nn.Module):
    def __init__(self,phase,kind,seed):
        super().__init__()
        self.value=v.Value(kind)
        path=OUT/phase/'models'/f'{kind}_{seed}.pt'
        self.value.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        self.eval()

    def forward(self,h,x,mask=None):
        prob=self.value(h,x,mask).sigmoid()
        # Same fixed maximum correction in geometric units across all models.
        assert self.geometry.shape==prob.shape
        return self.geometry+.5*prob.double()


class ValueDriver(e.Driver):
    def score_feasible(self,root,rows):
        super().score_feasible(root,rows)
        # Keep the planner's original precision. Float32 features can merge near ties.
        self.net.geometry=torch.tensor([[r['value'] for r in rows]],dtype=torch.float64)
        self.geo_log.append(self.net.geometry.clone())



def arm(phase,kind,seed):
    return f'{phase}_{kind}_{seed}'


def planners(c,phase,kind,seed):
    ps={}
    for i in (0,1):
        p=ValueDriver(c,8)
        p.geo_log=[]
        p.local_only=True
        p.tag=arm(phase,kind,seed)
        p.independent_actions=True
        p.net=Combined(phase,kind,seed)
        ps[i]=p
    return ps


def play(job):
    c,phase,kind,seed=job
    name=arm(phase,kind,seed)
    dest=OUT/'results'/f'{name}_p{MAIN}'/(c['case']+'.json')
    if dest.exists():return
    m.evaluate(c,name,MAIN,planners(c,phase,kind,seed))


def smoke():
    c=m.cases('valid')[1]
    ps=planners(c,'archive','gru',771)
    tr=m.run(c,MAIN,ps,3)
    rows=m.records(ps)
    checked=0
    logs=[iter(p.geo_log) for p in ps.values()]
    for index,(h,x,orig,j,_) in enumerate(rows):
        if not len(x):continue
        geo=next(logs[index%2])
        assert orig==int(geo.argmax())
        torch.testing.assert_close(geo[0].float(),torch.from_numpy(x[:,42]),atol=0,rtol=0)
        ps[0].net.geometry=geo
        with torch.inference_mode():
            q=ps[0].net(torch.from_numpy(h)[None],torch.from_numpy(x)[None])
            assert q.isfinite().all() and j==int(q.argmax())
        checked+=1
    assert checked>0 and len(rows)==2*len(tr['logs'])
    print('value + geometry deployment OK',checked)


def wait_for(paths):
    while not all(path.is_file() for path in paths):
        time.sleep(30)


def campaign(phase):
    assert phase in ('archive','expanded')
    with (OUT/f'{phase}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        upstream='e79_rl.py' if phase=='archive' else 'e79_batch.py'
        marker=OUT/'status/ppo_test.json' if phase=='archive' else OUT/'branches_done.json'
        print('waiting for',upstream,marker)
        wait_for([marker,OUT/'communication.json'])
        # Wait for the preceding worker pool to exit before reusing its CPUs.
        lock_path=m.RL/'lock' if phase=='archive' else OUT/'cpu.lock'
        with lock_path.open('a') as upstream_lock:
            fcntl.flock(upstream_lock,fcntl.LOCK_SH)
            if phase=='archive':
                progress=e.read(marker)
                assert progress['total']==progress['done']==1800
                e.save(OUT/'ppo_summary.json',report([f'{mode}_{s}_p2' for mode in ('il','local','team') for s in SEEDS]))
            wait_for([OUT/phase/'models'/f'{kind}_{seed}.json' for kind,seed in v.JOBS])
            with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0))) as pool:
                for g,family in enumerate(v.FAMILIES):
                    jobs=[(c,phase,kind,seed) for c in m.cases('test') for kind in family for seed in SEEDS]
                    batch(pool,play,jobs,f'{phase}_family{g}')
                    arms=[arm(phase,kind,s)+'_p2' for kind in family for s in SEEDS]
                    e.save(OUT/phase/f'report_{g}.json',report(arms))


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='smoke':smoke()
    else:campaign(sys.argv[1])
