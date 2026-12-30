"""P08 matched communication stress test, using the P07 simulator snapshot."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from contextlib import ExitStack
from functools import partial
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import time
from unittest.mock import patch
import numpy as np
import torch
import e87_p4_eval as ev
import e87_p6_policy as policies
import abc_policy
import comm_runtime
import comm_plan
from e87_r_maps import read,sha,write
from references import decisions

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
HOST=os.environ['P08_HOST']
DATA=ROOT/'inputs'
PREV=ROOT.parents[2]/'parallel7/runs/20261230_1048'
CASES={c['case']:c for c in read(DATA/'panel.json')}
LINKS=('delay300','delay500','mixed')
GROUPS={'V2_age':(0,True),'V2_floor30':(30,False),'V2_floor30_age':(30,True),
        'F2spread_floor30':(30,False)}
ARMS={g+'__'+l:dict(group=g,link=l,floor_mm=mm,constant_age=do,line='communication',
                    policy='F2spread' if g.startswith('F2') else 'V2')
      for g,(mm,do) in GROUPS.items() for l in LINKS}
B2_SHA=sha(DATA/'B2.pt')
V2_SHA=sha(DATA/'V2.pt')


class DiagnosticCar(policies.PolicyCar):
    def __init__(self,i,case,net,*,arm,ranker,alter):
        self.model=ranker
        self.alter=alter
        super().__init__(i,case,net,arm=arm,ranker=self.rank)

    def rank(self,x):
        original=self.model(x)
        modified=x.clone()
        modified[:,31]=torch.where(x[:,30]>0,.2,0.)
        fixed=self.model(modified)
        assert torch.isfinite(original).all() and torch.isfinite(fixed).all()
        if torch.equal(modified,x):
            assert torch.equal(original,fixed)
        self.ranking=(original.tolist(),fixed.tolist(),x[:,40].tolist())
        return fixed if self.alter else original

    def propose(self,o,detections):
        self.ranking=None
        plan,motion,info=super().propose(o,detections)
        msg=o.peer_messages[-1] if o.peer_messages else None
        age=float(o.timestamp-msg.timestamp) if msg else None
        data=dict(age=age,original=-1,fixed=-1,f2=-1,prefix_change=False,f2_gap=None)
        if self.ranking is not None:
            raw,fixed,rule=self.ranking
            ids=[c.index for c in self.candidates]
            b,j,k=[int(np.argmax(x)) for x in (raw,fixed,rule)]
            assert info['selected_index']==ids[j if self.alter else b]
            assert all(abs(c.features[31]-(age or 0.))<1e-6 for c in self.candidates)
            data.update(original=ids[b],fixed=ids[j],f2=ids[k],
                        prefix_change=not np.array_equal(self.candidates[b].motion[:101],self.candidates[j].motion[:101]),
                        f2_gap=rule[k]-rule[j if self.alter else b])
            for t,idx in enumerate(ids):
                info['candidates'][idx].update(original_score=raw[t],fixed_score=fixed[t])
        info['age_diagnostic']=data
        return plan,motion,info


def simulate(group,link,key,seconds=80):
    floor,alter=GROUPS[group]
    c=CASES[key]
    case=dict(c,path=str(DATA/'worlds'/(key+'.json')))
    ranker=policies.spread if group.startswith('F2') else policies.p5._load_v2(DATA/'V2.pt')
    with ExitStack() as x:
        x.enter_context(comm_runtime.installed(ev.sim,c,link))
        if floor:
            x.enter_context(patch.object(policies.p5,'_enumerate',partial(abc_policy._floor_menu,floor=floor/1000)))
        car=partial(DiagnosticCar,arm=group,ranker=ranker,alter=alter)
        x.enter_context(patch.object(ev.sim,'Pursuer',car))
        x.enter_context(ev.speed.fast())
        s,logs,arrays=ev.sim.play(case,771,seconds)
    assert s['checkpoint_sha256']==B2_SHA and s['case_seed']==c['seed'] and s['map_hash']==c['map_hash']
    assert s['hz']==100 and s['radius']==.3 and s['link']['name']==link
    assert len(s['events'])==2 or len(logs)==seconds
    return s,logs,arrays


def replay(job):
    g,l,key=job
    s,logs,arrays=simulate(g,l,key)
    if g=='V2_age' and l=='ref5':
        src=PREV/'controls/V2'/key
        r=read(src/'record.json')
        acts,events=r['actions'],r['events']
    else:
        parent='V2__off' if l=='off' else g.replace('_age','')
        src=PREV/'eval'/parent/key
        r=read(src/'run.json')
        acts,events=decisions(r['logs']),r['summary']['events']
    assert decisions(logs)==acts and s['events']==events,(g,l,key)
    assert not any(t['local'][p]['age_diagnostic']['prefix_change'] for t in logs for p in ('P0','P1'))
    with np.load(src/'motion.npz') as record:
        for name in record.files:
            assert np.array_equal(record[name],arrays[name]),(g,l,key,name)
    return dict(group=g,link=l,case=key,exact=True,cycles=s['cycles'],parent_motion=sha(src/'motion.npz'))


def one(job):
    name,key,revision=job
    a=ARMS[name]
    dst=ROOT/'eval'/name/key
    dst.parent.mkdir(exist_ok=True,parents=True)
    if not dst.exists():
        s,logs,arrays=simulate(a['group'],a['link'],key)
        s.update(protocol='E87-P08-disc-v1',arm=name,policy=a['policy'],line='communication',host=HOST,
                 world_sha256=CASES[key]['sha'],revision=revision,ranker=V2_SHA if a['policy']=='V2' else None)
        with tempfile.TemporaryDirectory(dir=dst.parent,prefix='.pending-') as tmp:
            folder=Path(tmp)/'episode'
            folder.mkdir()
            np.savez_compressed(folder/'motion.npz',**arrays)
            write(folder/'run.json',dict(summary=s,logs=logs))
            ev.load_run(folder)
            folder.rename(dst)
    else:
        s=ev.load_run(dst)['summary']
    assert (s['arm'],s['world_sha256'],s['revision'])==(name,CASES[key]['sha'],revision)
    veto=sum(s['vetoes'].get(p,0) for p in ('P0','P1'))
    n=len(s['events'])
    gap=min(s['gaps']['static']['P0'],s['gaps']['static']['P1'],
            *(v for k,v in s['gaps']['pairs'].items() if 'P' in k))
    clean=int(n==2 and not veto)
    return dict(games=1,first=int(n>0),double=int(n==2),clean=clean,clean20=int(clean and gap>=.02),
                veto=veto,veto_case=int(veto>0),cycles=s['cycles'])


def main():
    if not __debug__ or HOST!='main':raise RuntimeError('Use the verified primary host with assertions')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert sha(DATA/'parent.json')==sha(PREV/'meta/plan.json')
    old=read(DATA/'parent.json')
    for f,h in old['files'].items():
        if f.startswith('snapshot/') or f.startswith('inputs/') and (ROOT/f).exists():
            assert sha(ROOT/f)==h,f
    assert sha(ev.B2)==B2_SHA and len(CASES)==120
    assert len(ARMS)==12
    channel=read(DATA/'comm_inputs.json')['channel_only_80s']
    for k in LINKS+('off','ref5'):
        assert comm_plan.inspect(list(CASES.values()),k)==channel[k]
    files={str(f.relative_to(ROOT)):sha(f) for parent in ('inputs','snapshot') for f in (ROOT/parent).rglob('*')
           if f.is_file() and f.suffix in ('.py','.sh','.pt','.json','.so','.npz')}
    plan=dict(protocol='E87-P08-disc-v1',seed=771,arms=ARMS,totals={'main':1440},files=files,
              assignment={a:dict.fromkeys(CASES,'main') for a in ARMS},parent=sha(DATA/'parent.json'))
    out=ROOT/'meta/plan.json'
    if out.exists():assert read(out)==plan
    else:write(out,plan)
    print(time.ctime(),'verified inputs, channels and runtime',sha(out))
    simulate('V2_age','mixed',next(iter(CASES)),2)
    controls=[(g,l,k) for k in CASES if k.endswith('_s00') for g,l in
              [('V2_age','ref5'),('V2_age','off'),('V2_floor30_age','ref5'),('F2spread_floor30','ref5')]]
    assert len(controls)==48
    check=ROOT/'meta/controls.json'
    if not check.exists() or read(check)['completed']<48:
        rows=[]
        with ProcessPoolExecutor(48,mp_context=mp.get_context('fork')) as pool:
            futures=[pool.submit(replay,job) for job in controls]
            for future in as_completed(futures):
                rows.append(future.result())
                write(check,dict(completed=len(rows),total=48,revision=sha(out),checks=rows))
    assert read(check)['revision']==sha(out)
    print(time.ctime(),'48 exact replays passed')
    import schedule_p08
    schedule_p08.run()


if __name__=='__main__':
    main()
