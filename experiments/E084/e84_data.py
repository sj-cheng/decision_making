"""Shared teacher rollouts for policy, horizon value and opponent distillation."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

import os,json,time,fcntl,contextlib
from concurrent.futures import ProcessPoolExecutor,as_completed
from e83_models import OUT as PREV,IS_TITAN,SEEDS,e,m,cases,verify,torch,np
import advanced_network_runs as adv
from experiment_paths import output as experiment_output

OUT = experiment_output("E084")
OUT.mkdir(exist_ok=True,parents=True)
torch.set_num_threads(1)
if os.getenv('E85_FAST_CPU')=='1':
    from e85_fast import enable
    enable()

def lock(key):
    fd=(OUT/(key+'.lock')).open('a')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return fd
def prepare():
    verify()
    old={c['map_hash'] for split in ['train','valid','test'] for c in cases(split)}
    cs=e.b.cases(OUT/'extra',840412,475,'e84u',old,starts_per_layout=10)
    assert len(cs)==4750 and len({c['map_hash'] for c in cs}-old)==475
    print('new layouts',len(cs))
def extra():
    cs=e.read(OUT/'extra/cases.json')
    for c in cs:c['path']=str(OUT/'extra/worlds'/(c['case']+'.json'))
    return cs
def archive(p,**a):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**a)
    tmp.replace(p)
def episode(c,trial=False):
    p=OUT/'extra/menus'/(c['case']+'.npz')
    if p.exists() and not trial:return
    world=e.read(Path(c['path']))
    assert e.b.map_key(world['map'])==c['map_hash']
    ps={i:m.planner(c) for i in (0,1)}
    tr=m.run(c,2,ps,5 if trial else 80)
    rows=m.records(ps)
    h=np.stack([r[0] for r in rows])
    assert np.all(h[:, -1,277]==np.arange(len(h))%2)
    y=np.stack([x[j,[0,1,38,43]] if j>=0 else np.zeros(4) for _,x,_,j,_ in rows]).astype('f')
    mask=np.array([j>=0 for _,x,_,j,_ in rows])
    assert mask.any() and np.isfinite(y).all() and np.isfinite(h).all()
    enemy=opponent_examples(world,tr)
    if not trial:archive(p,h=h,mask=mask,y=y,enemy=enemy,**{k:v for k,v in e.base.geometry.outcome(tr).items() if k in ('first','double','captures')})
def opponent_examples(world,tr):
    pos=np.array(world['worlds'][0]['initial'][:8]).reshape(4,2)
    vel=np.zeros((2,2));acc=vel.copy()
    examples=[]
    for row in tr['logs']:
        tracks=row['evader_minco']
        active=[str(i) in tracks for i in (0,1)]
        x=adv.efeatures(pos[:2],pos[2:],vel,acc,active,world['map'])
        tgt=np.zeros((2,2));w=np.zeros_like(tgt)
        for key,z in tracks.items():
            i=int(key);pts=np.array(z['positions'])
            if len(pts)>1 and not any(a['target']==i for a in row['captures']):
                tgt[i]=pts[-1]-pts[0];w[i]=1
            vel[i]=z['velocities'][-1];acc[i]=z['accelerations'][-1]
        examples.append(np.r_[x,tgt.ravel(),w.ravel()])
        pos=np.array(row['targets']+row['pursuers'])
    enemy=np.asarray(examples,dtype='f')
    assert enemy.shape==(len(tr['logs']),58) and np.isfinite(enemy).all()
    return enemy
def collect():
    assert IS_TITAN
    verify()
    cs=extra()
    assert len(cs)==4750 and not {c['map_hash'] for c in cs}&{c['map_hash'] for s in ('valid','test') for c in cases(s)}
    with ProcessPoolExecutor(len(os.sched_getaffinity(0))) as pool:
        pool.submit(episode,cs[0],True).result()
        print('preflight OK',len(cs))
        for i,f in enumerate(as_completed([pool.submit(episode,c) for c in cs]),1):
            f.result()
            if i%10==0:print(time.ctime(),i)
    e.save(OUT/'extra/done.json',dict(n=len(cs)))
if __name__=='__main__':
    with lock('extra'):
        if sys.argv[1]=='prepare':prepare()
        else:collect()
