"""Validate assigned shards, form matched datasets, fit on 3 GPUs and publish atomically."""
import time,shlex,subprocess as sp,traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from e87_p6_collect import (OUT,ROOT,TRAIN,MODES,N,COUNT,PREVIEW,tag,frozen,manifest,check,
                            sha,read,write)
from e87_p6_dispatch import COPY,CODE,REMOTE,shell,source,sync
from e87_p6_fit import SEEDS,SPLIT,arms,dataset,output
from e87_p6_policy import build
from e87_p6_branches import TEAM_NAMES,TARGETS

FIT=sha(Path('e87_p6_fit.py'))
STAGES=('preview','full')
# TEAM_NAMES counts reflect post-action labels only. No future information is passed to a policy.
assert list(TEAM_NAMES)==['steps','live','visible','overlap','complement','static_gap','vehicle_gap']
PEER=[*range(30,39),40]
def recipe():
    return dict(files={n:sha(Path(n)) for n in ['e87_p6_sync.py','e87_p6_dispatch.py','e87_p6_fit.py','e87_p6_policy.py']},
       manifest=sha(OUT/'manifest.json'),eval=sha(ROOT/'eval/plan.json'),seeds=list(SEEDS),split=SPLIT,
       arms={m:arms(m) for m in MODES},team=list(TEAM_NAMES),masked=PEER,preview_shards=PREVIEW,
       reward='V3short: 3 s. V3/V3mask: mixed 3 or 5-8 s. All use 5*capture - 0.5*pursuer veto + 0.2*progress.',
       team_reward='V3team: V3 + (0.4*visible + 0.8*complement) / live_target_seconds, 0 if none.')
def blocked():
    schedules=read(TRAIN/'schedule.json')
    denied={c['map_hash'] for c in schedules[:50]}
    for rel in ('parallel4/development','parallel5/holdout','parallel6/holdout'):
        denied.update(c['map_hash'] for c in read(ROOT.parent/rel/'verified.json'))
    allowed={c['case']:c['map_hash'] for c in schedules[50:]}
    assert not denied.intersection(allowed.values()) and len(allowed)==50000
    return allowed
def rows_for(mode,stage):
    alloc=read(OUT/'schedule.json')
    hosts={t:h for h,jobs in alloc.items() for t in jobs}
    files=[]
    for k in range(N if stage=='full' else PREVIEW):
        task=tag(mode,k)
        host=hosts.get(task)
        file=(OUT if host=='main' else COPY)/'parts'/(task+'.npz')
        if host is None or not file.exists():return None
        files.append((task,host,file))
    return files
def merged(mode,stage,files):
    folder=OUT/stage/mode
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/'dataset.npz'
    if (folder/'ready.json').exists():
        meta=read(folder/'ready.json')
        assert sha(path)==meta['sha'] and meta['pipeline']==pipeline
        with np.load(path,allow_pickle=False) as f:return dict(f),meta
    parts=[]
    for task,host,file in files:
        with np.load(file,allow_pickle=False) as f:
            assert str(f['task'])==task and str(f['origin'])==host and str(f['revision'])==revision
            row={k:f[k] for k in f.files if k not in ('task','origin','revision')}
        check(row,mode)
        assert Counter(row['quota'])==Counter(TARGETS)
        parts.append(row)
    a={k:np.concatenate([v[k] for v in parts]) for k in parts[0]}
    assert len(set(zip(a['case'],a['cycle'])))==COUNT*len(files)
    assert all(allowed[c]==m for c,m in zip(a['case'],a['maps']))
    valid=a['valid']
    assert (a['team'][...,0][valid]>=1).all()
    assert (a['team'][...,0]<=a['horizon'][:,None]).all()
    for x in ('outcomes','team','y'):
        np.testing.assert_array_equal(a[x][a['horizon']==3],a[x+'3'][a['horizon']==3])
    assert np.allclose(a['team3'][...,0],np.minimum(3,a['team'][...,0]))
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**a)
    tmp.replace(path)
    meta=dict(mode=mode,stage=stage,states=len(valid),branches=int(valid.sum()),sha=sha(path),
              maps=len(set(a['maps'])),pipeline=pipeline,schedule=sha(TRAIN/'schedule.json'),
              strata=dict(Counter(a['stratum'].tolist())),late=int((a['cycle']>50).sum()),
              later_long=int(((a['cycle']>50)&(a['horizon']>=5)).sum()),
              horizons=dict(Counter(map(str,a['horizon']))),origins=dict(Counter(h for _,h,_ in files)))
    write(folder/'ready.json',meta)
    print(time.ctime(),'merged',meta)
    return a,meta
def transform(a,arm):
    x=a['x']
    y=a['y']
    if arm.startswith('V3short'):y=a['y3']
    elif arm.startswith('V3mask'):
        x=x.copy()
        x[...,PEER]=0.
    elif arm.startswith('V3team'):
        t=a['team']
        live=t[...,1]
        bonus=.4*t[...,2]+.8*t[...,4]
        y=y+np.divide(bonus,live,out=np.zeros_like(bonus),where=live>0)
    assert y.dtype==np.float32 and np.isfinite(y).all()
    return dict(x=x,y=y,valid=a['valid'],maps=a['maps'])
def pack(a,meta,arm):
    folder=dataset(arm,meta['stage'])
    folder.mkdir(exist_ok=True,parents=True)
    p=folder/'dataset.npz'
    info=dict(stage=meta['stage'],mode=meta['mode'],arm=arm,fit_code=FIT,source=meta['sha'],
              schedule=meta['schedule'],states=len(a['x']),pipeline=pipeline,split=SPLIT)
    if not (folder/'ready.json').is_file():
        tmp=p.with_suffix('.tmp')
        with tmp.open('wb') as f:np.savez_compressed(f,**transform(a,arm))
        tmp.replace(p)
    info['sha']=sha(p)
    frozen(folder/'ready.json',info)
    rel=folder.relative_to(ROOT).as_posix()
    shell('mkdir -p '+shlex.quote(REMOTE+'/'+rel))
    sync('--checksum',p,folder/'ready.json',source(rel+'/'))
    return info
def train(info,seed):
    arm,stage=info['arm'],info['stage']
    dst=output(arm,stage,seed)
    dst.mkdir(exist_ok=True,parents=True)
    if not (dst/'verified.json').exists():
        cmd=['bash','e87_p6.sh',f'fit_{stage}_{arm}_{seed}',str(SEEDS.index(seed)),
             'e87_p6_fit.py',arm,stage,str(seed)]
        print(time.ctime(),'fitting',stage,arm,seed)
        shell('cd '+shlex.quote(CODE)+' && '+shlex.join(cmd),1200)
        sync('--checksum',source(dst.relative_to(ROOT).as_posix()+'/'),str(dst)+'/')
    proof=read(dst/'done.json')
    proto=read(dst/'protocol.json')
    assert proof['status']=='complete' and proof['seed']==seed and proof['dataset_sha256']==info['sha']
    assert proof['model_sha256']==sha(dst/'model.pt')==proto['model']
    assert proof['metrics_sha256']==sha(dst/'metrics.json')
    assert all(sha(Path(f))==v for f,v in proof['sources'].items())
    assert proto['fit_code']==FIT and proto['pipeline']==pipeline and proto['source']==info['source']
    assert proto['ready']==sha(dataset(arm,stage)/'ready.json') and proto['arm']==arm and proto['seed']==seed
    ck=torch.load(dst/'model.pt',weights_only=True,map_location='cpu')
    assert ck['seed']==seed and ck['dataset_sha256']==info['sha'] and ck['config']['arm']==arm
    assert ck['config']['stage']==stage and ck['config']['pipeline']==pipeline
    if arm.startswith('V3mask'):assert not ck['net']['mean'][PEER].any()
    build(arm,dst/'model.pt')
    frozen(dst/'verified.json',proto)
    print(time.ctime(),'published',stage,arm,seed,proof['model_sha256'])
def process(stage,mode):
    files=rows_for(mode,stage)
    if files is None:return False
    data,meta=merged(mode,stage,files)
    variants=arms(mode)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for arm in variants:
            info=pack(data,meta,arm)
            seeds=SEEDS if stage=='full' else SEEDS[:1]
            list(pool.map(lambda s:train(info,s),seeds))
    return True
def status(done,active):
    published={stage:[f'{arm}_{s}' for m in MODES for arm in arms(m) for s in SEEDS
                      if (output(arm,stage,s)/'verified.json').exists()] for stage in STAGES}
    write(ROOT/'training.json',dict(time=time.time(),pipeline=pipeline,complete=done,active=active,
                                    published=published,full_target=24,preview_target=8))
def main():
    global pipeline,allowed,revision
    revision=frozen(OUT/'manifest.json',manifest())
    pipeline=frozen(ROOT/'pipeline.json',recipe())
    allowed=blocked()
    done=[];fails=0
    while True:
        try:
            status(done,None)
            for stage in STAGES:
                for mode in MODES:
                    key=stage+'_'+mode
                    if key in done or rows_for(mode,stage) is None:continue
                    status(done,key)
                    if process(stage,mode):done.append(key)
                    status(done,None)
            if len(done)==4:
                print(time.ctime(),'all models complete')
                return
            fails=0
        except (sp.SubprocessError,OSError):
            traceback.print_exc()
            fails+=1
            if fails>25:raise
        time.sleep(20)
if __name__=='__main__':
    torch.set_num_threads(1)
    main()
