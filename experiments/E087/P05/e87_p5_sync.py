"""Publish cross-host artifacts only after checking collection, hashes and frozen plans."""
from pathlib import Path
import os,sys,time,json,shlex,subprocess as sp,traceback
from collections import Counter
import numpy as np
import torch

# Older modules still read their source lists relative to the runtime directory.
_CODE = Path(__file__).resolve().parents[3] / "code/legacy_runs"
sys.path.insert(1, str(_CODE))
if __name__ == "__main__":
    os.chdir(_CODE)

from e87_p3_validate import SSH,HOST
from e87_p5_collect import OUT,CUT,manifest
from e87_p5_branches import N,COUNT,FEATURE_NAMES,REWARD
from e87_r_maps import OUT as PREV,read,write,sha

ROOT=OUT.parent
REMOTE=str(ROOT).replace('/data2/','/data1/',1)
CODE=str(_CODE).replace('/data2/','/data1/',1)
FIT_CODE=sha(_CODE/'e87_p5_fit.py')
def sync(*args):
    sp.run(['rsync','-a','--timeout=60','-e',shlex.join(SSH),*args],check=True,timeout=240)
def source(s):return HOST+':'+REMOTE+'/'+s
def shell(cmd,timeout=120):
    sp.run(SSH+[HOST,cmd],check=True,timeout=timeout)
def frozen(path,meta):
    if path.exists():assert read(path)==meta,path
    else:write(path,meta)
def nte():
    target=ROOT/'titan/train/A5F/A5'
    target.mkdir(parents=True,exist_ok=True)
    sync('--include=*/','--include=manifest.json','--include=collect.json','--include=fit.json','--include=checkpoint_*',
         '--exclude=*',source('train/A5F/A5/'),str(target)+'/')
    for seed in (772,773):
        f=target/str(seed)
        ident=read(f/'manifest.json')
        assert ident['seed']==seed and ident['goal']==100000 and ident['level']==3
        assert all(sha(Path(k))==v for k,v in ident['sources'].items())
        if (f/'complete.json').exists():continue
        if not (f/'fit.json').exists():continue
        d=read(f/'fit.json')
        c=read(f/'collect.json')
        print(time.ctime(),seed,c['steps'],d['steps'],flush=True)
        if not d['complete'] or d['steps']!=c['steps']:continue
        if any(not (f/f'checkpoint_{n}.{ext}').exists() for n in (30000,100000) for ext in ('pt','json')):continue
        for n in (30000,100000):
            ck=read(f/f'checkpoint_{n}.json')
            assert ck['seed']==seed and ck['previous_steps']<n<=ck['steps']
            assert ck['manifest']==sha(f/'manifest.json')
            model=f/f'checkpoint_{n}.pt'
            assert ck['sha256']==sha(model)
            p=torch.load(model,map_location='cpu',weights_only=True)
            assert (p['arm'],p['seed'],p['steps'])==('A5',seed,ck['steps'])
        frozen(f/'complete.json',dict(seed=seed,sha256=ck['sha256'],steps=ck['steps']))
    return all((target/str(s)/'complete.json').exists() for s in (772,773))

def merge(keys,stage,base):
    if (base/'ready.json').exists():
        assert read(base/'ready.json')['sha']==sha(base/'dataset.npz')
        return
    shards=[]
    for k in keys:
        file=OUT/'parts'/f'{k:04}.npz'
        with np.load(file,allow_pickle=False) as ar:row=dict(ar)
        assert row['x'].shape==(COUNT,4,len(FEATURE_NAMES)) and (row['valid'].sum(1)>=2).all()
        assert (row['behavior']==('F2','V1')[k%2]).all() and (row['horizon']+row['cycle']<=80).all()
        shards.append(row)
    a={col:np.concatenate([x[col] for x in shards]) for col in shards[0]}
    assert np.isfinite(a['x']).all() and np.isfinite(a['y']).all()
    np.testing.assert_allclose(a['y'],a['outcomes']@REWARD,rtol=1e-5,atol=2e-6)
    unique=set(zip(a['case'],a['ego'],a['cycle']))
    assert len(unique)==len(keys)*COUNT
    schedule=read(PREV/'schedule.json')
    canonical={c['case']:c['map_hash'] for c in schedule[50:]}
    assert all(canonical[c]==m for c,m in zip(a['case'],a['maps']))
    for cases in [schedule[:50],read(ROOT/'holdout/verified.json'),read(ROOT.parent/'parallel4/development/verified.json')]:
        assert not set(a['maps'])&{c['map_hash'] for c in cases}
    tmp=base/'dataset.tmp'
    with tmp.open('wb') as f:np.savez_compressed(f,**a)
    tmp.replace(base/'dataset.npz')
    meta=dict(stage=stage,states=len(unique),branches=int(a['valid'].sum()),maps=len(set(a['maps'])),
              initial=int((a['cycle']==0).sum()),late=int((a['cycle']>=50).sum()),disagree=int(a['disagree'].sum()),
              strata=dict(Counter(map(str,a['stratum']))),horizons=dict(Counter(map(str,a['horizon']))),
              sha=sha(base/'dataset.npz'),fit_code=FIT_CODE,manifest=sha(OUT/'manifest.json'),schedule=sha(PREV/'schedule.json'))
    print('merged',meta)
    write(base/'ready.json',meta)
def train(stage,seed,base):
    dst=base/'fit'/str(seed)
    dst.mkdir(exist_ok=True,parents=True)
    if (dst/'verified.json').exists():return
    remote='value' if stage=='full' else 'value/preview'
    folder=REMOTE+'/'+remote
    shell('mkdir -p '+shlex.quote(folder))
    sync('--checksum',base/'ready.json',base/'dataset.npz',source(remote+'/'))
    cmd=['bash','e87_p5.sh','fit_'+stage+'_'+str(seed),'2','e87_p5_fit.py',stage,str(seed)]
    print(time.ctime(),'fitting',stage,seed)
    shell('cd '+shlex.quote(CODE)+' && '+shlex.join(cmd),1200)
    sync('--checksum',source(remote+'/fit/'+str(seed)+'/'),str(dst)+'/')
    proof=read(dst/'done.json')
    proto=read(dst/'protocol.json')
    assert proof['status']=='complete' and proof['seed']==seed and proof['dataset_sha256']==sha(base/'dataset.npz')
    assert proof['model_sha256']==sha(dst/'model.pt') and proof['metrics_sha256']==sha(dst/'metrics.json')
    assert proto['fit_code']==FIT_CODE and proto['source_manifest']==sha(OUT/'manifest.json')
    assert all(sha(Path(f))==v for f,v in proof['sources'].items())
    model=torch.load(dst/'model.pt',weights_only=True,map_location='cpu')
    assert model['seed']==seed and model['dataset_sha256']==proof['dataset_sha256']
    from e87_p5_policy import build
    build('V2',dst/'model.pt')
    frozen(dst/'verified.json',proto)
    print(time.ctime(),'published',stage,seed,proof['model_sha256'])
def data():
    assert read(OUT/'manifest.json')==manifest()
    incoming=ROOT/'titan/value'
    incoming.mkdir(exist_ok=True,parents=True)
    sync('--include=/parts/','--include=/parts/*.npz','--include=/titan*.json','--include=/manifest.json','--exclude=*',
         source('value/'),str(incoming)+'/')
    assert sha(incoming/'manifest.json')==sha(OUT/'manifest.json')
    for f in (incoming/'parts').glob('*.npz'):
        assert CUT<=int(f.stem)<N
        dst=OUT/'parts'/f.name
        if not dst.exists():dst.hardlink_to(f)
    have={int(f.stem) for f in (OUT/'parts').glob('*.npz')}
    print(time.ctime(),'paired shards synced',len(have),'/',N,flush=True)
    preview=list(range(136))+list(range(CUT,CUT+64))
    if set(preview)<=have and not (OUT/'preview/fit/771/verified.json').exists():
        base=OUT/'preview'
        base.mkdir(exist_ok=True)
        merge(preview,'preview',base)
        try:train('preview',771,base)
        except Exception:
            traceback.print_exc()
            if len(have)<N:return False
    if len(have)<N or not (incoming/'titan.done.json').exists() or not (OUT/'main.done.json').exists():return False
    assert have==set(range(N))
    for f,n in [(incoming/'titan.done.json',N-CUT),(OUT/'main.done.json',CUT)]:
        d=read(f)
        assert not d['failures'] and d['shards']==n and d['manifest']==sha(OUT/'manifest.json')
    merge(list(range(N)),'full',OUT)
    for seed in (771,772,773):train('full',seed,OUT)
    return True
if __name__=='__main__':
    torch.set_num_threads(1)
    action={'data':data,'nte':nte}[sys.argv[1]]
    count=0
    while True:
        try:
            if action():break
            count=0
        except (sp.SubprocessError,OSError):
            traceback.print_exc()
            count+=1
            if count>25:raise
        time.sleep(35 if action is data else 65)
    print(time.ctime(),'complete',sys.argv[1])
