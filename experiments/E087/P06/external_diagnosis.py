"""Read saved P4 training and P6 runs only. Run with dm_env_py311."""
from pathlib import Path
import os, json, hashlib, sys

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.dont_write_bytecode=True
import numpy as np

root=Path(__file__).resolve().parents[3]
code=root/'code/e56'
body=root/'current/E系列实验输出/e56_1000_cruise/e87/body_r030'
p4, p6=body/'parallel4',body/'parallel6'
other=('A1C','A2C','A4M')


def read(f):
    return json.loads(f.read_bytes())


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def training(a):
    t=p4/'titan'
    ck=read(t/f'{a}_30000.json')
    manifest=t/'train'/a/'manifest.json'
    assert sha(t/ck['path'])==ck['sha256'] and sha(manifest)==ck['manifest']
    folder=(p4/ck['path']).parent
    raw=sorted((folder/'data').glob('*.npz'))
    stats=read((t/ck['path']).parent/'collect.json')
    assert len(raw)==stats['episodes']
    caps=[]
    for f in raw:
        with np.load(f) as z:
            assert str(z['hash'])==read(folder/'ready'/f'{f.stem[:5]}.json')['hash']
            caps.append(int(z['wins']))
    assert caps.count(2)==stats['wins']
    return dict(steps=stats['steps'],episodes=len(raw),first=sum(c>0 for c in caps),
                double=caps.count(2),batches=stats['batch'],weight=ck['sha256'],
                sources_changed=[k for k,v in read(manifest)['sources'].items() if sha(code/k)!=v])


def episode(f,s,logs):
    # Before first capture only, choose nearest currently camera-visible target
    # for each pursuer. Projection is in the world frame at the decision instant.
    with np.load(f.parent/'motion.npz') as z:
        h=z['history'][::100].copy()
    n=next((i+1 for i,l in enumerate(logs) if s['events'] and
            i==round(s['events'][0]['time']-s['events'][0]['sample']/100)),len(logs))
    p=h[:n,2:,0]
    d=h[:n,None,:2,0]-p[:,:,None,:]
    obs=[l['local'][i] for l in logs[:n] for i in ('P0','P1')]
    seen=np.array([[j in o['camera'] for j in (0,1)] for o in obs]).reshape(n,2,2)
    norm=np.linalg.norm(d,axis=-1)
    idx=np.where(seen,norm,np.inf).argmin(axis=2)
    target=np.take_along_axis(d,idx[:,:,None,None],axis=2).squeeze(2)
    unit=target/np.maximum(np.linalg.norm(target,axis=-1,keepdims=True),1.e-9)
    move=h[1:n+1,2:,0]-p
    req=np.array([o['requested'] for o in obs]).reshape(n,2,2)-p
    veto=np.array([[i in l['vetoed'] for i in ('P0','P1')] for l in logs[:n]])
    policy=np.array([o['choice']=='policy' for o in obs]).reshape(n,2)
    return np.column_stack([x.ravel() for x in (
        seen.any(axis=2),policy, veto,np.linalg.norm(move,axis=-1),
        (req*unit).sum(-1),(move*unit).sum(-1), norm.min(-1))])


def analyze(folder,a,seed,detail):
    meta=read(folder/'manifest.json')
    weight=meta['weight']
    starts={}
    rows=[]
    times=[]
    for f in sorted((folder/a).glob('*/run.json')):
        data=read(f)
        s,logs=data['summary'],data['logs']
        assert s['checkpoint_sha256']==weight and s['seed']==seed and s['arm']==a
        assert s['vehicle_order']==['E0','E1','P0','P1'] and s['hz']==100
        starts[s['case']]=(s['world_sha256'],s['map_hash'],s['case_seed'],len(s['events']))
        if detail:
            rows.append(episode(f,s,logs))
        times.extend(l['local'][i]['policy_ms'] for l in logs for i in ('P0','P1'))
    assert len(starts)==200
    out=dict(weight=weight,first=sum(x[-1]>0 for x in starts.values()),
             double=sum(x[-1]==2 for x in starts.values()),policy_ms_p50_p95=np.percentile(times,[50,95]).tolist())
    if rows:
        x=np.concatenate(rows)
        seen=x[x[:,0]==1]
        accepted=seen[(seen[:,1]==1)&(seen[:,2]==0)]
        out.update(pre_first=dict(car_seconds=len(x),policy_fraction=x[:,1].mean(),
            veto_count=int(x[:,2].sum()),mean_step_m=x[:,3].mean(),camera_seconds=len(seen),
            requested_endpoint_toward=(seen[:,4]>1.e-6).mean(),motion_projection_m=seen[:,5].mean(),
            accepted_visible=len(accepted),accepted_motion_projection_m=accepted[:,5].mean(),
            ever_seen_games=sum(bool(z[:,0].any()) for z in rows),
            ever_under_2m_at_decision_games=sum(bool((z[:,6]<2).any()) for z in rows)))
    return out,starts


def main():
    from concurrent.futures import ProcessPoolExecutor
    executor=ProcessPoolExecutor(5)
    runs={}
    for seed in (771,772,773):
        for a in (other if seed==771 else ())+('A5F','A5R'):
            g=f'holdout_{seed}_{a}'
            folder=(p6 if a=='A5F' else p6/'external')/'eval'/g
            runs[g]=executor.submit(analyze,folder,a,seed,seed==771 and a!='A5R')
    train={a:executor.submit(training,a) for a in other}
    out=dict(training=train,holdout={},repair={})
    panel=None
    pairs=[]
    for seed in (771,772,773):
        for a in (other if seed==771 else ())+('A5F','A5R'):
            g=f'holdout_{seed}_{a}'
            folder=(p6 if a=='A5F' else p6/'external')/'eval'/g
            info,starts=runs[g].result()
            print(g,info,flush=True)

            identities={k:v[:-1] for k,v in starts.items()}
            if panel is None:
                panel=identities
            assert identities==panel
            out['holdout'][g]=info
            if a=='A5F':
                original=starts
                digest=info['weight']
            if a=='A5R':
                assert digest==info['weight']
                delta=[int(v[-1]==2)-int(original[k][-1]==2) for k,v in sorted(starts.items())]
                out['repair'][seed]=dict(gained=delta.count(1),lost=delta.count(-1))
                pairs.append(delta)
    maps=np.array([panel[k][1] for k in sorted(panel)])
    gain=np.array(pairs).mean(axis=0)
    map_gain=np.array([gain[maps==m].mean() for m in np.unique(maps)])
    assert len(map_gain)==20
    draws=np.random.default_rng(876006).choice(map_gain,(50000,20)).mean(1)
    out['repair']['delta_pp']=100*map_gain.mean()
    out['repair']['paired_map_bootstrap_ci95_pp']=np.percentile(100*draws,[2.5,97.5]).tolist()
    for a in other:
        train[a]=train[a].result()
        assert out['holdout']['holdout_771_'+a]['weight']==train[a]['weight']
    executor.shutdown()
    dst=p6/'analysis'/'external_diagnosis.json'
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(dst.read_text())


if __name__=='__main__':
    main()
