"""Posthoc checks on existing trajectories and labels. No policy calls."""
import sys, csv, json, math
import numpy as np
import multiprocessing as mp
from analyze import root,out,save,load,code
sys.path[:0]=[str(code),str(code.parent)]
from solvers.disc_geometry import static_gap, pair_gap
def train():
    z=np.load(root/'value/dataset.npz')
    m=load(root/'value/fit/metrics.json')
    mask=np.isin(z['maps'],m['train']['maps'])
    y=z['y'][mask]
    o=z['outcomes'][mask]
    a,b=np.triu_indices(4,1)
    gaps=np.abs(y[:,a]-y[:,b])
    ok=z['valid'][mask]
    valid=ok[:,a]&ok[:,b]&(gaps>1.e-6)
    weight=np.minimum(1.,gaps/m['gap_scale'])*valid/np.maximum(1,valid.sum(1,keepdims=True))
    cap,veto=[(o[:,a,k]!=o[:,b,k])&valid for k in (0,1)]
    dist=valid&~cap&~veto
    peer=z['x'][z['valid']][:,m['feature_names'].index('peer_present')]
    d=dict(train=int(mask.sum()),pairs=int(valid.sum()),distance_only=int(dist.sum()),distance_weight=float(weight[dist].sum()/weight.sum()),
        changing_capture=int(cap.any(1).sum()),changing_veto=int(veto.any(1).sum()),pure_dist_states=int((dist.any(1)&~(cap|veto).any(1)).sum()),
        time_min=int(z['cycle'].min()),time_max=int(z['cycle'].max()),late_train=int((z['cycle'][mask]>=50).sum()),peer_present=int((peer==1).sum()))
    print(d)
    (out/'labels.json').write_text(json.dumps(d,indent=2)+'\n')
def one(case):
    rows=[]
    baseline=None
    for arm in ('F2','V1','safe05','B2','S9','F1','F0'):
        folder=root/'eval'/('value' if arm=='V1' else 'dev')/arm/case
        run=load(folder/'run.json')
        s=run['summary']
        with np.load(folder/'motion.npz') as z:
            p=z['history'][:,:,0,:].copy()
            boxes=z['boxes']
        if baseline is None:baseline=p[:101]
        np.testing.assert_allclose(p[0],baseline[0],atol=1e-9,rtol=0)
        init=min([static_gap(p[:1,i],boxes) for i in (2,3)]+[pair_gap(p[:1,i],p[:1,j]) for i in (2,3) for j in range(i)])
        wall=min(s['gaps']['static'][k] for k in ('P0','P1'))
        peer=s['gaps']['pairs']['P0-P1']
        target=min(v for k,v in s['gaps']['pairs'].items() if k.startswith('E') and 'P' in k)
        # First full second following the capture, sampled every .01s up to timeout.
        events=s['events']
        rest=''
        if len(events)==1:
            i=1-events[0]['evader']
            t=100*(int(events[0]['time'])+1)
            if t<len(p):rest=float(np.linalg.norm(p[t:,2:]-p[t:,i,None],axis=2).min())
        delta=float(np.linalg.norm(p[100,2:]-baseline[100,2:],axis=1).max())
        changes=0
        valid=0
        if arm in ('F2','V1'):
            for l in run['logs']:
                for v in ('P0','P1'):
                    c=[x for x in l['local'][v]['candidates'] if not x['reason']]
                    if not c:continue
                    valid+=1
                    def pick(k):return max(c,key=lambda x:x[k])['index']
                    changes+=int(pick('score')!=pick('f1' if arm=='F2' else 'f2'))
        rows.append(dict(case=case,arm=arm,init_gap=init,wall=wall,peer=peer,target=target,
                under05=int(min(wall,peer,target)<.05),single=int(len(events)==1),nearest_remaining=rest,first_second_delta_F2=delta,
                choices=valid,changed_from_F1_if_F2_or_F2_if_V1=changes))
    return rows
if __name__=='__main__':
    train()
    with mp.get_context('fork').Pool(7) as pool:
        a=sum(pool.map(one,sorted(p.name for p in (root/'eval/value/V1').glob('e87p4d*'))),[])
    assert len(a)==840
    save('diagnostics.csv',a)
    for k in ('V1','F2','safe05','B2','S9','F1','F0'):
        r=[x for x in a if x['arm']==k]
        clear=[x for x in r if x['init_gap']>=.05]
        distances=[x['nearest_remaining'] for x in r if x['nearest_remaining']!='']
        print(k, 'n, close, wall/peer/target, close after clean start, N clean starts, #single, distances available, >2m, >4m, changed, valid, divergence, median',
           len(r),sum(x['under05'] for x in r),[sum(x[j]<.05 for x in r) for j in ('wall','peer','target')],
           sum(x['under05'] for x in clear),len(clear),sum(x['single'] for x in r),len(distances),sum(x>2 for x in distances),sum(x>4 for x in distances),
           sum(x['changed_from_F1_if_F2_or_F2_if_V1'] for x in r),sum(x['choices'] for x in r),sum(x['first_second_delta_F2']>1e-6 for x in r), np.median([x['first_second_delta_F2'] for x in r]))
