"""Compare P06 holdout records paired by map, start and training seed.
Run after audit.py. With --quick, use cached run summaries for a preliminary view.
"""
import sys, json
from collections import defaultdict
import numpy as np
import pandas as pd
from audit import load, out, p, p5, sha

def quick():
    rows=[]
    for root in [p/'eval',p/'external/eval']:
        for f in sorted(root.glob('holdout_*/*/*/run.json')):
            with f.open('rb') as s:d=json.JSONDecoder().raw_decode(s.read(8192).decode().split('"summary": ',1)[1])[0]
            v=sum(d['vetoes'].get(k,0) for k in ('P0','P1'))
            e=sum(d['vetoes'].get(k,0) for k in ('E0','E1'))
            g=d['gaps']
            wall=min(g['static'][k] for k in ('P0','P1'))
            gap=min(wall,min(x for k,x in g['pairs'].items() if 'P' in k))
            ev=d['events']
            n=len(ev)
            r=sum(d['choices'][a].get('reserve',0) for a in ('P0','P1'))
            rows.append(dict(case=d['case'],map_hash=d['map_hash'],seed=d['seed'],case_seed=d['case_seed'],arm=d['arm'],
              double=int(n==2),clean=int(n==2 and not v),all_clean=int(n==2 and not v+e),cycles=d['cycles'],
              no_fallback=int(n==2 and not v+r),first=int(n>0),veto=v,eveto=e,any_p=int(v>0),reserve=r,p_gap=gap,p_static=wall,
              first_s=ev[0]['time'] if n else 80,double_s=ev[-1]['time'] if n==2 else 80))
    assert len(rows)==10800
    return pd.DataFrame(rows)

def derived(d):
    d=d.copy()
    d['reserve_game']=(d.reserve>0).astype(int)
    d['below20']=(d.p_gap<.02).astype(int)
    d['wall20']=(d.p_static<.02).astype(int)
    d['single_s']=d.double_s-d.first_s
    for t in (10,15,20,30,50):
        d[f'clean{t}']=d.clean*(d.p_gap>=t/1000)
    return d

def totals(data,keys):
    counts='first double clean all_clean no_fallback clean10 clean15 clean20 clean30 clean50 below20 wall20 any_p reserve_game reserve veto eveto cycles'.split()
    g=data.groupby(keys,sort=False)
    result=g[counts].sum()
    result.insert(0,'games',g.size())
    result['veto_per100']=result.veto*100/result.cycles
    result['gap_median_cm']=g.p_gap.median()*100
    result[['first_s','double_s','single_s']]=g[['first_s','double_s','single_s']].mean()
    return result.round(5)

metrics='double clean all_clean no_fallback clean10 clean15 clean20 clean30 clean50 below20 wall20 first any_p reserve_game first_s double_s single_s'.split()
def pair(table,keys,replicates):
    results=[]
    for a,b in keys:
        ids=['map_hash','case','case_seed','seed']
        x,y=[table[table.arm==m].sort_values(ids) for m in (a,b)]
        assert not x.duplicated(ids).any() and x[ids].equals(y[ids].set_axis(x.index))
        n=len(replicates[0])
        assert (x.groupby('map_hash').size()==30).all() and len(x)==n*30
        scale=np.array([1 if m.endswith('_s') else 100 for m in metrics])
        A,B=x[metrics].to_numpy(),y[metrics].to_numpy()
        D=(A-B).reshape(n,30,-1).mean(1)*scale
        lo,hi=np.quantile((replicates@D)/n,[.025,.975],axis=0)
        for j,m in enumerate(metrics):
            binary=not m.endswith('_s')
            results.append(dict(a=a,b=b,metric=m,units='pp' if binary else 's',games=len(x),
                A=A[:,j].mean()*scale[j],B=B[:,j].mean()*scale[j],delta=D[:,j].mean(),
                low95=lo[j],high95=hi[j],maps_higher=(D[:,j]>0).sum(),maps_lower=(D[:,j]<0).sum(),
                only_a=(A[:,j]>B[:,j]).sum() if binary else '',only_b=(A[:,j]<B[:,j]).sum() if binary else ''))
    return pd.DataFrame(results).round(4)

def bootstrap(n):
    return np.random.default_rng(876060+n).multinomial(n,np.full(n,1/n),size=100000).astype(float)

def run(preview=False):
    raw=quick() if preview else pd.read_csv(out/'episodes.csv').query("panel=='holdout'")
    d=derived(raw)
    stats=totals(d,['arm'])
    print(stats[['games','first','double','clean','all_clean','no_fallback','clean20','clean50','below20','wall20','any_p','reserve_game','veto_per100','first_s','double_s']].to_string())
    if preview:return
    assert len(d)==10800
    stats.to_csv(out/'totals.csv')
    totals(d,['arm','seed']).to_csv(out/'by_seed.csv')
    totals(d,['arm','layout']).to_csv(out/'by_map.csv')
    for suffix in ('','fix'):
        arms=[m+suffix for m in ('V2','V3','V3short','V3mask','V3team','F2','F2spread')]
        menus=d[d.arm.isin(arms)].pivot(index=['case','seed'],columns='arm',values='menu')
        assert menus.notna().all().all() and (menus.nunique(axis=1)==1).all() and len(menus)==600
    common=[('V2','F2'),('V2','V2fix'),('V2','B2-common'),('V2','A5F'),('V2','F2fix'),('V2fix','F2'),('B2-common','A5F')]
    pairs=common+[('A5R','A5F'),('B2-common','A5R'),('V2','A5R'),('V2fix','A5R')]
    for suffix in ('','fix'):
        for a,b in [('V2','F2'),('V2','F2spread'),('F2spread','F2'),('V3short','V2'),('V3','V2'),
                    ('V3team','V2'),('V3','V3short'),('V3team','V3'),('V3','V3mask'),('V3short','F2')]:
            if (a+suffix,b+suffix) not in pairs:pairs.append((a+suffix,b+suffix))
    bs=bootstrap(20)
    paired=pair(d,pairs,bs)
    paired.to_csv(out/'paired.csv',index=False)
    print(paired.query("metric=='double'").to_string(index=False))
    # Replication over two panels with unchanged weights. P05 serves as historical context.
    old=derived(pd.read_csv(p5/'analysis/episodes.csv').query("panel=='holdout'"))
    assert not set(old.map_hash)&set(d.map_hash)
    stable=['F2','V2','V2fix','B2-common','A5F']
    for a in stable:
        for seed in (771,772,773):
            name=f'holdout_{seed}_{a}'
            x,y=(load(root/'eval'/name/'manifest.json') for root in (p5,p))
            assert all(x[k]==y[k] for k in ('weight','ranker','seed','arm'))
    pooled=pd.concat([old[old.arm.isin(stable)][d.columns],d[d.arm.isin(stable)]],ignore_index=True)
    totals(pooled,['arm']).to_csv(out/'two_panels.csv')
    pair(pooled,[q for q in common if set(q)<=set(stable)],bootstrap(40)).to_csv(out/'paired_two_panels.csv',index=False)
    # Diagnostic filters on executed trajectories. The denominator is always all starts.
    curve=[]
    for arm,g in d.groupby('arm'):
        for t in range(51):
            mask=g.p_gap>=t/1000
            curve.append(dict(arm=arm,mm=t,games=len(g),**{k:int(g.loc[mask,k].sum()) for k in ['double','clean','all_clean','no_fallback']}))
    pd.DataFrame(curve).to_csv(out/'clearance.csv',index=False)

if __name__=='__main__':
    run('--quick' in sys.argv)
