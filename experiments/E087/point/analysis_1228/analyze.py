"""Paired exploratory analysis. Use dm_env_py311 in analysis_1228 after both extracts and merge."""
from pathlib import Path
import json,itertools
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]
out=root/'analysis_1228'
data=pd.concat([pd.read_csv(out/(s+'.csv')) for s in ('main','titan')],ignore_index=True)
keys=['hash','layout','seed','case','case_seed']
assert len(data)==18000 and not data.duplicated(keys+['arm']).any()
assert data.groupby(keys).size().eq(30).all() and data.groupby(['hash','arm']).size().eq(30).all()
assert data.groupby('layout').hash.nunique().eq(1).all() and data.hash.nunique()==20
assert data.groupby('case').case_seed.nunique().eq(1).all() and data.case.nunique()==200
assert data.groupby('case').hash.nunique().eq(1).all()
data['win']=data.captures.eq(2).astype(int)
data['post']=data.double-data['first']
data['first_ok']=data.captures.ge(1).astype(int)
assert data.collisions.sum()==0
g=data.groupby('arm')
tab=g.agg(n=('win','size'),wins=('win','sum'),firsts=('first_ok','sum'),first_s=('first','mean'),post_s=('post','mean'),total_s=('double','mean'))
tab['pct']=100*tab.wins/tab.n
tab['payload_Bps']=g.bytes.sum()/g.cycles.sum()
tab['over_1s_pct']=100*g.calls_over_1s.sum()/(2*g.cycles.sum())
tab['t_plus_2_uniform_error_m']=g.sum_uniform_m.sum()/g.n_pred.sum()
tab['t_plus_2_sent_error_m']=g.sum_intent_m.sum()/g.n_pred.sum()
tab.to_csv(out/'stages.csv',float_format='%.6f')
print(tab.round(3).to_string())
data.groupby(['layout','arm']).win.sum().unstack().to_csv(out/'map_wins.csv')
score=pd.read_csv(root/'all_scores.csv').set_index('arm').sort_index()
assert tab.index.equals(score.index) and len(tab)==30
for a,b in (('pct','double_pct'),('total_s','double_capped_s'),('payload_Bps','payload_bytes_per_team_second')):
    np.testing.assert_allclose(tab[a],score[b])
for s in (771,772,773):
    assert (score['wins'+str(s)]==data[data.seed==s].groupby('arm').win.sum()).all()
w=data.pivot(index=keys,columns='arm',values='win')
ts=data.pivot(index=keys,columns='arm',values='double')
def bymap(frame):
    return frame.groupby(level='hash').mean().sort_index()
def intervals(x):
    v=bymap(x).to_numpy()
    assert len(v)==20
    return np.percentile(np.random.default_rng(870103).choice(v,(50000,20)).mean(axis=1),[2.5,97.5])
def contrast(x,y):
    a=x.split('+');b=y.split('+')
    dif=w[a].mean(axis=1)-w[b].mean(axis=1)
    dur=ts[a].mean(axis=1)-ts[b].mean(axis=1)
    m=bymap(dif)
    lo,hi=intervals(dif)*100
    tlo,thi=intervals(dur)
    return dict(arm=x,control=y,delta_pp=dif.mean()*100,lo=lo,hi=hi,up=(m>1e-10).sum(),tie=(m.abs()<=1e-10).sum(),down=(m< -1e-10).sum(),
        only_arm=(dif>0).sum() if len(a)==1 else None,only_control=(dif<0).sum() if len(a)==1 else None,
        **{f'd{s}':100*v for s,v in dif.groupby(level='seed').mean().items()},
        delta_s=dur.mean(),lo_s=tlo,hi_s=thi)
orig=pd.read_csv(root/'all_paired.csv')
assert len(orig)==29
pairs=list(zip(orig.arm,orig.control))
pairs += [('A2','A1'),('A3','A2'),('B2','B1'),('B5','B4'),('B2','A2'),('B2','A3'),('B2','B5'),('B2','A4'),('B2','D3'),('B5','A2'),('D3','D2'),('D3','D6'),('D3','A2'),('D7','D3'),('D7','D8')]
pairs += [(f'C{i}','A2') for i in range(1,9)]
pairs += [('A2+B2+B5','A1+B1+B4'),('A4+B3+B6','A2+B2+B5'),('A4+B3+B6','A1+B1+B4')]
extra=pd.DataFrame([contrast(a,b) for a,b in pairs])
np.testing.assert_allclose(extra.iloc[:29][['delta_pp','lo','hi','only_arm','only_control']],orig[['delta_pp','low95_maps','high95_maps','only_arm','only_control']],atol=1e-7)
extra.to_csv(out/'comparisons.csv',index=False,float_format='%.5f')
print(extra.round(2).to_string(index=False))
