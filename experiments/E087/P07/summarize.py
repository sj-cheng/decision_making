"""Summarize P07 and map-paired bootstrap comparisons (development only)."""
import numpy as np
import pandas as pd
from inspect_results import OUT,ROOT,load,PLAN,RADIO

METRICS='first double clean clean20 clean10 clean30 clean50 all_clean new20 veto_case brake2 double_s'.split()
COUNTS='first double clean clean20 clean10 clean30 clean50 all_clean eligible new20 new_static new_peer new_opponent veto_case veto peer_veto reserve brake2 win_no_reserve near seen'.split()
CONDITIONS=['clean10','loss10','loss30','delay300','delay500','outage','mixed','off']


def pairs():
    for a in ('V2','V2fix','F2','F2fix','F2spread','F2spreadfix'):
        for mode in CONDITIONS:yield a+'__'+mode,a
        yield a+'__outage',a+'__loss30'
    for s in ('','fix'):
        for rule in ('F2','F2spread'):
            for mode in ['']+['__'+k for k in CONDITIONS]:
                yield 'V2'+s+mode,rule+s+mode
    for floor in ('_floor20','_floor30'):
        for other in ('V2','V2fix','F2'+floor,'F2spread'+floor):
            yield 'V2'+floor,other
    yield 'V2_floor30','V2_floor20'
    yield 'V2fix','V2'
    yield 'V2','V2_without_peer_features'
    yield 'V3','V2'
    for i in (0,1):
        a=f'V3_P{i}'
        yield a+'_all',a+'_first_disagreement'
        yield a+'_all','V2'
        yield a+'_first_disagreement','V2'
        yield 'V3',a+'_all'


def intervals(df):
    values={}
    for arm,d in df.groupby('arm'):
        assert len(d)==120 and d.map_hash.nunique()==12 and d.groupby('map_hash').size().eq(10).all()
        values[arm]=d.sort_values(['map_hash','case'])[METRICS].to_numpy()
    rng=np.random.default_rng(877701)
    weights=rng.multinomial(12,[1/12]*12,size=100000)/12
    results=[]
    def compare(a,b,x,y):
        grp=(x-y).reshape(12,10,-1).mean(axis=1)
        lo,hi=np.quantile(weights@grp,[.025,.975],axis=0)
        for j,m in enumerate(METRICS):
            scale=1 if m=='double_s' else 100
            results.append(dict(a=a,b=b,metric=m,delta=scale*grp[:,j].mean(),low=lo[j]*scale,high=hi[j]*scale,
                                maps_greater=int((grp[:,j]>0).sum()),maps_less=int((grp[:,j]<0).sum()),
                                games_greater=int((x[:,j]>y[:,j]).sum()),games_less=int((x[:,j]<y[:,j]).sum())))
    for a,b in pairs():
        compare(a,b,values[a],values[b])
    for mode in CONDITIONS:
        for f in ['','fix']:
            diff=lambda p:values[p+f+'__'+mode]-values[p+f]
            for rule in ('F2','F2spread'):
                compare('V2'+f+' change '+mode,rule+f+' change '+mode,diff('V2'),diff(rule))
    for phase in ('all','first_disagreement'):
        tag='mean_P0_P1_'+phase
        values[tag]=(values['V3_P0_'+phase]+values['V3_P1_'+phase])/2
        compare(tag,'V2',values[tag],values['V2'])
    compare('mean_P0_P1_all','mean_P0_P1_first_disagreement',values['mean_P0_P1_all'],values['mean_P0_P1_first_disagreement'])
    # Exploratory factorial contrast. Keep both role permutations on the same start.
    compare('V3+V2','V3_P0_all+V3_P1_all',values['V3']+values['V2'],
            values['V3_P0_all']+values['V3_P1_all'])
    return pd.DataFrame(results)


def main():
    d=pd.read_csv(OUT/'episodes.csv')
    assert len(d)==8400 and not d.duplicated(['case','arm']).any()
    for name,row in load(ROOT/'meta/main-scores.json').items():
        df=d[d.arm==name]
        assert len(df)==row['games']==120 and not row['replay_mismatch']
        for k in ('first','double','clean','cycles','veto'): assert df[k].sum()==row[k]
    g=d.groupby('arm')
    sums=g.sum(numeric_only=True)
    tab=sums[COUNTS].copy()
    tab['games']=g.size()
    tab['peer_veto_case']=g.peer_veto.agg(lambda z:(z>0).sum())
    for seconds in range(10,81,10):
        tab[f'by{seconds}']=(d.double*(d.double_s<=seconds)).groupby(d.arm).sum()
    tab['time80']=g.double_s.mean()
    tab['first80']=g.first_s.mean()
    tab['m_per_car_s']=sums.step_m/(2*sums.cycles)
    tab['slow_pct']=50*sums.slow/sums.cycles
    tab['goal_progress']=sums.goal_gain/(2*sums.cycles)
    tab['post_blind_pct']=100*sums.post_blind/sums.post
    tab['f2_regret']=sums.f2_regret/(2*sums.cycles-sums.reserve)
    tab['policy_pct']=50*sums.policy/sums.cycles
    tab['veto_per100']=100*sums.veto/sums.cycles
    tab['missing_pct']=100*sums.missing/sums.slots
    tab['stale_pct']=100*sums.old/sums.slots
    tab['drop_pct']=7100*sums.dropped/sums.bytes_sent
    tab['min_gap']=g.gap.min()
    tab.loc[tab.index.str.startswith('A'),['goal_progress','policy_pct','f2_regret']]=np.nan
    tab.round(6).to_csv(OUT/'totals.csv')
    intervals(d).round(5).to_csv(OUT/'paired.csv',index=False)
    d.groupby(['arm','layout'])[COUNTS].sum().to_csv(OUT/'by_map.csv')
    e=sums.loc[sums.index.str.startswith('A')]
    ext=e[['first','double','seen','near','seen_actions','total_actions','direct','mapped','fallback']].copy()
    for k in ('requested_dot','mapped_dot','actual_dot','mean_dot','requested_toward','mapped_toward','visible_direct'):
        ext[k]=e[k]/e.seen_actions
    for k in ('direct','mapped','fallback'):ext[k+'_pct']=100*e[k]/e.total_actions
    ext.round(6).to_csv(OUT/'external.csv')
    sums.loc[sums.index.str.startswith('V3_P'),['subs','first_change','executed','delta_captures_3','delta_captures_8','double','clean','clean20']].to_csv(OUT/'feedback.csv')
    print(tab.loc[~tab.index.str.contains('__')|tab.index.str.startswith('V2__'),
                  'double clean clean20 all_clean new20 new_static new_peer new_opponent veto_case veto peer_veto brake2 time80 m_per_car_s slow_pct'.split()].round(2).to_string())


if __name__=='__main__':
    main()
