"""Run in analysis_1228/next, based on recorded messages only. No simulation or training."""
from pathlib import Path
import pandas as pd
import numpy as np
d=pd.concat([pd.read_csv('spacing_'+machine+'.csv') for machine in ('main','titan')],ignore_index=True)
r=pd.concat([pd.read_csv('../'+machine+'.csv') for machine in ('main','titan')],ignore_index=True)
key=['arm','seed','case']
assert len(d)==12000 and not d.duplicated(key).any() and d.groupby('arm').size().eq(600).all()
check=d.merge(r,on=key,validate='one_to_one')
assert len(check)==12000 and (check['map']==check.layout).all() and (check.won==check.captures.eq(2)).all()
assert np.allclose(check.first_x,check.first_y) and np.allclose(check.double_x,check.double_y)
assert (check.argmin_s<check.double_x).all()
pd.testing.assert_frame_equal(d[d.arm=='A4'].drop(columns='arm').reset_index(drop=True),d[d.arm=='D5'].drop(columns='arm').reset_index(drop=True))
b=d[d.arm=='B2'].merge(pd.read_csv('b2.csv'), on=['seed','case','map'],suffixes=('','_to_evader'),validate='one_to_one')
assert len(b)==600 and (b.won==b.wins).all() and (b['first']==b.first_s).all()
stats=[]
for arm,x in d.groupby('arm'):
    for radius in [.1,.2,.3,.4,.5,.6,.8,1.]:
        hit=x.min_m<radius
        pre=x.pre_min_m<radius
        post=x.post_min_m<radius
        assert (hit==(pre|post)).all()
        stats.append(dict(arm=arm,n=len(x),hypothetical_center_distance_m=radius,original_doubles=x.won.sum(),
           below_in_game=hit.sum(),below_before_first=pre.sum(),below_after_first=post.sum(),
           below_both=(pre&post).sum(),doubles_below=x[hit].won.sum(),
           doubles_not_below=x[~hit].won.sum(),pct_doubles_not_below=100*x[~hit].won.sum()/len(x)))
s=pd.DataFrame(stats)
s.to_csv('sensitivity.csv',index=False,float_format='%.3f')
print(s[s.hypothetical_center_distance_m==.3].round(2).to_string(index=False))
f=b[b.won==0]
print('failure first by 30 / had clear <2m / joint block >=10 samples / #unique starts', (f['first']<=30).sum(),(f.post_min_clear_m<2).sum(),(f.longest_joint_block_ticks>=10).sum(),f.case.nunique())
print('B2 seeds\n',b.groupby('seed').apply(lambda x: pd.Series({'won':x.won.sum(),'below':(x.min_m<.3).sum(),'retained':x[x.min_m>=.3].won.sum()}),include_groups=False))
print('B2 min distance 0.3m - 5 Hz samples', (b.min_m<.3).sum(), 'repeated hits',(b.hits_under_30cm>=2).sum(),'end-of-cycle only, incl terminal',(b.min_team_sep_m<.3).sum())
print('0.3m after first by outcome',pd.crosstab(b.post_min_m.lt(.3),b.won))
print('both events occur (possibly at different times) among 99 failures',((f.post_min_m<.3)&(f.post_min_clear_m<2)).sum())
print('0.3m before/after first',pd.crosstab(b.pre_min_m.lt(.3),b.post_min_m.lt(.3)))
print(s[s.arm=='B2'].round(2).to_string(index=False))
win=pd.read_csv('windows.csv')
t=b.merge(win,on=['seed','case','map'],validate='one_to_one')
assert len(t)==600 and (t.duration_pre+t.duration_post==t.ticks).all()
assert (t.hits_pre+t.hits_post==t.hits_under_30cm).all() and (t.won.sum()==501)
print('risk by phase before/after (sample share, pct)',100*t.hits_pre.sum()/t.duration_pre.sum(),100*t.hits_post.sum()/t.duration_post.sum())
print('>=6 consecutive <.30 samples and >=26',sum(t.longest_streak>=6),sum(t.longest_streak>=26))
print('matched 10s window (eligible, pre,post)',sum(t.equal10),sum(t.pre10>0),sum(t.post10>0))
print('failure at 30s split',pd.crosstab(t['first'].le(30),t.won))
t.sort_values(['won','longest_streak'],ascending=[True,False]).to_csv('B2_cases.csv',index=False)
