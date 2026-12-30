"""Descriptive pairing only. Every resample preserves starts within each map."""
import csv
from collections import Counter
from analyze import out,root,save,load
import numpy as np
data={}
for row in csv.DictReader((out/'episodes.csv').open()):
    g,a=row['group'],row['arm']
    tag=a if g in ('value','dev') else g+'/'+a if g in ('tree','fair') else g
    data.setdefault(tag,{})[row['case']]=row
for row in csv.DictReader((root.parent/'parallel3/analysis/external.csv').open()):
    if row['arm']!='A5' or row['budget']!='100000':continue
    data.setdefault('A5old',{})[row['case']]=row

def vector(name,key):
    d=data[name]
    return np.array([float(d[k][key]) for k in sorted(d)])
def layouts(name):
    return sorted({r['map_hash'] for r in data[name].values()})
def keylist(name):
    return sorted((k,r['map_hash'],r['case_seed']) for k,r in data[name].items())
def pick(a):
    h=layouts(a)
    return np.array([h.index(data[a][k]['map_hash']) for k in sorted(data[a])])

def agg(a):
    g=pick(a)
    assert np.all(np.bincount(g)==10)
    def sums(key):return np.bincount(g,weights=vector(a,key))
    t={k:sums(k) for k in ['double','clean','veto','cycles']}
    if a!='A5old':
        t.update({k:sums(k) for k in ['all_clean','first_s','double_s','veto_games','evader_veto','under_1cm','under_5cm']})
        t['at50']=np.bincount(g,weights=(vector(a,'double_s')<=50)*vector(a,'double'))
        t['veto_total']=t['veto']+t['evader_veto']
        t['no_reserve_clean']=np.bincount(g,weights=vector(a,'clean')*(vector(a,'reserve')==0))
    return t

aggs={k:agg(k) for k in data}
boot={n:np.random.default_rng(870407+n).multinomial(n,[1./n]*n,size=100000) for n in (5,12)}
def metric(a,k):
    if k=='veto_rate':return aggs[a]['veto']*100,aggs[a]['cycles']
    if k=='total_rate':return aggs[a]['veto_total']*100,aggs[a]['cycles']
    x=aggs[a][k]
    factor=1 if k.endswith('_s') or 'veto' in k and k!='veto_games' else 100
    return x*factor,np.full(len(x),10.)
def pair(a,b):
    assert keylist(a)==keylist(b)
    metrics=['double','clean','veto_rate']
    if 'A5old' not in (a,b):metrics+=['all_clean','no_reserve_clean','first_s','double_s','at50','veto_games','total_rate','under_1cm','under_5cm']
    for k in metrics:
        x,n=metric(a,k)
        y,m=metric(b,k)
        samples=boot[len(x)]
        gaps=(samples@x)/(samples@n)-(samples@y)/(samples@m)
        gap=x/n-y/m
        lo,hi=np.quantile(gaps,[.025,.975])
        A=x.sum()/n.sum()
        B=y.sum()/m.sum()
        gain=loss=''
        if k in ('double','clean','all_clean','veto_games','under_1cm','under_5cm'):
            diff=vector(a,k)-vector(b,k)
            gain,loss=(diff>0).sum(),(diff<0).sum()
        yield dict(a=a,b=b,maps=len(x),key=k,mean_A=round(A,4),mean_B=round(B,4),delta=round(A-B,4),
                   low95=round(lo,4),high95=round(hi,4),maps_up=int((gap>1e-8).sum()),maps_down=int((gap< -1e-8).sum()),
                   A_only=gain,B_only=loss)

comparisons=[('V1',b) for b in ['B2','safe05','S9','F0','F1','F2']]
comparisons+=[('F1','F0'),('F2','F1'),('safe05','B2'),('S9','B2'),('fair/B2-common','A5old'),
              ('fair/B2-common','tree/A5L3'),('fair/B2-safe','fair/A5-safe'),('fair/B2-safe','fair/B2-common'),
              ('fair/B2','fair/B2-common'),('tree/A5L3','A5old'),('A5F_100000','tree/A5L3')]
results=[row for p in comparisons for row in pair(*p)]
save('paired.csv',results)
bymap=[]
for a in ('B2','safe05','S9','F0','F1','F2','V1','fair/B2-common','tree/A5L3','A5F_100000'):
    for i,h in enumerate(layouts(a)):
        row=dict(method=a,map=next(k.split('_s')[0] for k,r in data[a].items() if r['map_hash']==h))
        for k,t in aggs[a].items():
            row[k]=round(t[i]/10,4) if k.endswith('_s') else int(t[i])
        bymap.append(row)
save('maps.csv',sorted(bymap,key=lambda x:x['map']))
curves=[]
for i in range(81):
    d={'seconds':i}
    for a in ['V1','B2','safe05','S9','F0','F1','F2']:
        d[a]=int(((vector(a,'double_s')<=i)*vector(a,'double')).sum())
    curves.append(d)
save('by_second.csv',curves)
for a in ('V1','safe05','F2','B2','S9','F0','F1'):
    v=aggs[a]
    print(a, {k:round(float(np.sum(z)),3) for k,z in v.items() if not k.endswith('_s')},
          'gap<.05 wall/peer',sum(vector(a,'p_wall')<.05),sum(vector(a,'p_peer')<.05))
