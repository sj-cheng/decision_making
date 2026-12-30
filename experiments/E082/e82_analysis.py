from pathlib import Path
import sys

_CRUISE = Path(__file__).resolve().parents[2] / "code" / "legacy_runs"
sys.path.insert(0, str(_CRUISE))

from e80_peer import CASES
import json, csv,numpy as np
from experiment_paths import output as experiment_output

root = experiment_output("E082")
cs=sorted(json.loads((CASES/'cases.json').read_text()),key=lambda c:(c['layout'],c['case']))
assert [c['layout'] for c in cs]==list(np.repeat(np.arange(20),10))
summary=json.loads((root/'complete.json').read_text())
def read(p):return json.loads(p.read_text())
def save(name,rows):
 with (root/name).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
metrics=[];D={};R={}
for g in ['zero','comm','il','E8','81G','81H','81E']+list("ABCDEFHIJKL"):
 rows=[]
 for s in (771,772,773):
    if g in ('zero','comm','il'):p=CASES.parent/'results'/({'zero':'set8_p0','comm':'set8_p2','il':f'il_{s}_p2'}[g])
    elif g=='E8':p=experiment_output('E080')/'E/results'/f'E8_{s}'
    elif g.startswith('81'):p=experiment_output("E081")/g[-1]/'results'/f'{g[-1]}_{s}'
    else:p=root/g/'results'/f'{g}_{s}'
    assert len(list(p.glob("*.json")))==200
    for c in cs:
        r=read(p/(c['case']+'.json'))
        assert (r['case'],r['layout'])==(c['case'],c['layout'])
        if len(g)==1:assert r['arm']==f'{g}_{s}'
        rows.append(r)
 def total(k):return sum(r.get(k,0) for r in rows)
 cap=np.array([r['captures'] for r in rows])
 a=(cap==2).astype(int)
 D[g]=a;R[g]=rows
 den=total('cycles')*2
 rt=lambda k:round(total(k)/max(1,den),5) if all(k in r for r in rows) else None
 time=lambda k:round(total(k)/600,2)
 p95=lambda host:round(np.percentile([x for r in rows if r.get('host')==host for x in r['latency']],95),1) if len(g)==1 and any(r.get('host')==host for r in rows) else None
 div=3 if g in ('zero','comm') else 1
 metrics.append(dict(group=g,N=600//div,first=sum(cap>0)//div,by40=sum(r['double']<=40 for r in rows)//div,double=sum(a)//div,pct=round(a.mean()*100,2),seeds='/'.join(map(str,a.reshape(3,200).sum(1)[:3//div])),coll=total('collisions')//div,first_s=time('first'),double_s=time('double'),checks=rt('checks'),modify=rt('modified'),fallback=rt('fallbacks'),low=rt('low'),p95main=p95('primary'),p95titan=p95('secondary')))
 if len(g)==1:
    assert all(summary[f'{g}_{s}']['double']==int(v) for s,v in zip((771,772,773),a.reshape(3,200).sum(1)))
 print(*metrics[-1].values())
 if g=='K':print('K',total('extra_bytes'),total('intent_flips'),total('uses'),den,sum(r['intent_flips']>0 for r in rows))
save('analysis_summary.csv',metrics)
boot=np.random.default_rng(82).integers(20,size=(50000,20))
comp=[]
for g,y in [('B','C'),('D','C'),('L','C'),('F','C'),('K','J'),('I','H'),('H','81H'),('I','81H'),('E','81E'),('A','81G'),('A','E8')]+[(g,'comm') for g in 'ABCDEFJKL']+[(g,'zero') for g in 'ABCDEFJKL']:
 x=D[g]-D[y]; m=x.reshape(3,20,10).mean((0,2))*100
 both=np.array([a['first']<=40 and b['first']<=40 for a,b in zip(R[g],R[y])])
 lo,hi=np.quantile(m[boot].mean(1),[.025,.975]).round(2)
 comp.append(dict(pair=g+'-'+y,wins=sum(x>0),losses=sum(x<0),delta=m.mean().round(2),lo=lo,hi=hi,won_maps=sum(m>0),lost_maps=sum(m<0),both_first40=both.sum(),left=D[g][both].sum(),right=D[y][both].sum()))
 print(*comp[-1].values())
save('analysis_pairs.csv',comp)
print('J K identical timing/caps',sum(all(a[k]==b[k] for k in ('first','double','captures','cycles','checks')) for a,b in zip(R['K'],R['J'])))

