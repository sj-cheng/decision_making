import numpy as np,json,gzip,csv
from collections import defaultdict
from pathlib import Path
D=defaultdict(dict)
for f in ('main','titan'):
 for line in gzip.open(f+'.jsonl.gz'):
  g,s,c,m,n,d,col,l,pack,t,bad=json.loads(line)
  assert (s,c) not in D[g]
  D[g][s,c]=[m,n==2,d if n==2 else 80,col,l,pack,t,bad]
ref=sorted(D['C1'])
M=np.array([D['C1'][k][0] for k in ref])
assert len(D)==55 and len(ref)==600
S={}
with open('scores.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('arm,n,double_771,double_772,double_773,double_rate_pct,mean_double_capped_80s,collision_positive_episodes,decision_p95_ms,decision_p99_ms,decision_over_1s_pct'.split(','))
 for g,r in sorted(D.items()):
  assert sorted(r)==ref and all(r[k][0]==D['C1'][k][0] for k in ref)
  a=S[g]=np.array([r[k][1] for k in ref],int)
  l=np.array([v for x in r.values() for v in x[4]])
  row=[g,len(a),*a.reshape(3,200).sum(1),round(a.mean()*100,2),round(np.mean([v[2] for v in r.values()]),2),sum(bool(v[3]) for v in r.values()),*np.round(np.percentile(l,[95,99]),1),round(100*(l>1000).mean(),3)]
  print(*row);w.writerow(row)
with open('paired.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('arm,reference,delta_pp,low95_map_boot,high95_map_boot,only_arm,only_reference,maps_up,maps_down,delta_pp_771,delta_pp_772,delta_pp_773'.split(','))
 for g,b in [('C12',b) for b in ['C1','C9','C11','C5','C6','C13','A7']]+[(g,'C1') for g in ['C5','C6','C9','C11','C14','C15']]+[(g,'C5') for g in ['I1','I2']]+[('A7','A1'),('A7','A4'),('A4','A3'),('A4','A1'),('head','BC'),('last2','BC')]+[(g+'_100',g+'_10') for g in ['F1','F2','F3','F8','G1','G2']]:
  v=S[g]-S[b]; d=np.array([v[M==m].mean() for m in sorted(set(M))]);assert len(d)==20
  ci=np.percentile(np.random.default_rng(86).choice(d,(50000,len(d))).mean(1)*100,[2.5,97.5])
  row=[g,b,round(v.mean()*100,2),*np.round(ci,2),sum(v>0),sum(v<0),sum(d>0),sum(d<0),*np.round(v.reshape(3,200).mean(1)*100,2)]
  print(*row);w.writerow(row)
for g in ['E2','E3','E4','E5']:
 a=[json.loads(p.read_bytes()) for p in Path('../team1',g).glob('*.json')]
 print(g,np.mean([x['paired_success'] for x in a]),a[0]['original'])
