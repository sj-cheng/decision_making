"""Run on primary with the E84 result tree and read-only SSH access to Titan."""
import concurrent.futures
import csv
import json
import os
from pathlib import Path
import subprocess as sp
import sys

import numpy as np

repo = next(p for p in Path(__file__).resolve().parents
            if (p / "code/legacy_runs/experiment_paths.py").is_file())
sys.path.insert(0, str(repo / "code/legacy_runs"))
from experiment_paths import ROUNDS, output

base = output("E084")
home = base / "analysis_dec20"
titan = Path(os.environ.get("DM_TITAN_REPO", str(repo).replace("/data2/", "/data1/", 1)))


def peer_groups():
    for name, methods in (("E084", ("F3", "B5", "B1", "B2", "B3", "B4", "B6", "B7")),
                          ("E083", ("W1", "WM"))):
        results = titan / "current" / ROUNDS[name] / "learned_hmcts32/results"
        for method in methods:
            for seed in (771, 772, 773):
                yield str(results / f"{method}_{seed}")


script='''
import glob, json
for g in GROUPS:
 for f in sorted(glob.glob(g+"/*.json")):
  v=json.load(open(f))
  print(g.split("/")[-1],v["case"],v["captures"],v["first"],v["double"])
'''
groups = list(peer_groups())
ssh = ["ssh", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes",
       "-oUserKnownHostsFile=" + str(Path.home() / ".ssh/e80_known_hosts"),
       os.environ.get("DM_TITAN_HOST", "dm-titan"), "python3 -"]
r = sp.check_output(ssh, input="GROUPS=" + repr(groups) + "\n" + script, text=True)
local = [str(output("E079") / "results" / f"set8_p{n}") for n in (0, 2)]
r += sp.check_output([sys.executable, "-"], input="GROUPS=" + repr(local) + "\n" + script, text=True)
a={}
for line in r.splitlines():
 g,c,n,t,d=line.split()
 a.setdefault(g,{})[c]=[int(n)==2,float(t),float(d)]
assert all(len(v)==200 and set(v)==set(a['set8_p0']) for v in a.values())
if set(a) != {Path(path).name for path in groups + local}:
    raise ValueError("Missing comparison groups. Check E079, E083 and E084 result paths.")
with open(home/'paired_cases.csv','w',encoding='utf-8-sig') as f:
 w=csv.writer(f)
 w.writerow(['method_seed','case','double_win','first_cap80','double_cap80'])
 for g in sorted(a):
  for c,x in sorted(a[g].items()):w.writerow([g,c,*x])
names=sorted(a['set8_p0'])
def arr(g):
 return np.array([[a[g if g in a else g+'_'+str(s)][c] for c in names] for s in [771,772,773]])
rng=np.random.default_rng(84)
idx=rng.integers(20,size=(50000,20))
for g in ['set8_p0','set8_p2','B1','B2','B3','B4','B5','B6','B7','F3','W1','WM']:
 y,t,d=arr(g).transpose(2,0,1)
 print(g,'n',y.sum(),'first_s',round(t.mean(),2),'2nd_s',round(d.mean(),2),'first<=40',(t<=40).sum(),'success|early',int(y[t<=40].sum()),'2nd<=40',(d<=40).sum())
for g,h in [('B5','B3'),('B3','B1'),('F3','WM'),('F3','W1'),('F3','set8_p0'),('B5','set8_p0'),('B5','F3'),('B5','set8_p2')]:
 y,t,d=arr(g).transpose(2,0,1);z,u,e=arr(h).transpose(2,0,1)
 diff=(y-z).mean(0).reshape(20,10).mean(1)
 b=(t<=40)&(u<=40)
 print(g,h,'exclusive',int((y>z).sum()),int((y<z).sum()),'both early',b.sum(),y[b].sum(),z[b].sum(),'map CI',np.round(np.quantile(diff[idx].mean(1),[.025,.975])*100,1),'maps',sum(diff>1e-6),sum(diff<-1e-6))
for g in ['B5','F3','WM']:
 y=arr(g)[:,:,0].sum(0);z=arr("set8_p0")[0,:,0]
 print(g,'3/3 gains',sum((y==3)&(z==0)),'3/3 losses',sum((y==0)&(z==1)),'majority gains',sum((y>=2)&(z==0)),'majority losses',sum((y<=1)&(z==1)))
def read(f):
 v=json.load(open(f))
 return v["index"],v["k"],v["captures"]==2
with concurrent.futures.ThreadPoolExecutor(8) as pool:
 folders = [output("E083") / "branches", base / "repeat0", base / "repeat1"]
 ds = [{(i, k): x for i, k, x in pool.map(read, folder.glob("*_*.json"))} for folder in folders]
ids=sorted({i for i,k in ds[0]})
y=np.load(output("E080") / "B_train.npz")['y'][ids]
z=np.stack([y]+[np.array([[d[i,k] for k in range(8)] for i in ids]).reshape(-1,4,2) for d in ds]).astype(int)
def disjoint(v):
 return (v.max(-2).min(-1)>0)&(v.sum(-1).max(-1)==1)
crit=disjoint(z)
c=crit[0]
print(z.shape,crit.sum(1),np.bincount(crit[1:,c].sum(0)))
for h in [c,~c]:
 w=z[:,h]
 print('sample',len(ids),h.sum(),'stable',((w.max(0)==w.min(0))).sum(),'out of',w[0].size)
 print('agreement vs original', (w[1:]==w[0]).mean((1,2,3)))
 print('critical in 3 repeats',crit[:,h].sum(1))
 print('original winning moves avg score',w[1:,w[0]==1].mean(),'losing moves',w[1:,w[0]==0].mean())
 print('repeat majority',disjoint((w[1:].sum(0)>=2).astype(int)).sum(),'both teams',((w[1:].sum(0)>=2).astype(int).max(1).min(-1)>0).sum())
 same=((w[1:]*w[:1]).max(2).min(-1)>0)
 print('same actions possible',same.sum(1))
print('repeat0 vs repeat1', (z[2]==z[3]).mean(), 'orig E83', (z[0]==z[1]).mean())
with open(home/'branch_repeats.csv','w',encoding='utf-8-sig') as f:
 w=csv.writer(f)
 w.writerow(['train_index','critical_initial','E83_repeat','E84_repeat0','E84_repeat1','original_wins','original_win_to_win_count','original_loss_to_win_count'])
 for j,i in enumerate(ids):
  base=z[0,j]
  w.writerow([i,*crit[:,j].astype(int),base.sum(),(base*z[1:,j]).sum(),((1-base)*z[1:,j]).sum()])
