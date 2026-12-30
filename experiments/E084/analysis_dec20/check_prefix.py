import sys,os
sys.path.insert(0,os.getcwd())
from e83_branch import *
torch.set_num_threads(1)
def probe(j):
 r,c,t,i,ids,k=j
 with np.load(m.OUT/'train/menus'/(c['case']+'.npz')) as f:h,x,n,sel=[f[z] for z in ['h','x','n','j']]
 ps={a:m.planner(c) for a in range(2)}
 tr=m.run(c,2,ps,t+1)
 for b,(hh,xx,_,j,_) in enumerate(m.records(ps)):
  if not np.allclose(hh,h[b],atol=1e-5,rtol=0):return r,'obs',b//2,np.max(abs(hh-h[b]))
  if len(xx)!=n[b]:return r,'count',b//2
  if not np.allclose(xx,x[b,:n[b]],atol=1e-5,rtol=0):return r,'x',b//2,np.max(abs(xx-x[b,:n[b]]))
  if j!=sel[b]:return r,'pick',b//2
 return r,'OK' if len(tr['logs'])==t+1 else 'early',len(tr['logs']),t
jobs={j[0]:j for j in schedule()}
with ProcessPoolExecutor(8) as p:
 for f in as_completed([p.submit(probe,jobs[r]) for r in [402,1844,819,164,1677,130,485,1310]]):print(f.result(),flush=True)
