import torch, numpy as np,json
torch.set_num_threads(2)
torch.set_grad_enabled(False)
from e81_eval import model,Scores,Waypoints
from e81_models import OUT,OLD,SEEDS,prepare
h,x,n,j,y,f=prepare('valid')
idx=torch.arange(len(n)); ok=torch.arange(8)[None]<n[:,None]
t=x[idx,j]
def rate(z):return round(z.float().mean().item(),4)
print(len(h), 'geo j match',rate(x[:,:,42].masked_fill(~ok,-1e9).argmax(1)==j),'n<=4',rate(n<=4),'j<4',rate(j<4),'fresh',rate(y[:,8::3]>0),'duration',t[:,38].min(),t[:,38].max())
with np.load(OLD/'B_valid.npz') as d:
 ha,xa,ya=[torch.tensor(d[k]) for k in ('h','b','y')]
print('A',xa.shape,ya.shape,'same result',rate(ya[:,:,0].std(1)==0),'geo ==0',rate(xa[:,:,42].argmax(1)==0),'base',ya[:,0,0].sum(),'best',ya[:,:,0].max(1).values.sum())
for g in 'ACEFGHD':
 rec=json.loads((OUT/g/'selected.json').read_text());print(g,np.mean(rec['loss'],1).round(5))
 for s in SEEDS:
  m=model(g,s,rec['index'])
  if g in 'AE':
   z=Scores(m)(ha,xa)
   u=z.argmax(1);new=ya[torch.arange(len(u)),u,0];orig=ya[:,0,0]
   print('branch4',s,'changes',int((u!=0).sum()),'rescued',int((new>orig).sum()),'lost',int((new<orig).sum()))
  if g in 'ACEF':
   z=Scores(m)(h,x).masked_fill(~ok,-1e9)
   print('match',s,rate(z.argmax(1)==j))
   if g=='C':
    a=m(h,x)[1]
    print('peer error',[(a[:,k*2:2*k+2]-y[:,k*2:2*k+2]).norm(dim=-1)[y[:,4+k]>0].mean().item() for k in (0,1)])
  if g=='G':
   z=m(h).sigmoid().flatten()>.8
   print('4',s,rate(z),'j>=4 if 4',rate(j[z]>=4),'j>=4 if 8',rate(j[~z]>=4))
  if g in 'HD':
   p=m(h)[:,:20].reshape(-1,4,5)
   e=(p[:,:,:2]-t[:,None,:2]).norm(dim=2)
   chosen=p[:,:,4].argmax(1)
   print(s,'point err',rate(e[idx,chosen]),rate(e.min(1).values),'best chosen',rate(e.argmin(1)==chosen),'best <0.3',rate(e.min(1).values<.3),'chosen <0.3',rate(e[idx,chosen]<.3))

tt=x[idx,j,50:].reshape(-1,2,6)
hv=h[:,:,[268,274]].amax(1)
missing=((tt[:,:,5]>0)&(hv==0)).any(1)
print('track in teacher but not 4',missing.sum(), 'no track', (hv.sum(1)==0).sum(), 'pos',rate(tt[:,:,5]>0))
for g in 'ACEFH':
 for v in range(3):
  metrics=[]
  for s in SEEDS:
   m=model(g,s,v)
   if g=='H':
    p=m(h).reshape(-1,4,5)
    er=(p[:,:,:2]-t[:,None,:2]).norm(dim=2)
    e=er[idx,p[:,:,4].argmax(1)]
    metrics.append([rate(e),rate(e[missing]),rate(e[~missing]),rate(er.min(1).values)])
   else:
    z=Scores(m)(ha,xa)
    u=z.argmax(1);new=ya[torch.arange(len(u)),u,0];orig=ya[:,0,0]
    z=Scores(m)(h,x).masked_fill(~ok,-1e9)
    metrics.append([int((u!=0).sum()),int((new>orig).sum()),int((new<orig).sum()),rate(z.argmax(1)==j)])
  print(g,v,np.mean(metrics,0).round(4))
