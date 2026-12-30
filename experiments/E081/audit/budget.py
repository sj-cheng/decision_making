from e81_eval import m,e,torch,np
from concurrent.futures import ProcessPoolExecutor
torch.set_num_threads(1)
def work(ix):
 c=m.cases('valid')[ix]
 ps={i:m.planner(c) for i in (0,1)}
 for p in ps.values():
  p.attempts=[]
  def obs_hook(observations,controllers,world,p=p):
   ctrl=next(iter(controllers.values()))
   if not hasattr(ctrl,'probed'):
    ctrl.probed=True
    original=ctrl._expand
    def expand(node,*args,**kwargs):
     class Track(list):
      def append(self,ch):
       ch.attempt=ctrl.evaluations
       super().append(ch)
     node.children=Track()
     original(node,*args,**kwargs)
     p.attempts.append([ch.attempt for ch in node.children])
    ctrl._expand=expand
  old=p.__class__
  def intercept(self,o,ct,w,hook=obs_hook,old=old):
   hook(o,ct,w)
   return old.__call__(self,o,ct,w)
  p.__class__=type('Probed',(old,),{'__call__':intercept})
 tr=m.run(c,2,ps,12)
 u=[]
 with np.load(m.OUT/'valid/menus'/(c['case']+'.npz')) as z:
  for i,p in ps.items():
   for t,(row,counts) in enumerate(zip(p.records,p.attempts,strict=True)):
    j=row[0][3]
    if j<0:continue
    assert len(counts)==len(row[0][1])
    u.append((j<4,counts[j]<=4,j==z['j'][2*t+i]))
 v=np.array(u)
 return [len(v),*v.sum(0).tolist()]
if __name__=='__main__':
 with ProcessPoolExecutor(6) as pool:
  res=list(pool.map(work,[0,1,10,20,30,40]))
  print(res,np.sum(res,0))
