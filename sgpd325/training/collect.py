from core import *
def init():
 global p,x
 p=r.env('paper')
 with r.contextlib.redirect_stdout(r.io.StringIO()):x=r.make(p,'Policy',512)
def record(i):
 rng=np.random.default_rng(400000+i);p.obstacles=layout(200000+i)
 p.clear_closed_loop_cache()
 st=np.zeros((53,1));st[9:13]=1.;st[8]=rng.integers(0,78)
 if rng.random()<.38:
  st[9+rng.integers(2)]=0;st[11+rng.integers(2)]=0
 for attempt in range(2000):
  pts=rng.uniform(-9.9,9.9,(4,2))
  if rng.random()<.7:
   e=rng.choice(np.where(st[9:11,0]>0)[0]);q=2+rng.choice(np.where(st[11:13,0]>0)[0])
   a=rng.uniform(0,2*np.pi);pts[q]=pts[e]+rng.uniform(1.01,5.5)*np.array([np.cos(a),np.sin(a)])
  st[:8,0]=pts.ravel()
  if p.is_valid(st) and p.min_cross_team_dist(st)>1:break
 else:raise RuntimeError
 p._update_observation_memory(st,st,0.)
 x._cpp_problem=None
 cpp.seed_solver(x.solver_wrapper,600000+i)
 cpp.record(x.solver_wrapper,512)
 res=x.search(p,st,turn=2)
 assert res.success and res.num_visits==512
 a=cpp.samples(x.solver_wrapper)
 assert a.shape[1]==105 and np.isfinite(a).all()
 return a
def batch(k):
 path=here/'samples'/('%03d.npy'%k)
 if path.exists():return
 arr=np.concatenate([record(i) for i in range(32*k,32*k+32)])
 np.save(str(path)+'.tmp.npy',arr);os.replace(str(path)+'.tmp.npy',path)
if __name__=='__main__':
 (here/'samples').mkdir(exist_ok=True)
 with r.mp.get_context('fork').Pool(76,initializer=init) as pool:
  for n,_ in enumerate(pool.imap_unordered(batch,range(216)),1):
   if n%20==0 or n==216:print(r.time.ctime(),n)
