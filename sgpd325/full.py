import sys,os,csv,random,contextlib,io,time,json,itertools,multiprocessing as mp
from pathlib import Path
D=Path(__file__).resolve().parent
os.chdir(D/'code')
sys.path.insert(0,os.getcwd())
import numpy as np,torch,benchmark_baselines as b, train_mappo
from cpp.build import bindings as cpp
torch.set_num_threads(1)
old=D.parent/'table3_d47'
repo='/data2/sjc/decision_making'
names=['PO','SO1000','SGPD','SO3000','LB']
pairs=list(itertools.product(names,names))+[(x+str(n),'SO3000') for n in [200,500,3000,5000] for x in ['SO','SGPD'] if x+str(n)!='SO3000']+[(x,'SGPD') for x in ['Policy','Value','NTE','NTE+']]+[('RM',x) for x in ['PO','SGPD','SO3000','LB']]
def count(a,e):return 50 if 'LB' in (a,e) or a.endswith('5000') else 100
def env(mode):
 p=b.get_problem('example8')
 p.use_minco_dynamics=mode=='paper'
 p.current_evader_speed_lim=p.current_pursuer_speed_lim=1.
 if mode=='paper':
  p.evader_speed_lim_range=p.pursuer_speed_lim_range=(1.,1.)
  p.pursuer_acc_lim=p.evader_acc_lim=1.
 p.update_action_lims()
 return p
def make(p,k,n):
 if k=='RM':
  x=b.MAPPOPolicySolver(p,str(D/'mappo_50k_v4.pt'))
  assert x.residual_expert
  return x
 name='Policy Only' if k=='PO' else 'Search Only' if k.startswith('SO') or k=='LB' else 'Search + Learning'
 x=b.build_solver(p,name,repo,n,model_dir=str(D/'l58'),model_iteration=58,beta_policy=0 if k=='Value' else .5,beta_value=0 if k=='Policy' else .5)
 if n and x.solver_settings.beta_value:
  import types
  v=x.create_cpp_value_oracle(types.SimpleNamespace(name='deterministic',path=str(D/'aware.pt')))
  x.value_oracle=v
  x.solver_wrapper=cpp.Solver_Wrapper('C_PUCT_V1',x.solver_settings,x.policy_oracle,v)
 if k.startswith('NTE'):
  a=x.solver_settings
  if k=='NTE':a.C_exp=2.;a.C_pw=1.;a.alpha_pw=.25
  x.solver_wrapper=cpp.Solver_Wrapper('NTE',a,x.policy_oracle,x.value_oracle)
 if n:
  a=x.solver_settings
  pure=k.startswith("SO")
  assert (a.number_simulations,a.search_depth,a.beta_policy,a.beta_value)==(n,100,0 if pure or k=="Value" else .5,0 if pure or k=="Policy" else .5)
 return x
def budget(k):
 if k in ('RM','PO'):return 0
 if k=='LB':return 50000
 return int(''.join(i for i in k if i.isdigit()) or 1000)
class Side:
 def __init__(self,p,k,team,seed):
  self.team=team;self.k=k;self.n=budget(k);self.total=0;self.seen=None
  self.x={}
  for n in ([500,1000] if k.startswith('NTE') else [self.n]):
   key=(mode,k,team[0],n)
   if key not in cache:
    with contextlib.redirect_stdout(io.StringIO()):cache[key]=make(p,k,n)
   x=self.x[n]=cache[key]
   if n:
    cpp.seed_solver(x.solver_wrapper,seed+(500000 if n==1000 and k.startswith('NTE') else 0))
    x._cpp_problem=None
    x._problem_wrapper_for(p)
 def root(self,p,state):
  if self.seen is None:self.seen=state.copy()
  r=state.copy()
  for k in range(4):
   if k in self.team:continue
   scan=state.copy();scan[p.active_idxs[k^1],0]=0
   visible=any(p._visible_cross_team_observation(scan,j) is not None for j in self.team)
   for idx in (p.state_idxs[k],p.vel_idxs[k],p.acc_idxs[k]):
    if visible:self.seen[idx]=state[idx]
    r[idx]=self.seen[idx]
   r[p.memory_idxs[k]]=0
  return r
 def act(self,p,st):
  s=self.root(p,st) if mode=='paper' else st
  live=[i for i in self.team if p.is_active(s,i)]
  if not self.n:return self.x[0].policy(p,s,team=self.team)
  out=np.zeros((8,1));split=self.k.startswith('NTE')
  n=self.n//len(live) if split else self.n
  for i in (live if split else [self.team[0]]):
   res=self.x[n].search(p,s,turn=i)
   assert res.success and res.num_visits==n
   self.total+=n
   for j in ([i] if split else live):
    idx=p.action_idxs[j];out[idx,0]=res.best_action[idx]
  return out
def run(job):
 global mode
 mode,a,e,j=job
 s=j%5;i=j//5;seed=580000+100*s+(i%100)+10000*(i//100)
 p=env(mode)
 if mode=='paper':
  p.obstacles=list(np.array(maps[j%250]));st=starts[j].copy()
 else:st=hist[s,i].copy()
 assert p.is_valid(st) and not p.is_terminal(st) and p.min_cross_team_dist(st)>4
 pu=Side(p,a,p.pursuers,seed);ev=Side(p,e,p.evaders,seed+100000)
 ms=0.;first=0
 for t in range(1,81):
  u=ev.act(p,st)
  t0=time.perf_counter()
  v=pu.act(p,st)
  targets=st[4:8]+v[4:8]
  ms+=(time.perf_counter()-t0)*1000
  u[4:]=v[4:]
  assert np.isfinite(u).all() and abs(u).max()<=1.00001
  st=p.step(st,u,1.)
  c=2-int(st[9:11].sum())
  if c and not first:first=t
  if p.is_terminal(st):break
 assert pu.total==t*budget(a) and ev.total==t*budget(e)
 return [a,e,j,j%250,1000+s,i,seed,seed+100000,t,first,c,int(c==2),int(not p.is_valid(st)),ms,pu.total,ev.total]
cache={}
pairs=[pair for pair in pairs if 'LB' not in pair]
assert len(set(pairs))==len(pairs)==30 and Path(cpp.__file__).is_relative_to(D)
maps=json.loads((D/'maps.json').read_text());starts=np.load(D/'starts.npy')
assert starts.shape==(1000,53,1) and len(maps)==250
header='p e j map seed idx pu_rng ev_rng steps first captures double invalid ms pu_sim ev_sim'.split()
if __name__=='__main__':
 host=sys.argv[1]
 assert host in ('local','titan')
 sections=[[(a,'SGPD') for a in ['SGPD','Policy','Value','SO1000','NTE','NTE+','RM']]+[('SGPD','SO1000'),('SO1000','SO1000')]]
 sections.append([k for k in pairs if k not in sections[0]])
 done=set();path=D/(host+'.csv')
 if path.exists():
  for z in csv.DictReader(path.open()):done.add((z['p'],z['e'],int(z['j'])))
 order=random.Random(325)
 jobs=[]
 for section in sections:
  batch=[('paper',a,e,j) for a,e in section for j in range(1000) if ((j//5)%5<3)==(host=='local') and (a,e,j) not in done]
  order.shuffle(batch);jobs+=batch
 print(time.ctime(),len(jobs),len(done),cpp.__file__,flush=True)
 with mp.get_context('fork').Pool(int(sys.argv[2])) as pool,path.open('a') as f:
  w=csv.writer(f)
  if f.tell()==0:w.writerow(header);f.flush()
  for i,row in enumerate(pool.imap_unordered(run,jobs),len(done)+1):
   w.writerow(row);f.flush()
   if i%50==0:print(time.ctime(),i,flush=True)
