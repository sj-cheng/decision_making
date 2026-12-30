"""Closed loop evaluation. Selection uses validation loss only."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

import os,time,fcntl
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from types import SimpleNamespace
from e80_peer import ROOT as REPO
from e81_models import Net,OUT,OWN,SEEDS,VERSIONS,m,e,torch,np,nn,IS_TITAN

class Scores(nn.Module):
    def __init__(self,model):
        super().__init__()
        self.model=model
    def forward(self,h,x):
        b,_=self.model(h,x)
        if self.model.g in 'CF':return b[:,:,0]
        base=x[:,:,42]
        z=b[:,:,0]
        anchor=z.gather(1,base.argmax(1,keepdim=True))
        gap=(z-anchor).tanh() if self.model.g=='A' else z.sigmoid()-anchor.sigmoid()
        return base+.4*gap

class Search(e.Driver):
    def __init__(self,c,net):
        super().__init__(c,8)
        self.local_only=True
        self.learned=net
        self.calls=self.modified=0
        if net.g in 'ACEF':
            self.tag=net.g
            self.independent_actions=True
            self.net=Scores(net)
    @torch.inference_mode()
    def select(self,obs,pools):
        self.calls+=1
        g=self.learned.g
        if g in 'DG':
            h=torch.from_numpy(self.memory[obs.agent_id].sequence(obs.cycle))[None]
            u=self.learned(h)[0]
            if g=='G':
                self.budget=4 if u.sigmoid().item()>.8 else 8
                self.modified+=int(self.budget==4)
        selected=super().select(obs,pools)
        if g=='D':
            proposals=u[:20].reshape(4,5)
            delta=proposals[proposals[:,4].argmax(),:2].numpy()
            for opt,pts in selected:
                if opt==0 and len(pts)>1 and np.isfinite(delta).all():
                    pts[1]=obs.pose+delta
                    self.modified+=1
        return selected

class Waypoints(nn.Module):
    def __init__(self,net):
        super().__init__()
        self.net=net
    def forward(self,h):
        p=self.net(h).reshape(-1,4,5)
        return p[:,:,:2],p[:,:,2].clamp(.14,2.),p[:,:,3]-.5,p[:,:,4]

class Direct(e.reachable.Student):
    def __init__(self,net):
        self.driver=SimpleNamespace(current_captured=0)
        self.model=Waypoints(net)
        self.memory=[e.base.Memory(),e.base.Memory()]
        self.checked=True
        self.checks=self.fallbacks=0
        self.records=[]
    def __call__(self,obs,ctrls,world):
        i,o=next(iter(obs.items()))
        plan=self.act(o,o.lidar_scan,self.driver.current_captured)
        self.records.append([(self.memory[i].sequence(o.cycle),)])
        ctrls[i].last_search=dict(root=[],evaluations=self.checks,simulations=0)
        return {i:plan},{}

@lru_cache(None)
def model(g,s,v):
    net=Net(g,v)
    path=OUT/g/f'{VERSIONS[v]}_{s}.pt'
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['net'])
    return net.eval()

def episode(job):
    g,s,v,c,cycles=job
    assert g in OWN
    path=OUT/g/'results'/f'{g}_{s}'/(c['case']+'.json')
    if cycles==80 and path.exists():return
    net=model(g,s,v)
    ps={i:Direct(net) if g=='H' else Search(c,net) for i in (0,1)}
    tr=m.run(c,2,ps,cycles)
    latency=[r['sensor_stats'][i]['local_decision_ms']+r['sensor_stats'][i]['message_ms']+a['executor_ms']
             for r in tr['logs'] for i,a in r['minco'].items()]
    assert len(latency)==2*len(tr['logs']) and np.isfinite(latency).all()
    diag={}
    if g=='H':
        diag=dict(checks=sum(p.checks for p in ps.values()),fallbacks=sum(p.fallbacks for p in ps.values()))
    else:
        diag=dict(calls=sum(p.calls for p in ps.values()),modified=sum(p.modified for p in ps.values()),
                  checks=sum(v[0] for p in ps.values() for v in p.measurements))
        if g in 'ACEF':diag['modified']=sum(r[2]!=r[3] for r in m.records(ps))
    if cycles<80:return diag
    e.save(path,dict(case=c['case'],layout=c['layout'],arm=f'{g}_{s}',host='secondary' if IS_TITAN else 'primary',
                     version=VERSIONS[v],latency=latency,**diag,**e.base.geometry.outcome(tr)))

def run(g,check=False):
    assert g in OWN and len(g)==1
    folder=OUT/g
    if check:
        print(g,episode((g,771,0,m.cases('train')[0],4)),flush=True)
        return
    guard=(folder/'eval.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not (folder/'selected.json').exists():time.sleep(10)
    v=e.read(folder/'selected.json')['index']
    for s in SEEDS:print('preflight',s,episode((g,s,v,m.cases('train')[0],4)),flush=True)
    cases=m.cases('test')
    for c in cases:
        c["path"]=str(REPO/c["path"])
        assert os.path.isfile(c["path"]),c["path"]
    assert len(cases)==len({c['case'] for c in cases})==200
    jobs=[(g,s,v,c,80) for c in cases for s in SEEDS]
    with ProcessPoolExecutor(len(os.sched_getaffinity(0))) as pool:
        from concurrent.futures import as_completed
        for n,f in enumerate(as_completed([pool.submit(episode,j) for j in jobs]),1):
            f.result()
            if n%10==0:print(g,n,flush=True)
    stats={}
    for s in SEEDS:
        rows=[e.read(folder/'results'/f'{g}_{s}'/(c['case']+'.json')) for c in cases]
        assert all(r['version']==VERSIONS[v] and r['case']==c['case'] and r['layout']==c['layout'] for r,c in zip(rows,cases))
        stats[s]=dict(double=sum(r['captures']==2 for r in rows),by40=sum(r['double']<=40 for r in rows),
                      collisions=sum(r['collisions'] for r in rows),p95=float(np.percentile(np.concatenate([r['latency'] for r in rows]),95)))
    e.save(folder/'done.json',stats)
if __name__=='__main__':
    torch.set_num_threads(1)
    for g in sys.argv[1]:run(g,len(sys.argv)>2)
