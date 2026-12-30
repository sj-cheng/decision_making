"""Main-host paired tests for completed E85 actors. No training or test-time adaptation."""
from functools import lru_cache
from e85_data import (OUT, IS_TITAN, SEEDS, cases, verify, lock, progress, e, m,
                      torch, np, time, os, ProcessPoolExecutor)
from e85_offline import build, load
from e83_runtime import GoalPlanner, Direct, DirectPolicy

TAGS = ('A1','B1','B2','B3','B4','H1')

@lru_cache(6)
def trained(g,s):
    meta=e.read(OUT/g/f'{s}.done.json')
    ck=load(OUT/g/f'{s}.pt')
    assert ck['val']==meta['best'] and 0<ck['it']<=meta['iterations']
    net=build(g)
    net.load_state_dict(ck['net'])
    return net.eval()

class RoutePlanner(GoalPlanner):
    """Replan every second. The tracker only has access to locally feasible actions."""
    def __init__(self,c,g,net):
        super().__init__(c,g,net,False)
        self.calls=0

    def advance(self,o):
        assert len(self.rows)==o.cycle
        h=torch.from_numpy(self.memory[o.agent_id].sequence(o.cycle))[None]
        if self.g=='B4':
            z=self.brain.encode(h)[0][:,-1]
            route=self.brain.draw(z,torch.randn(1,8))[0]
        elif self.g=='B3':
            modes=self.brain(h).reshape(4,9)
            route=modes[modes[:,8].argmax(),:8].reshape(4,2)
        else:
            route=self.brain(h).reshape(-1,2)
        assert torch.isfinite(route).all()
        self.route=route
        self.goal=np.clip(o.pose+route[-1].numpy(),-9,9)
        self.rows.append(self.goal)

    def policy_rank(self,h,x):
        self.calls+=1
        if self.g=='B1':
            return super().policy_rank(h,x)
        # Match the first executed second, then the endpoint at its actual duration.
        u=x[0,:,38].clamp(0,4)
        path=torch.cat((self.route.new_zeros(1,2),self.route))
        ref=torch.lerp(path[u.floor().long()],path[u.ceil().long()],u.frac()[:,None])
        return -(x[:,:,44:46]-self.route[0]).norm(dim=2)-.25*(x[:,:,:2]-ref).norm(dim=2)

def result(g,s,c):
    return OUT/'results'/f'{g}_{s}'/(c['case']+'.json')

@torch.inference_mode()
def episode(job):
    g,s,c,n=job
    path=result(g,s,c)
    if n==80 and path.exists():
        r=e.read(path)
        assert r['case']==c['case'] and r['arm']==f'{g}_{s}'
        return
    net=trained(g,s)
    torch.manual_seed(c['seed']+s*1000)
    ps={}
    for i in (0,1):
        if g.startswith('B'):
            ps[i]=RoutePlanner(c,g,net)
        else:
            ps[i]=Direct(None)
            ps[i].model=DirectPolicy('B1',net,False)
    start=time.perf_counter()
    tr=m.run(c,2,ps,n)
    ms=[r['sensor_stats'][i]['local_decision_ms']+r['sensor_stats'][i]['message_ms']+a['executor_ms']
        for r in tr['logs'] for i,a in r['minco'].items()]
    assert len(ms)==2*len(tr['logs']) and np.isfinite(ms).all()
    calls=sum(getattr(p,'calls',getattr(p,'checks',0)) for p in ps.values())
    if n<80:
        assert calls>0
        return
    e.save(path,dict(case=c['case'],layout=c['layout'],arm=f'{g}_{s}',host='main',latency=ms,
        seconds=time.perf_counter()-start,calls=calls,fallback=sum(getattr(p,'fallbacks',0) for p in ps.values()),
        **e.base.geometry.outcome(tr)))

def run(pool):
    verify()
    assert not IS_TITAN
    test=cases('test')
    for g in TAGS:
        for s in SEEDS:
            (OUT/'results'/f'{g}_{s}').mkdir(exist_ok=True,parents=True)
    progress(pool,episode,[(g,s,cases('valid')[0],5) for g in TAGS for s in SEEDS],'preflight')
    print(time.ctime(),'preflight OK',TAGS)
    # Matched starts across arms, even for the first partial block.
    progress(pool,episode,[(g,s,c,80) for c in test for s in SEEDS for g in TAGS],'test')
    for g in TAGS:
        for s in SEEDS:
            assert {p.stem for p in result(g,s,test[0]).parent.glob('*.json')}=={c['case'] for c in test}
        e.save(OUT/'results'/f'{g}.done.json',dict(n=len(test)*len(SEEDS)))

if __name__=='__main__':
    with lock('eval-actors'),ProcessPoolExecutor(len(os.sched_getaffinity(0))) as pool:
        run(pool)
