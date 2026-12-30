"""Strict 200-case paired evaluation. Evaluation always uses the unmodified 32-search opponent."""
from e84_actor import *
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

from e84_pretrain import model,CFG
from e83_runtime import Tree,Imagined,policy
from e84_train import stages
from concurrent.futures import ProcessPoolExecutor,as_completed

def search(z,actions,world,depth=3):
    tree=Tree(z,actions)
    for _ in range(32):tree.simulate(world,depth)
    return torch.tensor(tree.sums/tree.visits.clip(1),dtype=torch.float32)

class Proposals:
    def __init__(self,g,s):
        self.diff=g=='F2'
        self.net=policy('DF' if self.diff else 'B1',s,0)
        self.world=policy('WM',s,0)
        self.state=self.history=None
    def __call__(self,h):
        z,self.state=self.world.encode(h[:,-1:],self.state)
        if self.diff:
            u,self.history=self.net.encode(h[:,-1:],self.history)
            paths=self.net.draw(u[:,0].expand(8,-1),torch.randn(8,8))
            # Predict the value of each proposed sequence. Replan after one second.
            latent=z[:,0].expand(8,-1).contiguous()
            score=0.
            for k in range(3):
                start=paths[:,k-1] if k else 0.
                actions=torch.cat([paths[:,k+1]-start,torch.full((8,1),2.),torch.ones(8,1)],1)
                latent=self.world.trans(actions,latent)
                score=score+self.world.value(latent).flatten().sigmoid()
            return paths[None,:,1],actions[None,:,2],actions[None,:,3],score[None]
        actions,logits,_=self.net.generate(self.net.encode(h)[0][:,-1])
        a=actions[0].clone()
        a[:,3]=(a[:,3]>=.5).float()
        q=search(z[:,0],a,self.world)
        return actions[:,:,:2],actions[:,:,2],actions[:,:,3]-.5,q[None]

class Ensemble(Imagined):
    def __init__(self,c,s):
        super().__init__(c,'F3',policy('WM',s,0))
        self.other=policy('WM',SEEDS[(SEEDS.index(s)+1)%3],0)
        self.other_state=None
    def select(self,o,pools):
        h=torch.from_numpy(self.memory[o.agent_id].sequence(o.cycle)[-1])[None,None]
        z,self.other_state=self.other.encode(h,self.other_state)
        self.second=z[:,0]
        return super().select(o,pools)
    def policy_rank(self,h,x):
        self.scored+=1
        a=x[0,:,[0,1,38,43]]
        q1=search(self.z,a,self.brain)
        q2=search(self.second,a,self.other)
        return x[:,:,42]+torch.minimum(q1,q2)[None]

@lru_cache(12)
def trained(tag,s):
    if tag in CFG:
        net=model(tag);p=OUT/tag/f'{s}.pt'
    else:
        g,n=tag.split('_')
        net=actor(g);p=OUT/g/str(s)/f'at{n}.pt'
    net.load_state_dict(load(p)['net'])
    return net.eval()
def controllers(c,tag,s):
    if tag=='F3':return {i:Ensemble(c,s) for i in (0,1)}
    if tag.startswith('F'):
        ps={i:Direct(None) for i in (0,1)}
        for p in ps.values():p.model=Proposals(tag,s)
        return ps
    return players(c,tag.split('_')[0],trained(tag,s),False)
@torch.inference_mode()
def episode(job):
    tag,s,c,n=job
    folder=OUT/'results'/f'{tag}_{s}'
    path=folder/(c['case']+'.json')
    if n==80 and path.exists():return
    torch.manual_seed(c['seed']+s*1000)
    ps=controllers(c,tag,s)
    t=time.perf_counter()
    tr=m.run(c,2,ps,n)
    latency=[row['sensor_stats'][i]['local_decision_ms']+row['sensor_stats'][i]['message_ms']+a['executor_ms']
             for row in tr['logs'] for i,a in row['minco'].items()]
    assert len(latency)==2*len(tr['logs']) and np.isfinite(latency).all()
    if tag=='F3':assert sum(p.scored for p in ps.values())>0
    if n==80:
        e.save(path,dict(case=c['case'],layout=c['layout'],arm=folder.name,host='titan' if IS_TITAN else 'main',
            latency=latency,seconds=time.perf_counter()-t,fallback=sum(getattr(p,'fallbacks',0) for p in ps.values()),
            **e.base.geometry.outcome(tr)))
def run(pool,tags):
    with contextlib.ExitStack() as stack:
        for g in tags:stack.enter_context(lock('eval-'+g))
        for f in as_completed([pool.submit(episode,(g,s,cases('valid')[0],5)) for g in tags for s in SEEDS]):f.result()
        print(time.ctime(),'preflight OK',tags)
        rows=cases('test')
        jobs=[(g,s,c,80) for c in rows for s in SEEDS for g in tags]
        for i,f in enumerate(as_completed([pool.submit(episode,j) for j in jobs]),1):
            f.result()
            if i%10==0:print(time.ctime(),tags,i,len(jobs))
        for g in tags:
            for s in SEEDS:
                folder=OUT/'results'/f'{g}_{s}'
                assert {p.stem for p in folder.glob('*.json')}=={c['case'] for c in rows}
            e.save(OUT/'results'/f'{g}.done.json',dict(n=len(rows)*len(SEEDS)))

def evaluate_queue(pool):
    gs=['G1','G2','G3'] if IS_TITAN else ['A','C1','C2','C3','C4','D1','D2','D3','D4']
    queue={f'{g}_{n}':[OUT/g/str(s)/f'at{n}.pt' for s in SEEDS] for g in gs for n in stages(g)}
    if IS_TITAN:
        queue.update({g:[OUT/g/f'{s}.done.json' for s in SEEDS] for g in CFG})
    while queue:
        for tag,paths in list(queue.items()):
            if (OUT/'results'/f'{tag}.done.json').exists():del queue[tag]
            elif all(p.exists() for p in paths):
                run(pool,[tag]);del queue[tag];break
        else:
            if queue:time.sleep(60)

if __name__=='__main__':
    verify()
    with ProcessPoolExecutor(len(os.sched_getaffinity(0))) as pool:
        if sys.argv[1]=='F':
            assert IS_TITAN
            run(pool,['F1','F2','F3'])
        else:
            evaluate_queue(pool)
