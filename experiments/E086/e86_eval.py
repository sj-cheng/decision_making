"""Paired trials, one owner for each configuration. Validation episodes never enter results."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

from e86_fit import *
from e85_eval import RoutePlanner,trained
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from collections import deque,Counter
import traceback

@lru_cache(12)
def net(g,s):
    if g in ('A1','H1','H2') or g.startswith(('C','I')):return trained('B1',s)
    if g.startswith(('F','G')):
        from e86_rl import policy,folder
        return policy(g,s,e.read(folder(g,s)/'100000.json')['k'])
    w=load(OUT/g/f'{s}.pt')
    if g in ('D1','D2'):
        from e86_forecast import Forecast
        pi=Forecast(g)
    elif g in ('B4','B5'):
        from e86_duration import Timed
        pi=Timed()
    else:pi=build(g)
    pi.load_state_dict(w['net'])
    return pi.eval()

class Multi(RoutePlanner):
    def advance(self,o):
        h=torch.from_numpy(self.memory[o.agent_id].sequence(o.cycle))[None]
        r=self.brain(h).view(4,3)
        self.goal=np.clip(o.pose+r[r[:,2].argmax(),:2].numpy(),-9,9)
        self.rows.append(self.goal)

def agent(g,s,c):
    p=(Multi if g=='B6' else RoutePlanner)(c,'B1',net(g,s))
    if g in ('B4','B5'):
        from e86_duration import Variable
        p=Variable(c,'B1',net(g,s));p.timed=g
    if g in ('C14','C15'):
        from e86_signal import Listener
        return Listener(c,g,s)
    if g=='H1':p.budget=4
    if g=='H2':
        import e74a_dual as a
        f=a.Scorer(40,False)
        f.load_state_dict(load(a.OUT/'feas_741.pt'))
        p.nets['feas']=f.eval()
        p.arm_name='set_feas'
    return p

def dest(g,s,c):return OUT/'results'/f'{g}_{s}'/(c['case']+'.json')
@torch.inference_mode()
def play(job,trial=False):
    g,s,c=job
    n=5 if trial else 80
    torch.manual_seed(c['seed']+s*1000)
    ps={i:agent(g,s,c) for i in range(2)}
    start=time.perf_counter();diag={}
    if g.startswith(('C','I')):
        from e86_comm import simulate
        tr,diag=simulate(c,ps,g,n,s)
    else:tr=m.run(c,0 if g=='F8' else 2,ps,n)
    lat=[r['sensor_stats'][i]['local_decision_ms']+r['sensor_stats'][i]['message_ms']+a['executor_ms']
         for r in tr['logs'] for i,a in r['minco'].items()]
    assert len(lat)==2*len(tr['logs']) and np.isfinite(lat).all()
    assert all(len(p.rows)==len(tr['logs']) for p in ps.values())
    if trial:assert sum(p.calls for p in ps.values())>0
    row=dict(case=c['case'],layout=c['layout'],arm=f'{g}_{s}',host='titan' if IS_TITAN else 'main',
        latency=lat,seconds=time.perf_counter()-start,**diag,**e.base.geometry.outcome(tr))
    if g in ('B4','B5'):row['schedule']=[p.goals for p in ps.values()]
    row['checks']=sum(v[0] for p in ps.values() for v in p.measurements)
    if trial:return diag
    e.save(dest(*job),row)

def ready(g):
    if g in ('C14','C15'):return all((OUT/g/f'{s}.done.json').exists() for s in SEEDS)
    if g in ('A1','H1','H2') or g.startswith(('C','I')):return True
    return all((OUT/g/(f'{s}/100000.json' if g.startswith(('F','G')) else f'{s}.done.json')).exists() for s in SEEDS)

def run(pool,arms,w):
    verify()
    later=list(arms);pending={};running={};count=Counter();last=0;failed=set()
    test=cases('test')
    while later or pending or running:
        checks={}
        for g in later.copy():
            if not ready(g):continue
            later.remove(g)
            checks[g]=[pool.submit(play,(g,s,cases('valid')[0]),True) for s in SEEDS]
        for g,fs in checks.items():
            try:
                print(time.ctime(),'checked',g,[f.result() for f in fs])
                for s in SEEDS:dest(g,s,test[0]).parent.mkdir(exist_ok=True,parents=True)
                pending[g]=deque((g,s,c) for c in test for s in SEEDS if not dest(g,s,c).exists())
                count[g]=600-len(pending[g])
            except Exception:
                traceback.print_exc();failed.add(g)
        for f in list(running):
            if not f.done():continue
            g=running.pop(f)
            try:f.result();count[g]+=1
            except Exception:
                traceback.print_exc();failed.add(g);pending.pop(g,None)
        for g in list(pending):
            if not pending[g] and g not in running.values():
                assert count[g]==600
                for s in SEEDS:
                    for c in test:
                        r=e.read(dest(g,s,c))
                        assert r['case']==c['case'] and r['arm']==f'{g}_{s}' and len(r['latency'])==2*r['cycles']
                e.save(OUT/'results'/f'{g}.done.json',dict(n=600));del pending[g]
        while len(running)<w:
            options=[g for g,q in pending.items() if q]
            if not options:break
            g=min(options,key=lambda x:count[x]+list(running.values()).count(x))
            running[pool.submit(play,pending[g].popleft())]=g
        if time.time()-last>=60:
            last=time.time();print(time.ctime(),'workers',len(running),'done',dict(count),'waiting',later,'failed',failed)
        if running:wait(running,timeout=5,return_when=FIRST_COMPLETED)
        elif later:time.sleep(30)
    assert not failed,failed

if __name__=='__main__':
    w=len(os.sched_getaffinity(0))
    with ProcessPoolExecutor(w) as pool:run(pool,sys.argv[1:],w)
