"""E87 first development batch. Run on Linux with fork workers and fixed model owners."""
import os,sys,time,hashlib,json,random
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from collections import Counter,deque
from tempfile import TemporaryDirectory
from functools import lru_cache

sys.path.insert(1, str(Path(__file__).resolve().parents[3] / "code" / "legacy_runs"))

from e87_maps import ROOT,E86,PREV,e,development,cases,IS_TITAN
from e86_data import np,torch,SEEDS,load
from e85_eval import RoutePlanner,trained
from e86_fit import build
import network_geometry_experiment as geometry
import e87_runtime
from e87_link import Experiment,MODE
from e84_data import archive
from e86_accel import enable

geometry.run=e87_runtime.run
GROUPS={'A':range(1,9),'B':range(1,7),'C':range(1,9),'D':range(1,9)}
ARMS=[g+str(i) for g,ids in GROUPS.items() for i in ids if (g=='B' or (g=='C' and i>=5))==IS_TITAN]
def model_name(g):
    if g[0]=='B':return 'A4' if int(g[1:])<=3 else 'A7'
    return 'B1'
@lru_cache(None)
def actor(name,s):
    if name=='B1':return trained('B1',s)
    net=build(name)
    net.load_state_dict(load(E86/name/f'{s}.pt')['net'])
    return net.eval()

def dest(g,s,c):
    return ROOT/'results'/f'{g}_{s}'/(c['case']+'.json')
def trace(g,s,c):
    return ROOT/'traces'/f'{g}_{s}'/(c['case']+'.npz')

@torch.inference_mode()
def play(job,n=80):
    g,s,c=job
    net=actor(model_name(g),s)
    torch.manual_seed(c['seed']+s*1000)
    ps={i:RoutePlanner(c,'B1',net) for i in (0,1)}
    link=Experiment(g,ps,c,s)
    off=link.mode=='A1'
    cfg=e.base.settings()
    cfg.update(cycles=n,pursuer_structure='local',search_experiment=None,isolated_planners=ps,
               strict_zero_comm=off,peer_period=None if off else 1,subcycle_link=link)
    start=time.perf_counter()
    with TemporaryDirectory(dir=os.environ['DM_SIM_SCRATCH']) as tmp:
        tr=e.base.geometry.old.play_with_opponent(c,Path(tmp),**cfg)
    logs=tr['logs']
    assert tr['terminal'] or len(logs)==n
    assert all(len(p.rows)==len(logs) and p.calls>0 for p in ps.values())
    for p in ps.values():
        for t,r in enumerate(p.records):
            h=r[0][0][-1]
            assert bool(h[262])==bool(t and not off)
            assert bool(h[-1])==bool(t and link.mode not in ('A1','A2'))
    stats=link.check(len(logs))
    if n!=80:
        return stats
    assert c['case'].startswith('e87dev')
    timing=np.array([[[r['sensor_stats'][i]['local_decision_ms'],a['executor_ms']]
                    for i,a in sorted(r['minco'].items())] for r in logs])
    assert timing.shape==(len(logs),2,2) and np.isfinite(timing).all()
    # These arrays are written only after termination, outside both actors.
    path=trace(*job)
    archive(path,goals=np.asarray(link.goals,dtype='f'),curves=np.asarray(link.curves,dtype='f'),
          poses=np.asarray([r['pursuers'] for r in logs],dtype='f'),
          targets=np.asarray([r['targets'] for r in logs],dtype='f'),
          endpoints=np.asarray([[r['plans'][str(i)]['endpoint'] for i in (0,1)] for r in logs],dtype='f'),
          feasible=np.asarray([[r['minco'][str(i)]['feasible'] for i in (0,1)] for r in logs]),
          braking=np.asarray([[r['minco'][str(i)].get('continued_braking_tail',False) for i in (0,1)] for r in logs]),
          timing=timing.astype('f'),received=np.array(link.received).reshape(-1,7),
          wire=np.frombuffer(b''.join(link.packets),dtype=np.uint8))
    row=dict(case=c['case'],arm=f'{g}_{s}',layout=c['layout'],map_hash=c['map_hash'],
         seed=s,case_seed=c['seed'],model=model_name(g),host='titan' if IS_TITAN else 'main',
         seconds=time.perf_counter()-start,events=tr['captures'],latency=timing.sum(2).ravel().tolist(),
         **stats,**e.base.geometry.outcome(tr))
    e.save(dest(*job),row)
    return row['captures']

def verify_arm(g,cs):
    rows=[]
    for s in SEEDS:
        for c in cs:
            row=e.read(dest(g,s,c))
            assert row['arm']==f'{g}_{s}' and row['map_hash']==c['map_hash'] and row['case']==c['case']
            assert len(row['latency'])==2*row['cycles'] and trace(g,s,c).stat().st_size>0
            rows.append(row)
    assert len(rows)==600
    result=dict(n=len(rows),double=sum(r['captures']==2 for r in rows),collisions=sum(r['collisions'] for r in rows))
    e.save(ROOT/'results'/f'{g}.done.json',result)
    print(time.ctime(),'complete',g,result)

def run(pool,cs,w):
    valid=cases('valid')[0]
    checks={g:[pool.submit(play,(g,s,valid),5) for s in SEEDS] for g in ARMS}
    for g,fs in checks.items():
        print(time.ctime(),'checked',g,[f.result()['packets'] for f in fs])
    if 'check' in sys.argv:return
    jobs=[(g,s,c) for c in cs for s in SEEDS for g in ARMS]
    random.Random(870102).shuffle(jobs)
    todo=deque(j for j in jobs if not (dest(*j).exists() and trace(*j).exists()))
    left=Counter(g for g,s,c in todo)
    print(time.ctime(),'pending',len(todo),'workers',w)
    for g in ARMS:
        if not left[g]:verify_arm(g,cs)
    live={};last=0
    while todo or live:
        while todo and len(live)<w:
            j=todo.popleft()
            live[pool.submit(play,j)]=j
        for f in wait(live,timeout=10,return_when=FIRST_COMPLETED).done:
            g,s,c=live.pop(f)
            try:f.result()
            except Exception:
                print('failed',g,s,c['case']);raise
            left[g]-=1
            if left[g]==0:verify_arm(g,cs)
        if time.time()-last>=60:
            print(time.ctime(),'workers',len(live),'complete',len(jobs)-sum(left.values()),'of',len(jobs),'remaining',dict(left))
            last=time.time()
    assert sum(left.values())==0

if __name__=='__main__':
    cs=development()
    w=len(os.sched_getaffinity(0))
    print('arms',ARMS,'seeds',SEEDS,'cpu',w)
    for g in ARMS:
        for s in SEEDS:
            if g=='C8':assert (ROOT/'C8'/f'{s}.done.json').is_file()
            dest(g,s,cs[0]).parent.mkdir(parents=True,exist_ok=True)
    with enable('cpu'),ProcessPoolExecutor(w) as pool:run(pool,cs,w)
