"""Validated per-host jobs. No new evaluation maps used for optimization."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

from e83_runtime import *
from concurrent.futures import ProcessPoolExecutor,as_completed
import time
torch.set_num_threads(1)
def variant(g):
    if g.endswith('il'):return g[:-2],0
    return g,(6 if g in ('A1','A2','A3','A4','B3','B4','SP') else 0)
def seeds(tag):
    return (771,) if tag in ('E4','E8') else SEEDS
def episode(task):
    tag,s,c,cycles=task
    g,k=variant(tag)
    path=OUT/'results'/f'{tag}_{s}'/(c['case']+'.json')
    if path.exists() and cycles==80:return tag
    tr,ps,_=play(c,g,s,k,cycles)
    latency=[row['sensor_stats'][i]['local_decision_ms']+row['sensor_stats'][i]['message_ms']+a['executor_ms']
             for row in tr['logs'] for i,a in row['minco'].items()]
    assert len(latency)==2*len(tr['logs']) and np.isfinite(latency).all()
    info=dict(checks=sum(sum(v[0] for v in p.measurements) if hasattr(p,'measurements') else p.checks for p in ps.values()),
        fallback=sum(getattr(p,'fallbacks',0) for p in ps.values()))
    if g.startswith('A') or g=='DF':
        info.update(goals=[p.goals for p in ps.values()],early=sum(p.early for p in ps.values()))
        assert all(len(p.rows)==len(tr['logs']) for p in ps.values())
    if g.startswith('W'):
        info['trees']=sum(p.scored for p in ps.values())
        assert info['trees']>0
    if cycles!=80:return tag,s,info['checks']
    e.save(path,dict(case=c['case'],layout=c['layout'],arm=f'{tag}_{s}',host='secondary' if IS_TITAN else 'primary',
                     latency=latency,**info,**e.base.geometry.outcome(tr)))
    return tag
def run(tags):
    verify()
    assert len(tags)==len(set(tags)) and all(variant(t)[0] in OWNER for t in tags)
    rows=cases('test')
    for t in tags:
        g,k=variant(t)
        if not g.startswith('E'):
            while not all(weights(g,s,k).exists() for s in seeds(t)):time.sleep(5)
    with ProcessPoolExecutor(len(os.sched_getaffinity(0))) as pool:
        for out in pool.map(episode,[(t,s,cases('valid')[0],5) for t in tags for s in seeds(t)]):
            print('passed',out,flush=True)
        jobs=[(t,s,c,80) for c in rows for s in SEEDS for t in tags if s in seeds(t)]
        print('queue',len(jobs),flush=True)
        count=dict.fromkeys(tags,0)
        for f in as_completed([pool.submit(episode,j) for j in jobs]):
            t=f.result()
            count[t]+=1
            if count[t]%10==0:print(t,count[t],flush=True)
            if count[t]==200*len(seeds(t)):
                for s in seeds(t):
                    folder=OUT/'results'/f'{t}_{s}'
                    assert {p.stem for p in folder.glob('*.json')}=={c['case'] for c in rows}
                e.save(OUT/(t+'.done.json'),dict(n=count[t]))
if __name__=='__main__':
    with contextlib.ExitStack() as stack:
        for t in sys.argv[1:]:stack.enter_context(guard('test-'+t))
        run(sys.argv[1:])
