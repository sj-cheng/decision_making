"""Single network-selected motion per agent. MINCO is the executor only."""
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

from e86_direct import ROOT, Actor, Online, verify, torch, np, e
from e86_data import m, cases, SEEDS, load
from e81_eval import Direct

if 'team_ppo' in sys.argv:
    ROOT = ROOT/'team_ppo'

@lru_cache(1)
def actor(seed, trial):
    ck = load(ROOT/f'{seed}.pt')
    if not trial:
        assert ck['it']==e.read(ROOT/f'{seed}.done.json')['at']
    net = Actor()
    net.load_state_dict(ck['net'])
    return net.eval(),ck['it']

@torch.inference_mode()
def episode(job):
    seed,c,trial = job
    dest = ROOT/'results'/str(seed)/(c['case']+'.json')
    net,it = actor(seed, trial)
    if not trial and dest.exists():
        old = e.read(dest)
        assert (old['case'],old['seed'],old['it'])==(c['case'],seed,it)
        return old
    torch.manual_seed(c['seed']+seed*1000)
    ps = {i:Direct(None) for i in (0,1)}
    for p in ps.values():
        p.checked = False
        p.model = Online(net)
    tr = m.run(c,2,ps,5 if trial else 80)
    assert all(len(p.model.frames)==len(tr['logs']) and p.checks==0 for p in ps.values())
    latency = []
    bad = 0
    for r in tr['logs']:
        for i,a in r['minco'].items():
            sensor = r['sensor_stats'][i]
            latency.append(sensor['local_decision_ms']+sensor['message_ms']+a['executor_ms'])
            bad += int(not a['feasible'])
    assert len(latency)==2*len(tr['logs']) and np.isfinite(latency).all()
    row = dict(seed=seed,it=it,case=c['case'],layout=c['layout'],latency=latency,
               bad=bad,decisions=len(latency),**e.base.geometry.outcome(tr))
    if not trial:
        dest.parent.mkdir(exist_ok=True,parents=True)
        e.save(dest,row)
    return row

if __name__=='__main__':
    verify()
    if 'probe' in sys.argv:
        # Recheck the current validation-best actor on fixed validation maps only.
        for milestone in (1000,5000,20000,50000,100000,200000,300000):
            for seed in SEEDS:
                log = ROOT.parent/'logs'/f'direct{seed}.log'
                while not (ROOT/f'{seed}.done.json').exists():
                    if log.exists() and f'valid {milestone} nll' in log.read_text():break
                    time.sleep(30)
                if (ROOT/f'{seed}.done.json').exists():continue
                actor.cache_clear()
                rows = [episode((seed,c,True)) for c in cases('valid')[::10]]
                bad = sum(r['bad'] for r in rows)
                n = sum(r['decisions'] for r in rows)
                print(time.ctime(),seed,milestone,'model',rows[0]['it'],'bad',bad,'of',n)
                e.save(ROOT/f'probe_{seed}_{milestone}.json',rows)
    elif 'smoke' in sys.argv:
        print(episode((771,cases('valid')[0],True)))
    else:
        pending = set(SEEDS)
        with ProcessPoolExecutor(6) as pool:
            while pending:
                ready = [s for s in sorted(pending) if (ROOT/f'{s}.done.json').exists()]
                if not ready:
                    time.sleep(60)
                    continue
                s = ready[0]
                pool.submit(episode,(s,cases('valid')[0],True)).result()
                rows = []
                for f in as_completed([pool.submit(episode,(s,c,False)) for c in cases('test')]):
                    rows.append(f.result())
                    if len(rows)%10==0:print(time.ctime(),s,len(rows))
                assert len({r['case'] for r in rows})==200
                e.save(ROOT/f'{s}.eval.json',dict(n=200,double=sum(r['captures']==2 for r in rows),
                    bad=sum(r['bad'] for r in rows),decisions=sum(r['decisions'] for r in rows)))
                pending.remove(s)
