"""Post-capture audit on the two arms having the same pre-capture trajectory."""
import json
import numpy as np
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[3] / "code" / "legacy_runs"))

from e87_follow_report import ROOT, read, atomic

OUT=ROOT.parent/'full_tune_v1'


def audit():
    status=read(OUT/'eval_progress.json')
    assert status['phase']=='complete' and not status['failed'] and status['completed']==600
    panel=read(OUT/'eval_manifest.json')
    pairs=[]
    for key in panel['keys']:
        rows=[read(OUT/'episodes'/a/key/'run.json') for a in ('frozen','post')]
        ev=rows[0]['summary']['events'][:1]
        assert ev==rows[1]['summary']['events'][:1]
        if not ev:
            continue
        first=ev[0]['time']
        stats=[]
        for r in rows:
            s=r['summary']
            after=[t for t in r['logs'] if t['cycle']>=first]
            veto=sum(j.startswith('P') for t in after for j in t['vetoed'])
            second=s['events'][1]['time'] if len(s['events'])==2 else 80.
            stats.append([len(s['events'])==2,second-first,len(after),veto])
        pairs.append((rows[0]['summary']['layout'],first,stats))
    stats=np.array([p[2] for p in pairs],float)
    early=np.array([p[1]<=30 for p in pairs])
    ids=np.array([p[0] for p in pairs])
    assert len(np.unique(ids))==20
    # Aggregate within each sampled map, retaining the actual number of first captures.
    group_sum=np.array([stats[ids==i].sum(0) for i in np.unique(ids)])
    group_n=np.array([(ids==i).sum() for i in np.unique(ids)])
    rng=np.random.default_rng(870404)
    weights=rng.multinomial(20,[.05]*20,size=50000)
    diff=group_sum[:,1,:2]-group_sum[:,0,:2]
    dist=(weights@diff)/(weights@group_n)[:,None]
    ci=np.percentile(dist,[2.5,97.5],axis=0)
    totals=stats.sum(0)
    results={'first':len(pairs),'early':int(early.sum()),'win_diff_pp_ci':(100*ci[:,0]).tolist(),
             'time_diff_ci':ci[:,1].tolist()}
    for i,a in enumerate(('frozen','post')):
        wins,elapsed,cycles,vetoes=totals[i]
        results[a]=dict(doubles=int(wins),seconds=elapsed/len(pairs),decisions=int(cycles),
                        vetoes=int(vetoes),vetoes_per_100=100*vetoes/cycles,
                        early_doubles=int(stats[early,i,0].sum()))
    atomic(OUT/'closing.json',json.dumps(results,indent=2,allow_nan=False))
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    audit()
