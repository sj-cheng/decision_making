"""Run from the E86 output directory. Check case pairing against 100k per seed."""
import json
import time
from pathlib import Path

def read(p):
    return json.loads(p.read_bytes())

def summarize(step,g):
    root=Path(f'eval_{step}')
    results=root/'results'
    assert read(results/f'{g}.done.json')['n']==600
    seeds={}
    for seed in (771,772,773):
        label=f'{g}_{seed}'
        original=Path('results')/label
        paths=sorted((results/label).glob('*.json'))
        assert len(paths)==200 and {p.name for p in paths}=={p.name for p in original.glob('*.json')}
        wins=base=gains=losses=0
        for p in paths:
            x,y=read(p),read(original/p.name)
            assert x['case']==y['case']==p.stem and x['arm']==y['arm']==label
            assert x['layout']==y['layout'] and len(x['latency'])==2*x['cycles']
            a,b=x['captures']==2,y['captures']==2
            wins+=a
            base+=b
            gains+=a and not b
            losses+=b and not a
        seeds[seed]=dict(checkpoint=read(Path(g)/str(seed)/f'{step}.json'),n=200,double=wins,
                         double_100k=base,gains=gains,losses=losses)
    total=sum(row['double'] for row in seeds.values())
    out=root/f'{g}.summary.json'
    tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(arm=g,target=step,n=600,double=total,rate=total/600,seeds=seeds),indent=2))
    tmp.replace(out)
    print(time.ctime(),step,g,total,flush=True)

arms=['F1','F2','F3','F8'] if Path('F1').is_dir() else ['G1','G2']
pending={(s,g) for s in (300000,1000000) for g in arms}
while pending:
    for step,g in sorted(pending):
        if Path(f'eval_{step}/results/{g}.done.json').exists():
            summarize(step,g)
            pending.remove((step,g))
    if pending:time.sleep(30)
