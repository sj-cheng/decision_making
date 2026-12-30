"""Fresh E87 training-only layouts in a deterministic, map-balanced order."""
from pathlib import Path
import random
from e87_follow import sim, b2, read, sha
from e87_maps import E86,PREV,e,cases

OUT=sim.BODY/'joint5000_v1'
COUNT=5000
SEED=870510


def make():
    OUT.mkdir(parents=True,exist_ok=True)
    forbidden={r['map_hash'] for name in ('train','valid','test') for r in cases(name)}
    for source in (E86.parents[1]/'e84'/E86.name,*(PREV/str(n) for n in (10000,20000,50000))):
        path=source/'extra/cases.json'
        if path.exists():
            forbidden.update(r['map_hash'] for r in read(path))
    forbidden.update(r['map_hash'] for r in sim.development_cases())
    folder=OUT/'train'
    data=e.b.cases(folder,SEED,500,'e87joint',forbidden,starts_per_layout=10)
    assert len(data)==len({r['case'] for r in data})==COUNT
    maps={r['map_hash'] for r in data}
    assert len(maps)==500 and maps.isdisjoint(forbidden)
    rng=random.Random(SEED+1)
    groups=[]
    for idx in range(500):
        group=[r for r in data if r['layout']==idx]
        assert len(group)==10 and len({r['map_hash'] for r in group})==1
        rng.shuffle(group)
        groups.append(group)
    order=[]
    for col in zip(*groups):
        chunk=list(col)
        rng.shuffle(chunk)
        order.extend(chunk)
    for row in order:
        row['path']=str(folder/'worlds'/(row['case']+'.json'))
        row['sha']=sha(Path(row['path']))
    m=dict(seed=SEED,excluded=len(forbidden),maps=len(maps),cases=order)
    dest=OUT/'schedule.json'
    if dest.exists():
        assert read(dest)==m
    else:
        b2.write(dest,m)
    print('prepared',len(order),'starts',len(maps),'maps, excluded',len(forbidden))


if __name__=='__main__':
    make()
