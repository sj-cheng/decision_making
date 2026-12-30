"""Separate P4 tuning panel. Exclude all historical training, validation, development and test layouts."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[3] / "code/legacy_runs"))

import e87_maps as m
from e87_p4_train import ROOT, r
from e87_r_maps import BASE
from pathlib import Path

def create():
    used={c['map_hash'] for c in r.read(r.PREV/'schedule.json')}
    for f in [m.ROOT/'development',BASE/'e79'/m.ROOT.name/'test']:
        used.update(c['map_hash'] for c in r.read(f/'cases.json'))
    folder=ROOT/'development'
    if not (folder/'cases.json').exists():
        m.e.b.cases(folder,870404,12,'e87p4d',used.copy(),starts_per_layout=10)
    cases=r.read(folder/'cases.json')
    hashes={c['map_hash'] for c in cases}
    assert len(cases)==120 and len(hashes)==12 and not hashes&used
    for c in cases:
        w=folder/'worlds'/(c['case']+'.json')
        c.update(sha=r.sha(w),path=str(w.relative_to(BASE)))
        r.sim.load_world(r.resolve(c))
    r.write(folder/'verified.json',cases)
    print('12 unique layouts, 120 verified starts',r.sha(folder/'verified.json'))

if __name__=='__main__':create()
