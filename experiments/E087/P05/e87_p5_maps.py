"""Make one frozen test panel, independent of P3, P4 and the nested E86 corpus."""
from pathlib import Path
import sys

sys.path.insert(1, str(Path(__file__).resolve().parents[3] / "code/legacy_runs"))

import e87_maps as m
from e87_p4_train import ROOT as P4,r
from e87_r_maps import BASE
ROOT=P4.parent/'parallel5'
def generate():
    used={c['map_hash'] for c in r.read(r.PREV/'schedule.json')}
    for file in (m.ROOT/'development/cases.json',BASE/'e79'/m.ROOT.name/'test/cases.json',P4/'development/verified.json'):
        used.update(c['map_hash'] for c in r.read(file))
    folder=ROOT/'holdout'
    if not (folder/'cases.json').is_file():
        m.e.b.cases(folder,870529,20,'e87p5h',used.copy(),starts_per_layout=10)
    cases=r.read(folder/'cases.json')
    maps={c['map_hash'] for c in cases}
    assert len(maps)==20 and not maps&used and len(cases)==len(set(c['case'] for c in cases))==200
    for c in cases:
        w=folder/'worlds'/(c['case']+'.json')
        c.update(sha=r.sha(w),path=str(w.relative_to(BASE)))
        r.sim.load_world(r.resolve(c))
    file=folder/'verified.json'
    if file.exists():assert r.read(file)==cases
    else:r.write(file,cases)
    print('20 maps, 200 verified starts. Previously used layouts:',len(used),'panel:',r.sha(file))
if __name__=='__main__':generate()
