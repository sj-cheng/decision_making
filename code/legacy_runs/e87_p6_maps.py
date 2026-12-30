"""Freeze a fresh panel against the nested corpus and all prior E87 panels."""
from collections import Counter
import e87_maps as m
from e87_p4_train import ROOT as P4, r
from e87_r_maps import BASE

ROOT = P4.parent / 'parallel6'
PANELS = {'development': P4 / 'development/verified.json',
          'holdout': ROOT / 'holdout/verified.json'}


def generate():
    used = set()
    for source in (r.PREV / 'schedule.json', m.ROOT / 'development/cases.json',
                   BASE / 'e79' / m.ROOT.name / 'test/cases.json',
                   PANELS['development'], P4.parent / 'parallel5/holdout/verified.json'):
        used.update(c['map_hash'] for c in r.read(source))
    dest = PANELS['holdout']
    folder = dest.parent
    cases = m.e.b.cases(folder, 870629, 20, 'e87p6h', used, starts_per_layout=10)
    maps = Counter(c['map_hash'] for c in cases)
    assert len(maps) == 20 and set(maps.values()) == {10} and not maps.keys() & used
    assert len({c['case'] for c in cases}) == 200
    starts = set()
    for c in cases:
        w = folder / 'worlds' / (c['case'] + '.json')
        world = r.read(w)
        assert m.e.b.map_key(world['map']) == c['map_hash']
        starts.add((c['map_hash'], *world['worlds'][0]['initial'][:8]))
        c.update(sha=r.sha(w), path=str(w.relative_to(BASE)))
        r.sim.load_world(r.resolve(c))
    assert len(starts) == 200
    if dest.exists():
        assert r.read(dest) == cases
    else:
        r.write(dest, cases)
    print('20 maps, 200 verified starts. Previously used layouts:', len(used), 'panel:', r.sha(dest))


if __name__ == '__main__':
    generate()
