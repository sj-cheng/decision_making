"""Compare closing opportunities in B2 and export two paired replay examples."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import numpy as np
import sys

_CRUISE = Path(__file__).resolve().parents[3] / "code" / "legacy_runs"
sys.path.insert(0, str(_CRUISE))

from e87_r_diagnostics import AN, B2, BASE, DEV, read, csv_in, csv_out, P
from e87_body_replay import load_run

NEW = 'R4_B2'
DIRS = {BASE: B2/'episodes', NEW: DEV/NEW}


def measure(r):
    folder = DIRS[r['tag']]/r['key']
    game = read(folder/'run.json')
    log = game['logs']
    events = game['summary']['events']
    assert events and float(r['first_s']) <= 30
    rem = 1-events[0]['evader']
    selected = [t for t in log if t['cycle'] > events[0]['time']]
    # Camera detections are only archived at planning ticks. Do not interpolate.
    with np.load(folder/'motion.npz') as motion:
        pos = motion['history'][::100, :, 0]
    visibility = []
    for t in selected:
        frame = pos[t['cycle']]
        ds = [np.linalg.norm(frame[2+i]-frame[rem]) for i, p in enumerate(P)
              if rem in t['local'][p]['camera']]
        visibility.append(min(ds, default=np.inf))
    d = np.array(visibility)
    late = int(np.isfinite(d[-20:]).sum())
    if not int(r['double']):
        assert (late >= 10) == bool(int(r['seen_late']))
    return dict(tag=r['tag'], key=r['key'], first_id=1-rem, first_s=float(r['first_s']),
                double=int(r['double']), double_s=float(r['double_s']), decisions=len(d),
                seen=int(np.isfinite(d).sum()), late=late, near=int((d < 2).sum()),
                closest_visible=float(d.min()) if np.isfinite(d).any() else '',
                veto_p=int(r['veto']), veto_all=sum(game['summary']['vetoes'].values()))


def main():
    rows = [r for r in csv_in(AN/'episodes.csv') if r['tag'] in DIRS and int(r['early'])]
    with ThreadPoolExecutor(5) as pool:
        records = list(pool.map(measure, rows))
    csv_out(AN/'closing.csv', records)
    arms = {}
    for tag in DIRS:
        arms[tag] = {r['key']:r for r in records if r['tag']==tag}
        misses = [r for r in arms[tag].values() if not r['double']]
        print(tag, len(misses), 'seen late, ever near, near and seen late, near without pursuer veto, never seen',
              sum(r['late']>=10 for r in misses), sum(r['near']>0 for r in misses),
              sum(r['near']>0 and r['late']>=10 for r in misses),
              sum(r['near']>0 and not r['veto_p'] for r in misses), sum(not r['seen'] for r in misses))
    a,b = arms.values()
    # Show both directions of outcome change. Use the same first target and
    # minimize the time difference of the first captures among low-veto examples.
    common = [k for k in sorted(a.keys() & b.keys()) if a[k]['first_id']==b[k]['first_id']
              and a[k]['double']!=b[k]['double'] and max(a[k]['late'], b[k]['late']) >= 10]
    runs = []
    for won in (1,0):
        k = min((k for k in common if a[k]['double']==won), key=lambda k: (
            a[k]['veto_p']+b[k]['veto_p'], a[k]['veto_all']+b[k]['veto_all'],
            abs(a[k]['first_s']-b[k]['first_s'])))
        for tag,folder in DIRS.items():
            print(arms[tag][k])
            replay = load_run(folder/k)
            replay['label'] = ('原权重' if tag==BASE else '重训') + (' · 双捕' if arms[tag][k]['double'] else ' · 单捕')
            runs.append(replay)
    template = (_CRUISE / 'e87_body_replay.html').read_text()
    template = template.replace('B2 圆形车体技术验证','B2 原权重与重训对照').replace(
        'new Option(r.summary.case', "new Option(r.label+'  /  '+r.summary.case").replace(
        "s.protocol+'　·　模型种子 '", "run.label+'　·　模型种子 '").replace(
        '全局否决次数', '四车全局否决次数').replace('x.toFixed(3)', 'x.toFixed(5)')
    encoded = json.dumps(runs, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    (AN/'replay.html').write_text(template.replace('/* RUNS */[]', encoded))


if __name__ == '__main__':
    main()
