"""Count completed files only. Run locally on either E84 host."""
from pathlib import Path
import json,time
import sys

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

from experiment_paths import output as experiment_output

d = experiment_output("E084")
peer = (experiment_output("E080") / "titan.node").exists()
def count(path,pattern):
    return sum(1 for _ in (d/path).glob(pattern))
print('Titan' if peer else 'primary')
state=d/'logs/elastic.json'
if state.exists():
    info=json.loads(state.read_text())
    age=round(time.time()-state.stat().st_mtime)
    print('elastic snapshot', info['time'], 'age', age, 's',
          'CPU limit', info['capacity'], 'idle cores', info['idle'])
    print('draining',info['draining'],'old active estimate',info['old_active'])
    print('elastic running',info['active'],'queued',info['queued'],'errors',info['errors'])
    if not peer and (d/'logs/A_two_cpus').exists():
        print('A dedicated CPU 94-95 outside shared pool; D/evaluation share 0-93')
        for f in Path('/proc').glob('[0-9]*/cmdline'):
            try:
                args=f.read_bytes().split(b'\0')
                if b'--limited-A' in args and any(a.rsplit(b'/',1)[-1] == b'e84_train.py' for a in args):
                    import os
                    print('A pid',f.parent.name,'allowed CPUs',sorted(os.sched_getaffinity(int(f.parent.name))))
            except (OSError, ValueError):
                continue
    if age>30:
        print('snapshot stale, inspect logs/elastic.log for completion or failure')
if peer:
    print('new teacher',count('extra/menus','*.npz'),'/4750')
    for i in (0,1):print('branch',i,count('repeat'+str(i),'*_*.json'),'/1024')
    print('pretrained',count('','B*/77?.done.json'),'/33')
    for name in ('value2','value4'):print(name,count(name,'E*/77?.json'),'/12')
else:
    print('H teacher',count('H/teacher','*.npz'),'/300')
    print('H1 test',count('H','sim*/*.json'),'/1400')
    print('H2 test',count('H','batch_sim*/*.json'),'/600')
for g in ('G1 G2 G3' if peer else 'A C1 C2 C3 C4 D1 D2 D3 D4').split():
    k=[max([int(p.stem) for p in (d/g/str(s)).glob('*.pt') if p.stem.isdigit()] or [0]) for s in (771,772,773)]
    print(g,'update rounds',k,'unconsumed games',count(g,'77?/batch*/*.npz'),'milestones',count(g,'77?/at*.pt'))
print('test games except H',count('results','*/*.json'))
for f in sorted((d/'logs').glob('*.log')):
    text=f.read_text(errors='ignore')
    if 'Traceback (most recent call last)' in text:
        if state.exists() and text.rstrip().endswith('KeyboardInterrupt') and text.count('Traceback (most recent call last)')==1:
            print('interrupted during switch, check handover', f.name)
        else:
            print('inspect',f.name)
