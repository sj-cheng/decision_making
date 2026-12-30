"""Counts only durable episodes, not worker PIDs."""
import json
import sys
from pathlib import Path
sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

from e80_peer import OUT as OLD
from experiment_paths import output as experiment_output

OUT = experiment_output("E083", historical=True)
MAIN='A1il A2il A3il A4il A1 A2 A3 A4 E4 E8 EA ER'.split()
PEER='B1 B3 B4 SP DF W1 WM'.split()
handover=OUT/'handover.json'
moved=json.loads(handover.read_text()) if handover.exists() else {}
local_tags=sorted({p.split('/')[1].split('_')[0] for p in moved})
assert set(local_tags)<=set(PEER)
remote_tags=[g for g in PEER if g not in local_tags]
PPO='A1 A2 A3 A4 B3 B4 SP'.split()
D=['relative','traj','joint']
def seeds(tag):return (771,) if tag in ('E4','E8') else (771,772,773)
if __name__=='__main__':
    titan=(OLD/'titan.node').exists()
    if not titan:print('paired continuations',len(list((OUT/'branches').glob('*_*.json'))),'/1024')
    for g in PEER if titan else MAIN+PEER:
        if not titan and g in PEER and not (OUT/'results'/f'{g}_771').exists():continue
        counts=[len(list((OUT/'results'/f'{g}_{s}').glob('*.json'))) for s in seeds(g)]
        extra=''
        if g in PPO:
            num=len(list((OUT/g/'samples').glob('*/*.npz')))
            extra=f'PPO {num}/576 updates {len(list((OUT/g/"ckpt").glob("*.pt")))}/18'
        print(g,counts,'/200 per seed',extra)
    for kind in ('Dinitial','Drepeat'):
        if (OUT/kind).exists():print(kind,len(list((OUT/kind).glob('*/77?.json'))),'/9')
