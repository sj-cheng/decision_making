"""Precompute eligible arms of an E87 validation before the last learner arrives.
The original validation script owns all final metrics and re-audits cached episodes.
"""
import os, sys, time
from pathlib import Path
import torch

# Older modules still read their source lists relative to the runtime directory.
_CODE = Path(__file__).resolve().parents[3] / "code/legacy_runs"
sys.path.insert(1, str(_CODE))
if __name__ == "__main__":
    os.chdir(_CODE)

from e87_p3_validate import ROOT, ARMS, candidates, compare, ev, read

def early(step):
    dest=ROOT/'validation'/str(step)
    while not (dest/'progress.json').exists():
        available=candidates(step)
        if len(available)==len(ARMS):
            return
        todo=[a for a in available if not (dest/ev.PROTOCOL/a).exists()]
        if not todo:
            time.sleep(30)
            continue
        stage=f"early/{step}/{'-'.join(a.split('_')[0] for a in todo)}"
        print(time.ctime(),stage,todo)
        compare(stage,todo)
        staged=ROOT/'validation'/stage
        assert read(staged/'progress.json')['done']==len(todo)*50
        (dest/ev.PROTOCOL).mkdir(exist_ok=True,parents=True)
        for a in todo:
            target=dest/ev.PROTOCOL/a
            if (dest/'progress.json').exists() or target.exists():
                continue
            (staged/ev.PROTOCOL/a).rename(target)
            print(time.ctime(),'ready for replay',step,a)

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for step in (30000,100000):
        early(step)
