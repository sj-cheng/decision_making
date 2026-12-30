"""Extend selected arms on the remaining 480 starts per arm, keeping the original screen separate."""
from pathlib import Path
import torch
import sys

sys.path.insert(1, str(Path(__file__).resolve().parents[3] / "code/legacy_runs"))

import e87_s_batch as s

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    s.CASES={f"{seed}_{c['case']}":(seed,c) for seed,c in s.b2.schedule()}
    s.INITIAL=s.panel()
    s.MODELS=s.read(s.SCREEN/'manifest.json')['models']
    cfg=s.OUT/'safety/config.json'
    assert all(s.sha(Path(__file__).resolve().parents[3] / "code/legacy_runs" / k)==v for k,v in s.read(cfg).items())
    assert s.read(s.OUT/'safety/progress.json')['phase']=='complete'
    s.STAMP=s.sha(cfg)
    arms=['S4','S7','S9']
    keys=sorted(set(s.CASES)-set(s.INITIAL))
    assert len(keys)==480
    s.process('safety480',arms,keys)
    rows={}
    for a in ['B2',*arms]:
        rows[a]=[]
        for k in sorted(s.CASES):
            path=s.BASE/k if a=='B2' else s.OUT/'runs'/a/k
            rows[a].append(s.measure(path,a,k,'B2-disc-0.30-v2' if a=='B2' else s.PROTO,s.MODELS[str(s.CASES[k][0])]))
    s.report(s.OUT/'safety480/combined','安全规划扩样合计',rows,[(a,'B2') for a in arms],
             '含筛选时用的 120 局，主要结果请看新增 480 局。',600)
