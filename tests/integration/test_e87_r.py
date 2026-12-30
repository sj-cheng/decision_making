"""Training and protocol tests. All test weights go to a temporary directory."""
import unittest,tempfile
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch

CODE = Path(__file__).resolve().parents[2] / 'code'
sys.path[:0] = [str(CODE), str(CODE / 'legacy_runs'), str(CODE.parent / 'experiments/E087/rebuild')]

import e87_r_fit as fit
from e87_r_maps import OUT,sha,write,read
from e87_r_cache import episode
from e87_r_eval import ARMS,FREQ,GROUPS

class Checks(unittest.TestCase):
    def test_panel(self):
        self.assertEqual(len(GROUPS),len(set(GROUPS)))
        self.assertEqual(set(FREQ.values()),{0,5,10})
        self.assertTrue({'A2','A3','A4','B2','B3','B5','B6'}<=set(FREQ))
        self.assertEqual(set(fit.PLAN),{g for arms in fit.GROUPS.values() for g in arms})
        self.assertTrue(set(fit.PLAN)<=set(ARMS))

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_pipeline(self):
        run=sha(OUT/'teacher.json')
        schedule=read(OUT/'schedule.json')
        indices=sorted(int(p.stem) for p in (OUT/'data').glob('*.npz') if int(p.stem)>=50)[:6]
        self.assertEqual(len(indices),6)
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            for name in ('status','exports','cache'): (d/name).mkdir()
            (d/'teacher.json').write_bytes((OUT/'teacher.json').read_bytes())
            for key,ids in [('valid',[0,1]),('5000',indices[:2]),('20000',indices[2:4]),('50000',indices[4:])]:
                a=np.concatenate([episode(i,schedule[i],run) for i in ids])
                f=d/'cache'/(key+'.bin')
                a.tofile(f)
                write(f.with_suffix('.json'),dict(rows=len(a),games=len(ids),sha=sha(f),run=run))
            # Keep original dataset-size thresholds and substitute repeated small, real panels.
            original=fit.part
            def small(key):
                a=original(key)
                if key=='valid':return a
                # Replicate two five-frame windows. Retain only complete four-second labels.
                n={5000:5000,20000:15000,50000:30000}[key]
                x=a[:10].clone()
                x[:,433]=4-x[:,432]
                return x.repeat(n,1)
            cfg={k:(g,n,2 if k in ('R3','R6') else 4,1) for k,(g,n,_,_) in fit.PLAN.items()}
            with patch.multiple(fit,OUT=d,CACHE=d/'cache',EXPORT=d/'exports',PLAN=cfg,part=small):
                for group in fit.GROUPS: fit.fit(group,771)
                for k,(g,n,steps,_) in cfg.items():
                    ck=torch.load(fit.EXPORT/f'{k}_771.pt',weights_only=True,map_location='cpu')
                    self.assertEqual((ck['arm'],ck['steps'],ck['games'],ck['model']),(k,steps,n,g))
                    fit.orig.build(g).load_state_dict(ck['net'])
if __name__=='__main__': unittest.main()
