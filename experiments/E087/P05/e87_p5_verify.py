"""Isolated readiness checks. Use P4 data in temporary storage, no official outputs."""
from pathlib import Path
import tempfile
import torch
import shutil
from unittest.mock import patch
import contextlib
import sys

sys.path.insert(1, str(Path(__file__).resolve().parents[3] / "code/legacy_runs"))

def check_fit():
    import e87_p5_fit as x
    with tempfile.TemporaryDirectory() as d,patch.object(x,'ROOT',Path(d)),patch.dict(x.value.CONFIG,epochs=2):
        p=Path(d)/'preview'
        p.mkdir()
        f=p/'dataset.npz'
        shutil.copyfile(x.OUT.parent/'parallel4/value/dataset.npz',f)
        x.write(p/'ready.json',dict(sha=x.sha(f),stage='preview',states=2000,fit_code=x.sha(Path(x.__file__)),schedule=x.sha(x.OUT/'schedule.json'),manifest='temporary'))
        x.fit('preview',773)
        report=x.read(p/'fit/773/metrics.json')
        assert report['train']['states']+report['validation']['states']==2000
        print('GPU update & validation passed',report['device'],report['seed'])

def check_eval():
    import e87_p5_eval as d
    ev=d.ev
    with tempfile.TemporaryDirectory() as tmp:
        case=d.r.resolve(d.r.read(d.PANELS['development'])[0])
        for a,seed in [('B2-common',772),('safe05',773),('F2',772),('V2fix',773),('A5F',772)]:
            d.ck=d.p5.V1_MODEL if a.startswith('V2') else None
            if a=='A5F':
                weight=Path(tmp)/'synthetic.pt'
                torch.save(dict(seed=seed,actor=d.r.networks('A5')[0].state_dict(),arm='A5'),weight)
            else:weight=d.policy(a,seed)
            h=d.r.sha(weight)
            with contextlib.ExitStack() as ctx:
                ctx.enter_context(patch.object(ev,'SEED',seed))
                d.setup(ctx,a,weight,h)
                ctx.enter_context(ev.speed.fast())
                s,logs,arr=ev.sim.play(case,seed,3)
                assert s['checkpoint_sha256']==h and s['seed']==seed and s['link']['packets']==30
                print(a,seed,'passed')
if __name__=='__main__':
    import sys
    torch.set_num_threads(1)
    (check_fit if sys.argv[1]=='fit' else check_eval)()
