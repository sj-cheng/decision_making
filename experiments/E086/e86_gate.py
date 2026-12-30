"""Check for collapse before running C8. Preselect a 0.5 packet/s target using training maps."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

from e86_data import *
from e85_bridge import future

def data(split):
    rows=[]
    for c in cases(split):
        with np.load(m.OUT/split/'menus'/(c['case']+'.npz')) as z:rows.append(z['h'])
    return torch.from_numpy(np.concatenate(rows))
@torch.inference_mode()
def calibrate():
    verify()
    tr,va=data('train'),data('valid')
    for s in SEEDS:
        net=future('F4',s)
        def logits(h):return torch.cat([net.gate(net.encoder(u)[1][0]).flatten() for u in h.split(512)])
        v=logits(tr)
        threshold=float(v.median())
        test=logits(va)
        report=dict(threshold=threshold,train_rate=float((v>=threshold).float().mean()),
            valid_rate=float((test>=threshold).float().mean()),original_rate=float((test>=0).float().mean()))
        print(s,report)
        assert .05<report['valid_rate']<.95
        e.save(OUT/f'gate{s}.json',report)
if __name__=='__main__':calibrate()
