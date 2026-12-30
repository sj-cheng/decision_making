import time,sys,torch,numpy as np
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

import e86_partial as ep
from e86_accel import enable
from contextlib import nullcontext
torch.set_num_threads(1)
seed=int(sys.argv[1])
net,_=ep.r.teacher(seed)
net.to(ep.D)
actor=ep.deepcopy(ep.tail(net)).eval()
w=ep.r.load(ep.OUT/str(seed)/'latest.pt')
actor.load_state_dict(w['actor'])
k=w['k']+1
c=ep.r.training_cases()[(k-1)*24+int(sys.argv[2])]
def run(n):return ep.collect(net,actor,seed,k,c,n)
print('seed case',seed,k,c['case'])
n=int(sys.argv[3])
for label in sys.argv[4:]:
    with (nullcontext() if label=='base' else enable(label[:3],label.endswith('audit'))) as stats:
        t=time.monotonic()
        z=run(n)
        print(label,'wall',time.monotonic()-t,len(z['rows']),stats)
        if 'ref' not in globals():ref=z
        else:
            for key in z:np.testing.assert_array_equal(ref[key],z[key])
            print('equal')
