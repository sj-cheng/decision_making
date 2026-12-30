"""Read-only E86 timing of a last2 rollout on held-out scratch runtime."""
import cProfile,pstats,time,sys,torch
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

import e86_partial as ep
def trial():
    torch.set_num_threads(1)
    seed=771
    net,_=ep.r.teacher(seed)
    net.to(ep.D)
    actor=ep.deepcopy(ep.tail(net)).eval()
    w=ep.r.load(ep.OUT/str(seed)/'latest.pt')
    actor.load_state_dict(w['actor'])
    k=w['k']+1
    print('torch',torch.__version__,'k',k)
    c=ep.r.training_cases()[(k-1)*24]
    def run(n):return ep.collect(net,actor,seed,k,c,n)
    run(2)
    t=time.monotonic()
    pr=cProfile.Profile()
    ans=pr.runcall(run,6)
    print('steps',len(ans['rows']),'elapsed',time.monotonic()-t)
    pstats.Stats(pr).strip_dirs().sort_stats('cumtime').print_stats(50)
    pstats.Stats(pr).strip_dirs().sort_stats('tottime').print_stats(20)
if __name__=='__main__':trial()
