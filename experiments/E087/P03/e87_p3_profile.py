"""Profile short training segments from current E87 policies without updating any artifacts."""
import cProfile, pstats
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[3] / "code" / "legacy_runs"))

from e87_ext_roll import *
from e87_ext_roll import _cars

def profile(arm):
    torch.set_num_threads(1)
    root=ROOT/arm/'771'
    weights=sorted(root.glob("policy_*.pt"))[-1]
    net=networks(arm)[0].eval()
    net.load_state_dict(torch.load(weights,weights_only=True,map_location='cpu')['actor'])
    digest=sha(weights)
    idx={'A6':1229,'A1':358,'A5':517}[arm]
    c=resolve(read(PREV/'schedule.json')[idx])
    def run(n):
        ps=[Policy(arm,net,771*10000000+idx*2+i,.3) for i in range(2)]
        method=Method(arm,'parallel3',lambda i,s:ps[i],weights=digest)
        car=_cars(sim,method,771)
        with fast(),patch.object(sim,'actor',lambda _: (None,digest)),patch.object(sim,'Pursuer',car):
            return sim.play(c,771,n)
    run(1)
    prof=cProfile.Profile()
    prof.runcall(run,6)
    pstats.Stats(prof).strip_dirs().sort_stats('cumtime').print_stats(32)
    pstats.Stats(prof).strip_dirs().sort_stats('tottime').print_stats(14)

if __name__=='__main__':
    profile(sys.argv[1])
