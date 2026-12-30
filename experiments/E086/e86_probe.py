import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

from e86_eval import *
from e86_comm import simulate
@torch.inference_mode()
def check(g):
    s=771;c=cases('valid')[0]
    if g=='H2':return play((g,s,c),True)
    tr,d=simulate(c,{i:agent(g,s,c) for i in (0,1)},g,4,s,stride=2)
    return d
if __name__=='__main__':
    with ProcessPoolExecutor(min(len(sys.argv)-1,len(os.sched_getaffinity(0)))) as pool:
        for g,z in zip(sys.argv[1:],pool.map(check,sys.argv[1:])):print(g,z)
