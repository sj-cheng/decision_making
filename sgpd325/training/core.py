import sys,os,importlib.util
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'code'))
import cpp.build.bindings as cpp
spec=importlib.util.spec_from_file_location('runner',here.parent/'full.py')
r=importlib.util.module_from_spec(spec);sys.modules['runner']=r;spec.loader.exec_module(r)
assert Path(r.cpp.__file__).is_relative_to(here.parent)
np=r.np
def layout(seed):
 rng=np.random.default_rng(seed)
 obs=[]
 for _ in range(rng.integers(2,7)):
  while True:
   c=rng.uniform(-8,8,2)
   if all(np.max(abs(c-x))>2.2 for x in obs):break
  obs.append(c)
 return [np.stack([c-1,c+1],1) for c in obs]
