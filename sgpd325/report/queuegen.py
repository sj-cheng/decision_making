import random
from pathlib import Path
pairs=[(a,'LB') for a in ('PO','SO1000','SGPD','SO3000','RM','LB')]+[('LB',e) for e in ('PO','SO1000','SGPD','SO3000')]
rng=random.Random(32550)
ids=list(range(1000));rng.shuffle(ids)
lines=[]
for j in ids:
 rng.shuffle(pairs)
 lines.extend(f'{a} {e} {j}\n' for a,e in pairs)
assert len(set(lines))==10000
for name,q in [('all',lines),('local',lines[:200]),('titan',lines[200:400])]:
 with open(name+'.queue','x') as f:f.writelines(q)
