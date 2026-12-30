"""Same-length pre/post descriptive comparison using existing state messages."""
import sys,csv,json
import numpy as np
from pathlib import Path
raw=np.dtype([('sender','u1'),('seq','<u4'),('t','<f8'),('p','<f8',(2,)),('other','<f8',(5,)),('cap','u1'),('intent','u1')])
out=csv.writer(sys.stdout)
out.writerow('seed case map duration_pre duration_post hits_pre hits_post equal10 pre10 post10 first20 post20 longest_streak'.split())
for s in (771,772,773):
 for c in json.loads(Path('development/cases.json').read_bytes()):
    k=f"B2_{s}/{c['case']}"
    r=json.loads(Path('results',k+'.json').read_bytes())
    with np.load(Path('traces',k+'.npz')) as z:
        a=z['wire'].view(raw).reshape(-1,2)
        t=a['t'][:,0]; pos=a['p']
        hit=np.linalg.norm(pos[:,0]-pos[:,1],axis=-1)<.30
        before=(t<r['first']);after=(t>=r['first'])&(t<r['double'])
        pre=hit[before];post=hit[after]
        flags=hit[t<r['double']]
        jumps=np.diff(np.r_[0,flags,0])
        longest=int(np.max(np.where(jumps==-1)[0]-np.where(jumps==1)[0],initial=0))
        eq10=len(pre)>=50 and len(post)>=50
        out.writerow([s,c['case'],c['layout'],len(pre),len(post),sum(pre),sum(post),int(eq10),sum(pre[-50:]) if eq10 else '',sum(post[:50]) if eq10 else '',sum(pre[-100:]) if min(len(pre),len(post))>=100 else '',sum(post[:100]) if min(len(pre),len(post))>=100 else '',longest])
