"""Observer-only check of the sent metric positions at 5 Hz up to the actual outcome.
Data source is E87-stage1 wire packets (never the future nominal curve).
Run from host E87 output directory. Figures are sensitivity checks only.
"""
from pathlib import Path
import csv,json,sys
import numpy as np
raw=np.dtype([('sender','u1'),('seq','<u4'),('t','<f8'),('p','<f8',(2,)),('other','<f8',(5,)),('cap','u1'),('intent','u1')])
assert raw.itemsize==71
out=csv.writer(sys.stdout)
out.writerow(['arm','seed','case','map','first','double','won','min_m','argmin_s','pre_min_m','post_min_m','hits_under_30cm','ticks'])
for g in sys.argv[1:]:
 for s in (771,772,773):
    for c in json.loads(Path('development/cases.json').read_bytes()):
        k=f"{g}_{s}/{c['case']}"
        r=json.loads(Path('results',k+'.json').read_bytes())
        assert r['seed']==s and r['case']==c['case'] and r['arm']==f'{g}_{s}' and c['map_hash']==r['map_hash']
        with np.load(Path('traces',k+'.npz')) as z:
            packets=z['wire'].view(raw).reshape(-1,2)
            assert (packets['sender']==[0,1]).all()
            t=packets['t'][:,0]
            assert (t==packets['t'][:,1]).all() and (t==np.arange(5*r['cycles'])/5).all()
            p=packets['p']
            assert np.allclose(p[5::5],z['poses'][:-1],atol=2e-6,rtol=0)
            assert np.isfinite(p).all()
        d=np.linalg.norm(p[:,0]-p[:,1],axis=-1)
        sel=t<r['double']
        d=d[sel]; t=t[sel]
        assert len(d)>0
        pre=d[t<r['first']];post=d[t>=r['first']]
        out.writerow([g,s,c['case'],c['layout'],r['first'],r['double'],int(r['captures']==2),d.min(),t[d.argmin()],min(pre,default=''),min(post,default=''),sum(d<.30),len(d)])
