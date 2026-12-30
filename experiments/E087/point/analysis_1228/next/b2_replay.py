"""Read existing Titan logs in the E87 output folder. No controller execution."""
import csv,json,sys
from pathlib import Path
import numpy as np
def load(p):return json.loads(p.read_bytes())
out=csv.writer(sys.stdout)
out.writerow(['seed','case','map','first_s','wins','last_target','post_ticks','post_min_m','post_med_m','last10_med_m','post_los_share','longest_joint_block_ticks','min_team_sep_m','post_min_clear_m'])
def blocked(p,q,boxes):
    # Slab intersection of line segments with the axis-aligned obstacle boxes.
    p=p[:,:,None,:].astype('d');q=q[:,None,None,:].astype('d')
    v=q-p
    lo,hi=boxes[:,:,0],boxes[:,:,1]
    parallel=(v==0)
    potential=~(parallel & ((p<lo)|(p>hi))).any(-1)
    a=(lo-p)/np.where(parallel,1,v); b=(hi-p)/np.where(parallel,1,v)
    begin=np.maximum(0,np.where(parallel,-np.inf,np.minimum(a,b)).max(-1))
    end=np.minimum(1,np.where(parallel,np.inf,np.maximum(a,b)).min(-1))
    return (potential & (begin<=end)).any(-1)
def max_run(a):
    jumps=np.diff(np.r_[0, a, 0])
    return int(np.max(np.where(jumps==-1)[0]-np.where(jumps==1)[0],initial=0))
for s in (771,772,773):
 for c in load(Path('development/cases.json')):
    key=c['case']
    r=load(Path('results')/f'B2_{s}'/(key+'.json'))
    assert r['captures']>=1 and r['map_hash']==c['map_hash']
    target=1-r['events'][0]['target']
    boxes=np.asarray(load(Path('development/worlds')/(key+'.json'))['map']).reshape(-1,2,2)
    with np.load(Path('traces')/f'B2_{s}'/(key+'.npz')) as z:
        p=z['poses'].astype('d'); q=z['targets'][:,target].astype('d')
    times=np.arange(1,len(p)+1)
    ix=(times>r['first']) & ((times<r['double']) if r['captures']==2 else True)
    sep=np.linalg.norm(p[:,0]-p[:,1],axis=-1)
    p=p[ix];q=q[ix]; ticks=len(p)
    distances=np.linalg.norm(p-q[:,None,:],axis=-1)
    d=distances.min(axis=1)
    no_los=blocked(p,q,boxes)
    clear=distances[~no_los]
    out.writerow([s,key,c['layout'],r['first'],r['captures']==2,target,ticks,
        d.min() if ticks else '',np.median(d) if ticks else '',np.median(d[-10:]) if ticks>=10 else '',
        (~no_los.all(1)).mean() if ticks else '',max_run(no_los.all(1)),sep.min(),clear.min() if len(clear) else ''])
