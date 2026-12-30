"""Supervision and split audit. Reconstruct the weights used in e87_p4_value._loss."""
from audit import *
with np.load(p/'value/dataset.npz') as data:
    z={k:data[k] for k in ('maps','valid','y','outcomes','x','cycle','horizon','stratum')}
reports=[load(p/f'value/fit/{s}/metrics.json') for s in (771,772,773)]
for m in reports:
    for key in ['train','validation']:
        assert m[key]['maps']==reports[0][key]['maps']
    print(m['seed'],m['best_epoch'],m['comparison']['V1'],m['comparison']['F2'])
tr=np.isin(z['maps'],reports[0]['train']['maps'])
held=np.isin(z['maps'],reports[0]['validation']['maps'])
assert np.all(tr!=held)
a,b=np.triu_indices(4,1)
ok=z['valid']
dy=abs(z['y'][:,a]-z['y'][:,b])
diff=ok[:,a]&ok[:,b]&(dy>1.e-6)
cap,veto=[(z['outcomes'][:,a,k]!=z['outcomes'][:,b,k])&diff for k in (0,1)]
only=diff&~cap&~veto
wt=np.minimum(dy/reports[0]['gap_scale'],1.)*diff/np.maximum(1,diff.sum(1,keepdims=True))
assert np.isfinite(wt).all()
assert np.all(z['x'][ok][:,30]==np.broadcast_to((z['cycle']!=0)[:,None],ok.shape)[ok])
np.testing.assert_allclose(z['outcomes']@np.array([5.,-.5,.2],np.float32),z['y'],rtol=1.e-5,atol=2.e-6)
rows=[]
for name,subset in [('all',tr|held),('train',tr),('internal',held),('first20',z['cycle']<=20),('21to50',(z['cycle']>20)&(z['cycle']<=50)),('after50',z['cycle']>50),('at0',z['cycle']==0),('long',z['horizon']>=5)]+[(k,z['stratum']==k) for k in np.unique(z['stratum'])]:
    rows.append(dict(sample=name,states=subset.sum(),branches=ok[subset].sum(),long=(z['horizon'][subset]>=5).sum(),capture_states=cap[subset].any(1).sum(),veto_states=veto[subset].any(1).sum(),
          comparisons=diff[subset].sum(),progress_only=only[subset].sum(),weight_progress=round((wt*only)[subset].sum()/wt[subset].sum(),6),weight_capture=round((wt*cap)[subset].sum()/wt[subset].sum(),6)))
save('labels.csv',rows)
